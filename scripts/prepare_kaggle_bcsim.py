"""BlockGate+ BC-sim (docs/isomer-combiner-plan.md §2.2, §5, §7): скоры GLACIER для обучения BC-sim и эмуляции M2.

GLACIER — gl_runner через gl_fuse.run_gl из ahmedberatozer/casmi26-glacier (официальный чекпойнт MassSpecGym из ms-pred,
MIT; допуск условный — WP2, SIM-2), вход — fuse.build_ice_input из ahmedberatozer/casmi26-iceberg. Флаги раннера
(--any-rdkit, site, колёса ICEBERG, только спектры [M+H]+) и подготовка окружения раннера (preseed_site) — как в ноутбуке
Ч-мин (prepare_kaggle_e006.py --clean), образ — GOOD_IMAGE (prepare_kaggle_fusion.py). ВОПРОС ЛИЦЕНЗИИ: код обёрток
(fuse, gl_runner, gl_fuse, shim) опубликован без явной лицензии (docs/compliance-2026-10-15.md, SIM-4); кернел только
вызывает их, в репозиторий они не копируются. Если GL снимут, L2/L3 сводятся к BC-core (§7).

Три шага:
  inputs — CPU, этап bccore (prepare_kaggle_train.py): строки BC обучения у запросов с [M+H]+ страт OUT ∪ IN-STRUCT
           (все члены BC отобранных блоков; IN-SPEC — вес 0 в BC-sim, не скорятся без --with-in-spec) и окна валидации
           (группы формулы с ≥ 2 членами в топ-60 A4R — аналог ice_candidates по BASE)
           → bc/<tag>/gl_cands.parquet (molecule_id, cand_smiles, set, split, fold, modes), bc/<tag>/gl_queries.parquet
           (спектры запросов в формате test.parquet: строки train.parquet по row_id, spectrum_id = r<row_id>, nm —
           нейтральная масса, как te['nm'] ноутбука) и bc/<tag>/gl_inputs.json (подпись сборки bc, счётчики). train.parquet
           сверяется: колонки спектра на месте, row_id в пределах файла, аддукт и прекурсор = у запросов;
  кернел — GPU T4 (--user): artifacts/kaggle/train_bcsim<k>/ — script-кернел <user>/casmi-train-bcsim<k>, шард k из n
           (обучение — фолды f % n == k, валидация — crc32(molecule_id) % n == k: не больше 2 GPU-сессий разом), чанки
           молекул под бюджет времени (--hours; упавший чанк не останавливает шард), кэш по (запрос, SMILES, подпись
           спектров) из подключённых выходов (--cache-from: bc/gl_scores.parquet этапа bcsimtrain или шарды bc/gl/
           прошлых кернелов; ok и «вечные» none раннера) — GPU только для новых кандидатов
           → art/bc/gl/gl_scores_<k>of<n>.parquet (пишется после каждого чанка) и bcsim_result.json
           (итог — строка BCSIM VERDICT OK|PARTIAL|FAIL);
  merge  — CPU, этап bcsimtrain: все шарды → bc/gl_scores.parquet (ключ — (molecule_id, cand_smiles); gl — скор, NaN —
           нет скора) и bc/gl_scores.json; сверка сборки bc, подписей спектров, полноты шардов и покрытия обучения
           (доля пар, которые раннер обработал: ok или none; missing / todo — недосчитано).

Оценка (§5): ~70–90 тыс. пар обучения + ~25 тыс. валидации при ~12 кандидатов/с → ~2.5 T4-ч на двух шардах.
W&B (--wandb, по умолчанию casmi26; '' — без него): кернел шарда пишет прогон <слаг> группы blockgate offline в
/kaggle/working/wandb — по чанку пары, секунды, пар/с, статусы ok / none / missing, остаток todo; итог — вердикт,
покрытие, статусы. Пакета casmi в кернеле нет — wandb напрямую; без wandb в образе или при сбое W&B — ничего (скоринг и
вердикт те же). Выгрузка: scripts/wandb_sync.py <user>/<слаг>.

  python scripts/prepare_kaggle_bcsim.py --selftest                                  # кернел на заглушках GL
  # смоук настоящего GLACIER на одном чанке (вход fuse.build_ice_input проверен только на заглушках) — до полного прогона:
  python scripts/prepare_kaggle_bcsim.py --user kratosyan --only 0 --suffix s --max-chunks 1 --chunk-pairs 300 --hours 1
  kaggle kernels push -p artifacts/kaggle/train_bcsim0s --accelerator NvidiaTeslaT4  # (по согласию)
  python scripts/prepare_kaggle_bcsim.py --user kratosyan [--shards 2] [--hours 2] [--cache-from casmi-train-bcsimtrain]
  kaggle kernels push -p artifacts/kaggle/train_bcsim0 --accelerator NvidiaTeslaT4   # и train_bcsim1 (по согласию)
  python scripts/prepare_kaggle_bcsim.py inputs --bc-tag bc1                         # (этап bccore)
  python scripts/prepare_kaggle_bcsim.py merge --bc-tag bc1                          # (этап bcsimtrain)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import config

SLUG = "casmi-train-bcsim"           # кернел шарда k — casmi-train-bcsim<k> (этап bcsim<k> для bcsimtrain)
DATASETS = ["ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier"]
WHEEL_SLUG = "rdkit-wheel"           # RDKit 2026.3.3 в основное окружение, как в ноутбуке
BCCORE = "casmi-train-bccore"        # выход этапа bccore: bc/<tag>/gl_cands.parquet, gl_queries.parquet
# колонки спектра test.parquet (как у scripts/build_pseudotest.py, на нём работали ICE/GL E006); берутся из train.parquet
SPEC_COLS = ["ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
             "collision_energy_orig_units"]
# без них вход GLACIER не собрать: нет хоть одной — CASMI_DATA указывает не на train.parquet соревнования (ошибка сразу,
# а не FAIL на GPU); остальные колонки SPEC_COLS необязательны
REQ_SPEC_COLS = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
CHECK_COLS = ("adduct", "precursor_mz")   # сверка: строка train.parquet по row_id — тот же спектр, что у запроса
# подпись входа GLACIER молекулы: кэш скора валиден, только пока её спектры [M+H]+ те же
SIG_COLS = ("spectrum_id", "adduct", "precursor_mz", "instrument_type", "collision_energy_orig", "collision_energy_ev",
            "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities")
CAND_COLS = ["molecule_id", "cand_smiles", "set", "split", "fold", "modes"]
OUT_COLS = CAND_COLS + ["qsig", "build", "gl", "status", "src", "chunk"]
SHARD_RE = re.compile(r"gl_scores_(\d+)of(\d+)\.parquet")
MIN_COV = 0.8                        # merge: доля пар обучения, обработанных раннером GL (ok | none), ниже — шард
                                     # недосчитан (перезапуск с кэшем)


# ---------------- общее для кернела и локальных шагов (исходник встраивается в run.py) ----------------

def _plain(v):
    """Значение ячейки → стабильное python-значение для подписи (массивы — списки float). Пропуск скаляра (None, NaN,
    pd.NA) — None: строковая колонка с пропуском читается в pandas 2 как None (object), в pandas 3 — как NaN (str), а
    подпись считают кернел (GOOD_IMAGE) и merge (IMAGE)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        try:
            return [float(x) for x in np.asarray(v, np.float64).ravel()]
        except (TypeError, ValueError):
            return [str(x) for x in v]
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return str(v)


def query_sig(g) -> str:
    """Подпись входа GLACIER молекулы: её спектры [M+H]+ (фильтр gl_items ноутбука) — id, прекурсор, прибор, CE, пики."""
    h = hashlib.sha1()
    g = g[g["adduct"].astype(str).to_numpy() == "[M+H]+"]
    g = g.iloc[np.argsort(g["spectrum_id"].astype(str).to_numpy(), kind="stable")]
    cols = [c for c in SIG_COLS if c in g.columns]
    for vals in zip(*(g[c].tolist() for c in cols)):
        h.update(repr([_plain(v) for v in vals]).encode())
    return h.hexdigest()[:16]


def shard_mask(cands, k: int, n: int) -> np.ndarray:
    """Шард k из n: пары обучения — по фолду запроса (fold % n == k; фолд = crc32(ключ ответа) % 4, как у A4R / BC-core),
    валидации — crc32(molecule_id) % n == k. Шарды не пересекаются и покрывают всё."""
    if not 0 <= k < n:
        raise ValueError(f"шард {k} из {n}")
    tr = cands["set"].to_numpy() == "train"
    fold = cands["fold"].to_numpy(np.int64)
    h = np.array([zlib.crc32(str(m).encode()) for m in cands["molecule_id"]], np.int64)
    return np.where(tr, fold % n == k, h % n == k)


SHARED = (_plain, query_sig, shard_mask)


def shared_source() -> str:
    consts = f"SPEC_COLS = {SPEC_COLS!r}\nSIG_COLS = {SIG_COLS!r}\nOUT_COLS = {OUT_COLS!r}\n"
    return consts + "\n\n" + "\n\n".join(inspect.getsource(f) for f in SHARED)


# ---------------- код кернела ----------------
# Плейсхолдеры __CONFIG__ и __SHARED__ заменяются при сборке (kernel_source). Из входов исполняется только код
# датасетов GLACIER/ICEBERG (fuse, gl_fuse, gl_runner — как в ноутбуке).
KERNEL = r'''"""BC-sim BlockGate+: скоры GLACIER обучающих запросов и валидации (scripts/prepare_kaggle_bcsim.py).

GLACIER — gl_fuse.run_gl / gl_runner из ahmedberatozer/casmi26-glacier (чекпойнт MassSpecGym из ms-pred, MIT), вход —
fuse.build_ice_input из ahmedberatozer/casmi26-iceberg; флаги раннера и подготовка окружения — как в ноутбуке Ч-мин.
Лицензия кода обёрток (fuse, gl_runner, gl_fuse, shim) не объявлена (SIM-4, docs/compliance-2026-10-15.md).
Выход: art/bc/gl/gl_scores_<k>of<n>.parquet и bcsim_result.json (итог — строка BCSIM VERDICT OK|PARTIAL|FAIL).
"""
import glob, hashlib, json, os, shutil, subprocess, sys, time, traceback, zlib

import numpy as np
import pandas as pd

CFG = __CONFIG__
INPUT = os.environ.get("BCSIM_INPUT", "/kaggle/input")
WORK = os.environ.get("BCSIM_WORK", "/tmp/bcsim")
OUT = os.environ.get("BCSIM_OUT", "/kaggle/working")
RDKIT = "2026.3.3"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


__SHARED__


def find_all(pattern):
    return sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True), key=len)


def find(pattern):
    hits = find_all(pattern)
    if not hits:
        raise FileNotFoundError(pattern)
    if len(hits) > 1:
        log(f"{pattern}: {len(hits)} совпадений, берётся {hits[0]}")
    return hits[0]


def ensure_rdkit():
    """RDKit 2026.3.3 в основном окружении, как в ноутбуке (колесо из rdkit-wheel); у раннера GL — свой (site)."""
    from importlib import metadata
    try:
        have = metadata.version("rdkit")
    except metadata.PackageNotFoundError:
        have = None
    if have == RDKIT:
        return have
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = [w for w in find_all(f"rdkit-{RDKIT}-*.whl") if tag in os.path.basename(w)]
    if not whl:
        log(f"RDKit {RDKIT} под {tag} не найден (в образе {have}) — дальше без него")
        return have
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]],
                       capture_output=True, text=True)
    log("rdkit:", whl[0], "rc", r.returncode, r.stderr[-300:])
    return RDKIT if r.returncode == 0 else have


# --- окружение раннера: как в ноутбуке Ч-мин (публичный E006, линия ahmedberatozer v4n; исправление CLAW b415c) ---
def simulator_rdkit_wheel(pkg):
    """Колесо RDKit 2025.3.6 симуляторов под интерпретатор и платформу (в том числе .whl.ice из пакета ICEBERG)."""
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*')))
    external = sorted(glob.glob(os.path.join(INPUT, '**', 'rdkit-2025.3.6-*.whl'), recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix('.ice')
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == '2025.3.6' and compatible.intersection(tags):
            return path
    raise FileNotFoundError(f'RDKit 2025.3.6 wheel for Python {sys.version_info.major}.{sys.version_info.minor} '
                            f'is required for ICEBERG/GLACIER; candidates: {bundled + external}')


def preseed_site(pkg, site):
    """Окружение раннеров заранее (pip --target site из колёс пакета ICEBERG, RDKit 2025.3.6 под этот интерпретатор)
    и маркер .ice_site_ok — install_site() раннера его принимает и pip не вызывает (= _claw_preseed_site ноутбука)."""
    srcs = sorted(glob.glob(os.path.join(pkg, 'wheels', '*.whl.ice')) + glob.glob(os.path.join(pkg, 'wheels', '*.whl')))
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith('rdkit')]
    dropped = [os.path.basename(w) for w in srcs if w not in keep]
    new = [simulator_rdkit_wheel(pkg)]
    keep = keep + new[:1]
    os.makedirs(site, exist_ok=True)
    wdir = os.path.join(site, '.wheels')
    os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w)[:-4] if w.endswith('.ice') else os.path.basename(w))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--no-compile',
                        '--disable-pip-version-check', '--upgrade', '--target', site] + whl,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log('site preseed rc', r.returncode, (r.stdout or '')[-400:])
    if r.returncode != 0:
        raise RuntimeError('preseed pip failed: ' + (r.stdout or '')[-600:])
    shutil.rmtree(wdir, ignore_errors=True)
    want = '\n'.join(os.path.basename(w) for w in srcs)
    with open(os.path.join(site, '.ice_site_ok'), 'w') as f:
        f.write(want)
    log('site ready; substituted', dropped, '->', [os.path.basename(w) for w in new[:1]])
    return want


# ---------------- кэш, чанки, запись ----------------

def load_cache(paths, retry_none=False):
    """{(molecule_id, SMILES, подпись спектров): (скор, статус)} из прошлых выходов: конечные скоры (ok) и «вечные» None
    раннера (none, скор NaN; retry_none — их не брать). missing / todo — не кэш (недосчитано)."""
    parts = []
    for p in paths:
        try:
            parts.append(pd.read_parquet(p, columns=["molecule_id", "cand_smiles", "gl", "qsig", "status"]))
        except Exception as e:
            log("кэш пропущен:", p, repr(e))
    if not parts:
        return {}
    d = pd.concat(parts, ignore_index=True)
    v = pd.to_numeric(d["gl"], errors="coerce").to_numpy(np.float64)
    ok = np.isfinite(v)
    none = ~ok & (d["status"].astype(str).to_numpy() == "none") & (not retry_none)
    d, v = d[ok | none], np.where(ok, v, np.nan)[ok | none]
    out = {}
    for m, s, q, x in zip(d["molecule_id"], d["cand_smiles"], d["qsig"], v):
        k = (str(m), s, q)
        if np.isfinite(x) or k not in out:              # скор важнее None из другого выхода
            out[k] = (float(x), "ok" if np.isfinite(x) else "none")
    return out


def make_chunks(todo, size):
    """Молекулы целиком, обучение первым (фолды по порядку), затем валидация; ~size пар на чанк."""
    order = todo.assign(_t=(todo["set"] != "train").astype(int)).sort_values(["_t", "fold", "split", "molecule_id"],
                                                                             kind="stable")
    chunks, cur, cnt = [], [], 0
    for m, c in order.groupby("molecule_id", sort=False).size().items():
        cur.append(m)
        cnt += int(c)
        if cnt >= size:
            chunks.append(cur)
            cur, cnt = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def scores_of(gl, mol, smis):
    """Ответ run_gl → (скор, статус) пар молекулы: ok — число, none — раннер вернул None, missing — пары нет в ответе."""
    d = gl.get(str(mol)) if isinstance(gl, dict) else None
    out = []
    for s in smis:
        if not isinstance(d, dict) or s not in d:
            out.append((np.nan, "missing"))
            continue
        try:
            v = float(d[s])
        except (TypeError, ValueError):
            v = np.nan
        out.append((v, "ok") if np.isfinite(v) else (np.nan, "none"))
    return out


def wandb_run():
    """W&B-прогон шарда (offline в OUT/wandb, группа blockgate): без проекта в CFG, без пакета wandb или при сбое —
    None."""
    if not CFG.get("wandb"):
        return None
    try:
        os.environ.setdefault("WANDB_SILENT", "true")
        import wandb
        return wandb.init(project=CFG["wandb"], name=CFG.get("wandb_name"), group="blockgate",
                          tags=["blockgate", "bcsim"],
                          config={k: v for k, v in CFG.items() if not k.startswith("wandb")},
                          mode=os.environ.get("WANDB_MODE", "offline"), dir=OUT)
    except Exception as e:
        log("W&B выключен:", repr(e))
        return None


def wb_do(wb, fn):
    """fn(прогон W&B); сбой W&B выключает логирование (→ None), а не скоринг."""
    if wb is None:
        return None
    try:
        fn(wb)
        return wb
    except Exception as e:
        log("W&B:", repr(e), "— логирование выключено")
        return None


def write_out(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df[OUT_COLS].to_parquet(tmp, index=False)
    os.replace(tmp, path)


def main():
    k, n, tag = int(CFG["shard"]), int(CFG["n_shards"]), CFG["bc_tag"]
    out_path = os.path.join(OUT, "art", "bc", "gl", f"gl_scores_{k}of{n}.parquet")
    res = {"verdict": "RUNNING", "cfg": CFG, "python": sys.version.split()[0],
           "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    os.makedirs(OUT, exist_ok=True)

    def dump():
        res["seconds"] = round(time.time() - T0, 1)
        with open(os.path.join(OUT, "bcsim_result.json"), "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    dump()
    wb = wandb_run()
    try:
        cpath = find(f"art/bc/{tag}/gl_cands.parquet")
        bdir = os.path.dirname(cpath)
        ipath = os.path.join(bdir, "gl_inputs.json")
        info = json.load(open(ipath)) if os.path.exists(ipath) else {}
        cands = pd.read_parquet(cpath)
        cands = cands[shard_mask(cands, k, n)].reset_index(drop=True)
        te = pd.read_parquet(os.path.join(bdir, "gl_queries.parquet"))
        te = te[te["molecule_id"].isin(set(cands["molecule_id"]))].reset_index(drop=True)
        sig = {m: query_sig(g) for m, g in te.groupby("molecule_id", sort=False)}
        cands["qsig"] = cands["molecule_id"].map(sig)
        if cands["qsig"].isna().any():
            raise ValueError(f"нет спектров у {cands.loc[cands['qsig'].isna(), 'molecule_id'].nunique()} молекул")
        cands["build"] = info.get("build_id")
        cands["gl"], cands["status"], cands["src"], cands["chunk"] = np.nan, "todo", "", -1
        res.update(inputs=cpath, build_id=info.get("build_id"), n_pairs=int(len(cands)),
                   n_mols=int(cands["molecule_id"].nunique()),
                   by_set={str(s): int(c) for s, c in cands["set"].value_counts().items()})
        log(f"шард {k}/{n}: {len(cands)} пар у {res['n_mols']} молекул {res['by_set']} ({cpath})")
        paths = find_all("art/bc/gl/gl_scores_*.parquet") + find_all("art/bc/gl_scores.parquet")
        cache = load_cache(paths, bool(CFG.get("retry_none")))
        got = [cache.get((str(m), s, q)) for m, s, q in zip(cands["molecule_id"], cands["cand_smiles"], cands["qsig"])]
        hit = np.array([g is not None for g in got], bool)
        cands.loc[hit, "gl"] = [g[0] for g in got if g is not None]
        cands.loc[hit, "status"] = [g[1] for g in got if g is not None]
        cands.loc[hit, "src"] = "cache"
        res.update(cache_files=paths, cache_size=len(cache), cached=int(hit.sum()),
                   cached_none=int((cands.loc[hit, "status"] == "none").sum()))
        log(f"кэш: {int(hit.sum())} пар (из них none {res['cached_none']}) из {len(paths)} файлов ({len(cache)} записей)")
        write_out(cands, out_path)
        dump()
        todo = cands[cands["status"] == "todo"]
        res["chunks"] = []
        if len(todo):
            res["rdkit"] = ensure_rdkit()
            ICE_PKG = os.path.dirname(find("casmi26-iceberg/**/ice_runner.py"))
            GL_PKG = os.path.dirname(find("casmi26-glacier/**/gl_runner.py"))
            sys.path.append(ICE_PKG)
            sys.path.append(GL_PKG)
            import fuse as ice_fuse
            import gl_fuse
            res["pkgs"] = {"iceberg": ICE_PKG, "glacier": GL_PKG}
            site = os.path.join(WORK, "ice_site")
            if CFG.get("preseed", True):
                try:
                    preseed_site(ICE_PKG, site)
                except Exception as e:      # раннер поставит окружение сам из колёс (install_site)
                    res["preseed_error"] = repr(e)
                    log("preseed не удался — окружение ставит раннер:", repr(e))
            device = CFG.get("device") or ("cuda" if shutil.which("nvidia-smi") else "cpu")
            deadline = T0 + float(CFG["hours"]) * 3600
            chunks = make_chunks(todo, int(CFG["chunk_pairs"]))
            log(f"к расчёту {len(todo)} пар, {len(chunks)} чанков, устройство {device}")
            mf = os.path.join(WORK, 'gl_work', 'gl_out.json.meta.json')
            fails = 0
            for ci, mols in enumerate(chunks):
                budget = min(float(CFG.get("chunk_budget_s") or 1e12), deadline - time.time() - float(CFG["reserve_s"]))
                if budget < float(CFG["min_budget_s"]) or (CFG.get("max_chunks") is not None
                                                           and ci >= int(CFG["max_chunks"])):
                    res["stopped"] = f"бюджет: чанк {ci} из {len(chunks)}"
                    log(res["stopped"])
                    break
                ms = set(mols)
                sub = cands.index[(cands["status"] == "todo").to_numpy() & cands["molecule_id"].isin(ms).to_numpy()]
                cm = {m: list(g) for m, g in cands.loc[sub].groupby("molecule_id", sort=False)["cand_smiles"]}
                t1 = time.time()
                rec = {"chunk": ci, "n_mols": len(cm), "n_pairs": int(len(sub)), "budget_s": round(budget)}
                try:                        # упавший чанк (одна патологическая молекула) — его пары остаются todo
                    if os.path.exists(mf):
                        os.remove(mf)       # мета прошлого чанка не выдаётся за мету этого
                    items = ice_fuse.build_ice_input(te[te["molecule_id"].isin(ms)], cm)
                    # v29 (ноутбук): GLACIER только на [M+H]+
                    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+'])
                                for it in items]
                    gl_items = [it for it in gl_items if it['spectra']]
                    gl = gl_fuse.run_gl(GL_PKG, gl_items, workdir=os.path.join(WORK, 'gl_work'), device=device,
                                        budget_s=budget, site=site, wheels=os.path.join(ICE_PKG, 'wheels'),
                                        extra_args=['--any-rdkit'])
                    meta = json.load(open(mf)) if os.path.exists(mf) else None
                    for m, g in cands.loc[sub].groupby("molecule_id", sort=False):
                        v = scores_of(gl, m, g["cand_smiles"].tolist())
                        cands.loc[g.index, "gl"] = [x[0] for x in v]
                        cands.loc[g.index, "status"] = [x[1] for x in v]
                    cands.loc[sub, "src"] = "gl"
                    cands.loc[sub, "chunk"] = ci
                    st = cands.loc[sub, "status"].value_counts().to_dict()
                    rec.update(n_items=len(items), n_gl_items=len(gl_items),
                               status={str(a): int(b) for a, b in st.items()},
                               gl_meta=None if meta is None else {x: meta.get(x) for x in (
                                   "status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored",
                                   "seconds", "pred_per_s", "device", "rdkit", "max_mem_gb")})
                    fails = 0
                except Exception as e:
                    for col, val in (("gl", np.nan), ("status", "todo"), ("src", ""), ("chunk", -1)):
                        cands.loc[sub, col] = val
                    rec.update(error=repr(e), traceback=traceback.format_exc()[-1500:])
                    fails += 1
                rec["seconds"] = round(time.time() - t1, 1)
                res["chunks"].append(rec)
                what = "ОШИБКА " + rec["error"] if "error" in rec else rec.get("status")
                log(f"чанк {ci + 1}/{len(chunks)}: {len(cm)} молекул, {len(sub)} пар → {what}, {rec['seconds']} с; "
                    f"GL meta {rec.get('gl_meta')}")
                write_out(cands, out_path)
                dump()
                st_c = rec.get("status") or {}
                wb = wb_do(wb, lambda r: r.log({
                    "chunk/n_mols": rec["n_mols"], "chunk/n_pairs": rec["n_pairs"], "chunk/seconds": rec["seconds"],
                    "chunk/pairs_per_s": rec["n_pairs"] / max(rec["seconds"], 0.1), "chunk/error": int("error" in rec),
                    **{f"chunk/{x}": int(st_c.get(x, 0)) for x in ("ok", "none", "missing")},
                    **{f"chunk/gl_{x}": v for x, v in (rec.get("gl_meta") or {}).items()
                       if isinstance(v, (int, float))},
                    "todo_left": int((cands["status"] == "todo").sum())}, step=ci))
                if fails >= int(CFG["max_fail_chunks"]):
                    res["stopped"] = f"{fails} чанков подряд с ошибкой (последний {ci} из {len(chunks)})"
                    log(res["stopped"])
                    break
        st = cands["status"]
        new = cands["src"].to_numpy() == "gl"
        res["status"] = {str(a): int(b) for a, b in st.value_counts().items()}
        res["coverage"] = {str(s): float((g["status"] == "ok").mean()) for s, g in cands.groupby("set")}
        res["attempted"] = {str(s): float(g["status"].isin(["ok", "none"]).mean()) for s, g in cands.groupby("set")}
        left = int((st == "todo").sum())
        n_ok_new = int((st[new] == "ok").sum())
        n_miss_new = int((st[new] == "missing").sum())
        res["missing_new"] = n_miss_new
        bad = [c for c in res["chunks"] if "error" in c]
        # раннер ничего не посчитал (окружение, образ, вход): нет ни одного скора, ≥ FAIL_MIN попыток без скора или все
        # чанки упали; повтор только «вечных» None после кэша — не провал (покрытие сверяет merge)
        if ((len(cands) and not (st == "ok").any()) or (int(new.sum()) >= int(CFG["fail_min"]) and not n_ok_new)
                or (bad and len(bad) == len(res["chunks"]))):
            res["verdict"] = "FAIL"
        else:
            # недосчитано: todo (бюджет, упавшие чанки) или раннер не вернул заметную долю новых пар (missing —
            # бюджет run_gl кончился внутри чанка); missing перезапуск с --cache-from посчитает заново
            res["verdict"] = ("PARTIAL" if left or n_miss_new > float(CFG["miss_tol"]) * max(int(new.sum()), 1)
                              else "OK")
        write_out(cands, out_path)
    except Exception as e:
        res["verdict"] = "FAIL"
        res["error"] = repr(e)
        res["traceback"] = traceback.format_exc()[-3000:]
        log("ОШИБКА:", repr(e))
    finally:
        dump()
        summ = {"verdict": res["verdict"], "seconds": res.get("seconds"), "stopped": res.get("stopped"),
                **{x: res.get(x) for x in ("n_pairs", "n_mols", "cached", "cached_none", "missing_new")},
                **{f"{x}/{a}": b for x in ("status", "coverage", "attempted") for a, b in (res.get(x) or {}).items()}}
        wb_do(wb, lambda r: (r.summary.update({a: b for a, b in summ.items() if b is not None}), r.finish()))
    log(f"BCSIM VERDICT: {res['verdict']} (покрытие {res.get('coverage')}, статусы {res.get('status')}) → {out_path}")
    return res


if __name__ == "__main__":
    main()
'''


def kernel_config(bc_tag: str = "bc1", shard: int = 0, n_shards: int = 2, hours: float = 2.0, chunk_pairs: int = 10000,
                  reserve_s: float = 600.0, min_budget_s: float = 300.0, chunk_budget_s: float | None = None,
                  device: str | None = None, preseed: bool = True, max_chunks: int | None = None,
                  fail_min: int = 100, max_fail_chunks: int = 2, miss_tol: float = 0.05,
                  retry_none: bool = False, wandb: str | None = None, wandb_name: str | None = None) -> dict:
    """Конфигурация кернела шарда: бюджет — часы на весь кернел (чанк получает остаток минус reserve_s: run_gl
    добивает раннер через budget_s + 300 с), чанк — ~chunk_pairs пар (молекулы целиком); max_chunks — смоук / отладка;
    fail_min — столько попыток без единого скора — FAIL (раннер сломан); max_fail_chunks — столько упавших чанков
    подряд — стоп; miss_tol — доля новых пар без ответа раннера (missing), выше — PARTIAL; retry_none — не брать из
    кэша «вечные» None раннера; wandb — проект W&B (None — без него), wandb_name — имя прогона (слаг кернела)."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"шард {shard} из {n_shards}")
    return {"bc_tag": bc_tag, "shard": int(shard), "n_shards": int(n_shards), "hours": float(hours),
            "chunk_pairs": int(chunk_pairs), "reserve_s": float(reserve_s), "min_budget_s": float(min_budget_s),
            "chunk_budget_s": chunk_budget_s, "device": device, "preseed": bool(preseed), "max_chunks": max_chunks,
            "fail_min": int(fail_min), "max_fail_chunks": int(max_fail_chunks), "miss_tol": float(miss_tol),
            "retry_none": bool(retry_none), "wandb": wandb or None,
            "wandb_name": wandb_name or f"bcsim{shard}of{n_shards}",
            "built": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def kernel_source(cfg: dict) -> str:
    src = KERNEL.replace("__CONFIG__", repr(cfg)).replace("__SHARED__", shared_source())
    compile(src, "run.py", "exec")
    return src


def kernel_metadata(user: str, shard: int, cache_from: list[str] = (), suffix: str = "", image: str | None = None,
                    bccore: str = BCCORE) -> dict:
    """GPU T4 (machine_shape как у форков), образ GOOD_IMAGE; входы — выход bccore и пакеты ICEBERG/GLACIER, без
    данных соревнования (спектры уже в gl_queries.parquet); --cache-from — ещё выходы с прошлыми скорами GL."""
    if image is None:
        from prepare_kaggle_fusion import GOOD_IMAGE
        image = GOOD_IMAGE
    slug = f"{SLUG}{shard}{suffix}"
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": DATASETS + [f"{user}/{WHEEL_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [f"{user}/{bccore}"] + [c if "/" in c else f"{user}/{c}" for c in cache_from],
            "model_sources": [], "machine_shape": "NvidiaTeslaT4", "docker_image": image}


def build_kernels(user: str, n_shards: int = 2, only: list[int] | None = None, out: Path | None = None,
                  suffix: str = "", cache_from: list[str] = (), image: str | None = None, **cfg_kw) -> list[Path]:
    """Папки кернелов шардов: <out>/train_bcsim<k><suffix>/{run.py, kernel-metadata.json}."""
    root = out or config.artifacts_dir() / "kaggle"
    done = []
    for k in (only if only is not None else range(n_shards)):
        d = root / f"train_bcsim{k}{suffix}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / "run.py").write_text(kernel_source(kernel_config(shard=k, n_shards=n_shards,
                                                              **{"wandb_name": f"{SLUG}{k}{suffix}", **cfg_kw})))
        (d / "kernel-metadata.json").write_text(json.dumps(
            kernel_metadata(user, k, list(cache_from), suffix, image), indent=1))
        done.append(d)
    return done


# ---------------- inputs (этап bccore) ----------------

def _queries_with_row_id(art: Path, bdir: Path, meta: dict) -> pd.DataFrame:
    """Обучающие запросы набора BC с row_id (номер строки train.parquet): bc/<tag>/train_queries.parquet (bc-build
    воспроизводит популяции и пишет row_id), иначе файл, который bc-build взял (meta.train.queries_src)."""
    src = (meta.get("train") or {}).get("queries_src")
    for p in [bdir / "train_queries.parquet"] + ([Path(src)] if src and src.endswith(".parquet") else []):
        if p.exists():
            q = pd.read_parquet(p)
            if q.index.name == "row_id":
                q = q.reset_index()
            if "row_id" in q.columns:
                return q
            print(f"  {p}: без row_id — пропущен", flush=True)
    raise FileNotFoundError(f"нет обучающих запросов с row_id для {bdir} (bc-build воспроизводит их с row_id; "
                            "train_queries без row_id — от add-fp)")


def read_train_spectra(data: Path, row_ids, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Колонки SPEC_COLS строк train.parquet соревнования по row_id (индекс — row_id). Ошибка, если файл не тот: нет
    обязательных колонок спектра REQ_SPEC_COLS (CASMI_DATA → кадр признаков ltr/<tag>/train.parquet), row_id вне файла
    или аддукт / прекурсор расходятся с запросами (ref: row_id → CHECK_COLS; пропуск в ref не сверяется)."""
    import pyarrow.parquet as pq
    from casmi import io
    pf = pq.ParquetFile(data)
    have = set(pf.schema_arrow.names)
    miss = [x for x in REQ_SPEC_COLS if x not in have]
    if miss:
        raise ValueError(f"{data}: нет колонок спектра {miss} — не train.parquet соревнования "
                         "(CASMI_DATA указывает на кадр признаков?)")
    rid = np.asarray(row_ids, np.int64)
    n = pf.metadata.num_rows
    if len(rid) and (rid.min() < 0 or rid.max() >= n):
        raise ValueError(f"{data}: row_id запросов вне 0..{n - 1} — не тот train.parquet")
    spec = io.read_rows(data, rid, [x for x in SPEC_COLS if x in have])
    if ref is not None and len(spec):
        r = ref.reindex(spec.index)
        bad = np.zeros(len(spec), bool)
        if "adduct" in r.columns:
            a = r["adduct"]
            bad |= a.notna().to_numpy() & (a.astype(str).to_numpy() != spec["adduct"].astype(str).to_numpy())
        if "precursor_mz" in r.columns:
            x = pd.to_numeric(r["precursor_mz"], errors="coerce").to_numpy(np.float64)
            y = pd.to_numeric(spec["precursor_mz"], errors="coerce").to_numpy(np.float64)
            bad |= np.isfinite(x) & ~np.isclose(x, y, rtol=1e-9, atol=1e-6)
        if bad.any():
            raise ValueError(f"{data}: у {int(bad.sum())} строк запросов аддукт / прекурсор не совпадают со строкой "
                             f"train.parquet по row_id (например {spec.index[bad][:3].tolist()}) — не тот файл данных")
    return spec


def build_inputs(art: Path, bc_tag: str = "bc1", tag: str | None = None, bb_tag: str | None = None,
                 data_dir: Path | None = None, with_in_spec: bool = False) -> dict:
    """bc/<tag>/gl_cands.parquet, gl_queries.parquet, gl_inputs.json для кернелов bcsim (см. модуль). Молекулы
    обучения страта IN-SPEC (спектр запроса из MSG — вес 0 в BC-sim, §2.2) по умолчанию не скорятся: BC-sim — запросы
    OUT ∪ IN-STRUCT; with_in_spec — скорить и их. train.parquet сверяется (read_train_spectra)."""
    from casmi import adducts
    from casmi import blockgate as bg
    from casmi import io, validation
    t0 = time.time()
    bdir = art / "bc" / bc_tag
    meta = json.loads((bdir / "meta.json").read_text())
    tag = tag or meta.get("tag")
    bb_tag = bb_tag or meta.get("bb_tag")
    tinfo = meta.get("train") or {}
    cparts, qparts, info = [], [], {"bc_tag": bc_tag, "tag": tag, "bb_tag": bb_tag, "build_id": tinfo.get("build_id"),
                                    "eval_sets": [], "skipped": [], "with_in_spec": bool(with_in_spec)}
    if (bdir / "train_rows.parquet").exists():
        r = pd.read_parquet(bdir / "train_rows.parquet", columns=["molecule_id", "cand_smiles", "has_mh", "_fold"])
        r = r[r["has_mh"].fillna(0).to_numpy() == 1]
        qt = bdir / "train_qtab.parquet"
        spec = set()
        if not with_in_spec and qt.exists():
            qt = pd.read_parquet(qt, columns=["molecule_id", "_msg"])
            spec = set(qt.loc[qt["_msg"].astype(str).eq("IN-SPEC").to_numpy(), "molecule_id"].astype(str))
            r = r[~r["molecule_id"].astype(str).isin(spec).to_numpy()]
        info["in_spec_skipped"] = len(spec)
        if (r.groupby("molecule_id")["_fold"].nunique() > 1).any():
            raise ValueError("bcsim inputs: у молекулы обучения несколько фолдов")
        r = r.drop_duplicates(["molecule_id", "cand_smiles"])
        cparts.append(pd.DataFrame({"molecule_id": r["molecule_id"].astype(str).to_numpy(),
                                    "cand_smiles": r["cand_smiles"].to_numpy(), "set": "train", "split": "train",
                                    "fold": r["_fold"].to_numpy(np.int64), "modes": ""}))
        q = _queries_with_row_id(art, bdir, meta)
        qparts.append(q.loc[q[io.C_MOL].astype(str).isin(set(r["molecule_id"].astype(str))),
                            ["row_id", io.C_MOL] + [x for x in CHECK_COLS if x in q.columns]])
    split_q = {}
    for e in meta.get("eval_sets", []):
        s, mode = e["split"], e["mode"]
        fp = art / "ltr" / (bb_tag if mode == "bb" else tag) / f"eval_{s}_{mode}.parquet"
        wp = bdir / f"eval_{s}_{mode}_win.parquet"
        if not fp.exists() or not wp.exists():
            info["skipped"].append(f"{s}_{mode}")
            print(f"  {s}/{mode}: нет {fp if not fp.exists() else wp} — пропущен", flush=True)
            continue
        win = pd.read_parquet(wp, columns=["_row", "molecule_id", "_form", "blk_size"])
        f = pd.read_parquet(fp, columns=["molecule_id", "cand_smiles", "_form"])
        pos = win["_row"].to_numpy(np.int64)
        if len(pos) and (pos.max() >= len(f) or (f["molecule_id"].to_numpy()[pos] != win["molecule_id"].to_numpy()).any()
                         or (f["_form"].to_numpy()[pos] != win["_form"].to_numpy()).any()):
            raise ValueError(f"bcsim inputs: окно {wp.name} не совпадает с кадром {fp} (пересобран после bc-build?)")
        if s not in split_q:
            split_q[s] = validation.Split.load(art / "splits", s).queries
        mh = bg.has_mh_map(split_q[s])
        w = win[(win["blk_size"].to_numpy() >= 2) & (win["molecule_id"].map(mh).fillna(0).to_numpy() == 1)]
        cparts.append(pd.DataFrame({"molecule_id": w["molecule_id"].astype(str).to_numpy(),
                                    "cand_smiles": f["cand_smiles"].to_numpy()[w["_row"].to_numpy(np.int64)],
                                    "set": "valid", "split": s, "fold": -1, "modes": mode}))
        info["eval_sets"].append({"split": s, "mode": mode, "n_pairs": int(len(w)),
                                  "n_mols": int(w["molecule_id"].nunique())})
    for s, sq in split_q.items():
        qparts.append(sq.rename_axis("row_id").reset_index()[["row_id", io.C_MOL]
                                                             + [x for x in CHECK_COLS if x in sq.columns]])
    if not cparts:
        raise ValueError(f"bcsim inputs: в {bdir} нет ни строк обучения, ни окон валидации")
    c = pd.concat(cparts, ignore_index=True)
    c["molecule_id"] = c["molecule_id"].astype(str)
    both = set(c.loc[c["set"] == "train", "molecule_id"]) & set(c.loc[c["set"] == "valid", "molecule_id"])
    if both:
        raise ValueError(f"bcsim inputs: molecule_id и в обучении, и в валидации: {sorted(both)[:5]}")
    c = (c.groupby(["molecule_id", "cand_smiles"], sort=False)
         .agg(set=("set", "first"), split=("split", "first"), fold=("fold", "first"),
              modes=("modes", lambda x: ",".join(sorted({v for v in x if v}))))
         .reset_index())[CAND_COLS]
    q = pd.concat(qparts, ignore_index=True)
    q[io.C_MOL] = q[io.C_MOL].astype(str)
    q = q[q[io.C_MOL].isin(set(c["molecule_id"]))]
    ref = q.drop_duplicates("row_id").set_index("row_id")
    q = q[["row_id", io.C_MOL]].drop_duplicates()
    data = (data_dir or config.find_data_dir()) / "train.parquet"
    spec = read_train_spectra(data, q["row_id"].unique(), ref)
    info["data"] = str(data)
    info["spec_cols_missing"] = [x for x in SPEC_COLS if x not in spec.columns]
    gq = q.merge(spec, left_on="row_id", right_index=True, how="left", validate="many_to_one")
    gq.insert(1, io.C_SPEC, "r" + gq["row_id"].astype(np.int64).astype(str))
    # нейтральная масса, как te['nm'] ноутбука (chem.neutral_mass: разбор аддукта с массой электрона) — вход build_ice_input
    gq["nm"] = adducts.neutral_masses(gq["precursor_mz"].to_numpy(np.float64), gq["adduct"].to_numpy(), table=None)
    gq = gq.sort_values([io.C_MOL, "row_id"], kind="stable").reset_index(drop=True)
    no_q = set(c["molecule_id"]) - set(gq[io.C_MOL])
    if no_q:
        raise ValueError(f"bcsim inputs: нет спектров у {len(no_q)} молекул ({sorted(no_q)[:5]})")
    c.to_parquet(_dst(bdir / "gl_cands.parquet"), index=False)
    gq.to_parquet(_dst(bdir / "gl_queries.parquet"), index=False)
    info.update(n_pairs={str(k): int(v) for k, v in c["set"].value_counts().items()},
                n_mols={str(k): int(v) for k, v in c.groupby("set")["molecule_id"].nunique().items()},
                n_spectra=int(len(gq)), seconds=round(time.time() - t0))
    _write_text(bdir / "gl_inputs.json", json.dumps(info, indent=1, ensure_ascii=False))
    sets = ["{split}_{mode}".format(**x) for x in info["eval_sets"]]
    print(f"  входы GL: пары {info['n_pairs']}, молекулы {info['n_mols']}, спектров {len(gq)}; "
          f"окна валидации {sets}, пропущены {info['skipped']} ({info['seconds']}s)", flush=True)
    return info


# ---------------- merge (этап bcsimtrain) ----------------

def _dst(p: Path) -> Path:
    """Символическая ссылка (вход прошлого этапа Kaggle — read-only) снимается, файл пишется заново."""
    p = Path(p)
    if p.is_symlink():
        p.unlink()
    return p


def _write_text(p: Path, text: str) -> None:
    p = Path(p)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def merge_scores(art: Path, bc_tag: str = "bc1", min_cov: float = MIN_COV) -> dict:
    """Шарды bc/gl/gl_scores_<k>of<n>.parquet → bc/gl_scores.parquet. Проверки: все k из n на месте; сборка bc шардов
    = текущей (meta.train.build_id); подписи спектров = посчитанным по текущему gl_queries; у каждого шарда — ровно его
    пары gl_cands; покрытие обучения ≥ min_cov (иначе ошибка — шард досчитать перезапуском с --cache-from)."""
    bdir = art / "bc" / bc_tag
    files = {}
    for p in sorted((art / "bc" / "gl").glob("gl_scores_*of*.parquet")):
        m = SHARD_RE.fullmatch(p.name)
        if m:
            files.setdefault((int(m.group(1)), int(m.group(2))), p)
    if not files:
        raise FileNotFoundError(f"нет шардов {art / 'bc' / 'gl'}/gl_scores_<k>of<n>.parquet (этап bcsim)")
    ns = {n for _, n in files}
    if len(ns) != 1:
        raise ValueError(f"шарды разной нарезки: {sorted(files)}")
    n = ns.pop()
    miss = sorted(set(range(n)) - {k for k, _ in files})
    if miss:
        raise ValueError(f"нет шардов {miss} из {n} (подключить их кернелы: --bcsim-after)")
    meta = json.loads((bdir / "meta.json").read_text())
    build_id = (meta.get("train") or {}).get("build_id")
    cands = pd.read_parquet(bdir / "gl_cands.parquet")
    te = pd.read_parquet(bdir / "gl_queries.parquet")
    sig = {m: query_sig(g) for m, g in te.groupby("molecule_id", sort=False)}
    parts = []
    for (k, _), p in sorted(files.items()):
        d = pd.read_parquet(p)
        got = set(d["build"].astype(str))
        if got != {str(build_id)}:
            raise ValueError(f"{p.name}: скоры GL для сборки bc {sorted(got)}, строки {bc_tag} — {build_id}: "
                             "перезапустить bcsim (кэш по SMILES сохранит посчитанное)")
        bad = d["qsig"].to_numpy() != d["molecule_id"].map(sig).to_numpy()
        if bad.any():
            raise ValueError(f"{p.name}: спектры {d.loc[bad, 'molecule_id'].nunique()} молекул изменились — "
                             "перезапустить bcsim")
        want = cands[shard_mask(cands, k, n)]
        if (len(d) != len(want) or set(zip(d["molecule_id"], d["cand_smiles"]))
                != set(zip(want["molecule_id"], want["cand_smiles"]))):
            raise ValueError(f"{p.name}: пары шарда ≠ gl_cands ({len(d)} против {len(want)})")
        parts.append(d)
    g = pd.concat(parts, ignore_index=True)
    g["gl"] = pd.to_numeric(g["gl"], errors="coerce").astype(np.float64)
    ok = np.isfinite(g["gl"].to_numpy())
    # покрытие для min_cov — доля пар, которые раннер обработал (ok или «вечный» none: и на тесте он их не покроет —
    # это членский dropout BC-sim); missing / todo — шард недосчитан. Доля со скором — отдельно (scored)
    att = g["status"].astype(str).isin(["ok", "none"]).to_numpy()
    sets = sorted(g["set"].unique())
    cov = {str(s): float(att[(g["set"] == s).to_numpy()].mean()) for s in sets}
    scored = {str(s): float(ok[(g["set"] == s).to_numpy()].mean()) for s in sets}
    summary = {"bc_tag": bc_tag, "build_id": build_id, "n_shards": n, "files": [str(p) for p in files.values()],
               "n_pairs": int(len(g)), "coverage": cov, "scored": scored,
               "status": {str(a): int(b) for a, b in g["status"].value_counts().items()},
               "src": {str(a): int(b) for a, b in g["src"].value_counts().items()}, "min_cov": min_cov}
    g.to_parquet(_dst(art / "bc" / "gl_scores.parquet"), index=False)
    _write_text(art / "bc" / "gl_scores.json", json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"  GL: {len(g)} пар из {n} шардов, обработано {cov}, со скором {scored}, статусы {summary['status']} → "
          f"{art / 'bc' / 'gl_scores.parquet'}", flush=True)
    if cov.get("train", 0.0) < min_cov:
        raise SystemExit(f"обработано раннером GL {cov.get('train', 0.0):.3f} пар обучения < {min_cov} (missing / todo "
                         f"{summary['status']}): шарды недосчитаны — перезапуск кернела шарда с --cache-from")
    return summary


# ---------------- заглушки GL и самопроверка ----------------

FAKE_FUSE = r'''"""Заглушка fuse (casmi26-iceberg) для самопроверки scripts/prepare_kaggle_bcsim.py."""


def build_ice_input(te, cands):
    items = []
    for m, g in te.groupby("molecule_id", sort=False):
        c = cands.get(m)
        if not c:
            continue
        sp = [{"adduct": a, "precursor_mz": float(p), "n_peaks": len(mz)}
              for a, p, mz in zip(g["adduct"], g["precursor_mz"], g["ms2_mzs"])]
        items.append({"mid": str(m), "spectra": sp, "cands": list(c)})
    return items
'''

FAKE_GL_FUSE = r'''"""Заглушка gl_fuse (casmi26-glacier): скор — функция (молекула, SMILES); вызовы — в calls.jsonl."""
import json, os, zlib


def run_gl(pkg_dir, items, workdir='/tmp/gl_work', device='cuda', budget_s=2400.0, site='/tmp/ice_site', wheels=None,
           python=None, extra_args=(), grace_s=300.0, log=print):
    os.makedirs(workdir, exist_ok=True)
    out = {}
    for it in items:
        assert it['spectra'] and all(s['adduct'] == '[M+H]+' for s in it['spectra'])
        d = {}
        for s in it['cands']:
            if s.startswith('X'):              # раннер вернул None
                d[s] = None
            elif not s.startswith('M'):        # «M…» — раннер пропустил кандидата
                d[s] = (zlib.crc32((it['mid'] + '|' + s).encode()) % 1000) / 1000.0
        out[it['mid']] = d
    with open(os.path.join(workdir, 'gl_out.json.meta.json'), 'w') as f:
        json.dump({'status': 'ok', 'n_mols': len(items), 'n_cands': sum(len(it['cands']) for it in items),
                   'device': device}, f)
    with open(os.path.join(pkg_dir, 'calls.jsonl'), 'a') as f:
        f.write(json.dumps({'mids': [it['mid'] for it in items], 'n': sum(len(it['cands']) for it in items),
                            'budget_s': budget_s, 'extra_args': list(extra_args), 'wheels': wheels,
                            'site': site}) + '\n')
    return out
'''


def fake_gl_score(mol: str, smiles: str) -> float:
    """Скор заглушки FAKE_GL_FUSE для пары (молекула, SMILES)."""
    return (zlib.crc32(f"{mol}|{smiles}".encode()) % 1000) / 1000.0


def fake_packages(root: Path) -> dict:
    """Пакеты-заглушки ICEBERG/GLACIER в root (как в /kaggle/input: casmi26-iceberg/, casmi26-glacier/)."""
    ice, gl = root / "casmi26-iceberg", root / "casmi26-glacier"
    for d in (ice / "wheels", gl):
        d.mkdir(parents=True, exist_ok=True)
    (ice / "ice_runner.py").write_text("")
    (ice / "fuse.py").write_text(FAKE_FUSE)
    (gl / "gl_runner.py").write_text("")
    (gl / "gl_fuse.py").write_text(FAKE_GL_FUSE)
    return {"iceberg": ice, "glacier": gl}


def fake_queries(mols: list[str], nomh: tuple = ()) -> pd.DataFrame:
    """Спектры запросов в формате gl_queries: [M+H]+ и [M-H]- на молекулу (у nomh — только [M-H]-)."""
    rows = []
    for i, m in enumerate(mols):
        for j, add in enumerate(("[M+H]+", "[M-H]-")):
            if add == "[M+H]+" and m in nomh:
                continue
            rid = 100 * i + j
            rows.append({"row_id": rid, "molecule_id": m, "spectrum_id": f"r{rid}",
                         "ms2_mzs": np.array([50.0 + i, 77.5 + j]), "ms2_normalized_intensities": np.array([1.0, 0.5]),
                         "base_peak_intensity": 1.0, "adduct": add,
                         "ionization_mode": "positive" if add.endswith("+") else "negative",
                         "instrument_type": "timsTOF", "precursor_mz": 200.0 + i,
                         "collision_energy_orig": "20,40,60", "collision_energy_ev": np.array([20.0, 40.0, 60.0]),
                         "collision_energy_orig_units": "eV"})
    return pd.DataFrame(rows)


def fake_bc(bdir: Path, build_id: str = "b0") -> pd.DataFrame:
    """bc/<tag>/gl_cands.parquet, gl_queries.parquet, gl_inputs.json: 6 молекул обучения (фолды 0..3) и 3 валидации;
    у кандидатов X… раннер вернёт None, M… пропустит."""
    bdir.mkdir(parents=True, exist_ok=True)
    tr = [f"trE_{i:03d}" for i in range(6)]
    va = [f"sv_{i:05d}" for i in range(3)]
    c = []
    for i, m in enumerate(tr):
        for s in ("CCO", "COC", "XCC" if i == 0 else "OCC", "MCC" if i == 1 else "CCCO"):
            c.append({"molecule_id": m, "cand_smiles": s, "set": "train", "split": "train", "fold": i % 4, "modes": ""})
    for m in va:
        for s in ("CCO", "COC", "CC(C)O"):
            c.append({"molecule_id": m, "cand_smiles": s, "set": "valid", "split": "sv", "fold": -1, "modes": "a,c"})
    cands = pd.DataFrame(c)[CAND_COLS]
    cands.to_parquet(bdir / "gl_cands.parquet", index=False)
    fake_queries(tr + va).to_parquet(bdir / "gl_queries.parquet", index=False)
    (bdir / "gl_inputs.json").write_text(json.dumps({"build_id": build_id}))
    return cands


def run_rendered(root: Path, cfg: dict, input_dir: Path, timeout: float = 300) -> tuple[int, str, dict, pd.DataFrame]:
    """run.py кернела отдельным процессом (BCSIM_INPUT/WORK/OUT) → (код, лог, bcsim_result.json, выход шарда)."""
    root.mkdir(parents=True, exist_ok=True)
    run = root / "run.py"
    run.write_text(kernel_source(cfg))
    out, work = root / "out", root / "work"
    env = dict(os.environ, BCSIM_INPUT=str(input_dir), BCSIM_WORK=str(work), BCSIM_OUT=str(out),
               WANDB_MODE="disabled")   # код W&B кернела проходится, файлов прогона нет
    env.pop("PYTHONPATH", None)          # кернел — без пакета casmi
    r = subprocess.run([sys.executable, str(run)], capture_output=True, text=True, env=env, timeout=timeout,
                       cwd=str(root))
    res = json.loads((out / "bcsim_result.json").read_text()) if (out / "bcsim_result.json").exists() else {}
    p = out / "art" / "bc" / "gl" / f"gl_scores_{cfg['shard']}of{cfg['n_shards']}.parquet"
    return r.returncode, r.stdout + r.stderr, res, (pd.read_parquet(p) if p.exists() else pd.DataFrame())


def selftest() -> None:
    """Кернел на заглушках GL: два шарда, статусы ok / none / missing, кэш второго прогона, слияние шардов."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inp = tmp / "input"
        pk = fake_packages(inp)
        cands = fake_bc(inp / BCCORE / "art" / "bc" / "bc1")
        outs = []
        for k in range(2):
            cfg = kernel_config(shard=k, n_shards=2, preseed=False, device="cpu", chunk_pairs=5, wandb="selftest")
            rc, logs, res, d = run_rendered(tmp / f"s{k}", cfg, inp)
            assert rc == 0 and res["verdict"] == "OK", (rc, res.get("verdict"), logs[-2000:])
            assert len(d) == int(shard_mask(cands, k, 2).sum()) and (d["src"] == "gl").all()
            outs.append(tmp / f"s{k}" / "out")
        d = pd.concat([pd.read_parquet(next((o / "art" / "bc" / "gl").glob("*.parquet"))) for o in outs])
        st = d.set_index(["molecule_id", "cand_smiles"])["status"]
        assert st[("trE_000", "XCC")] == "none" and st[("trE_001", "MCC")] == "missing"
        ok = d[d["status"] == "ok"]
        assert np.allclose(ok["gl"], [fake_gl_score(m, s) for m, s in zip(ok["molecule_id"], ok["cand_smiles"])])
        calls = [json.loads(x) for x in (pk["glacier"] / "calls.jsonl").read_text().splitlines()]
        assert all(c["extra_args"] == ["--any-rdkit"] for c in calls) and len(calls) >= 3
        # второй прогон шарда 0 с прошлым выходом как кэшем: GL не вызывается для посчитанных пар
        (inp / "prev").mkdir()
        shutil.copytree(outs[0] / "art", inp / "prev" / "art")
        n_calls = len(calls)
        rc, logs, res, d0 = run_rendered(tmp / "s0b", kernel_config(shard=0, n_shards=2, preseed=False, device="cpu"),
                                         inp)
        assert rc == 0 and res["cached"] == int((d0["src"] == "cache").sum()) > 0, logs[-2000:]
        new = [json.loads(x) for x in (pk["glacier"] / "calls.jsonl").read_text().splitlines()][n_calls:]
        assert sum(c["n"] for c in new) == int((d0["src"] == "gl").sum())
        # слияние
        art = tmp / "art"
        shutil.copytree(inp / BCCORE / "art" / "bc" / "bc1", art / "bc" / "bc1")
        (art / "bc" / "bc1" / "meta.json").write_text(json.dumps({"train": {"build_id": "b0"}}))
        (art / "bc" / "gl").mkdir(parents=True)
        for o in outs:
            for p in (o / "art" / "bc" / "gl").glob("*.parquet"):
                shutil.copy(p, art / "bc" / "gl" / p.name)
        s = merge_scores(art, "bc1", min_cov=0.5)
        assert s["n_pairs"] == len(cands) and s["n_shards"] == 2
    print("SELFTEST OK")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернелов на Kaggle (папки artifacts/kaggle/train_bcsim<k>)")
    ap.add_argument("--bc-tag", default="bc1", help="строки BC: art/bc/<bc-tag>/gl_cands.parquet (этап bccore)")
    ap.add_argument("--shards", type=int, default=2, help="шардов (GPU-сессий; одновременно разрешено не больше 2)")
    ap.add_argument("--only", type=int, nargs="+", default=None, help="собрать только эти шарды")
    ap.add_argument("--hours", type=float, default=2.0, help="бюджет кернела шарда на GL, ч (≤ 4 T4-ч на все шарды)")
    ap.add_argument("--chunk-pairs", type=int, default=10000, help="пар (запрос, SMILES) на вызов run_gl")
    ap.add_argument("--max-chunks", type=int, default=None,
                    help="не больше стольких чанков (смоук настоящего GLACIER: --max-chunks 1 --chunk-pairs 300)")
    ap.add_argument("--retry-none", action="store_true", help="пары, на которые раннер вернул None, из кэша не брать")
    ap.add_argument("--cache-from", nargs="+", default=[],
                    help="кернелы с прошлыми скорами GL (kernel_sources: casmi-train-bcsimtrain, casmi-train-bcsim1, …)")
    ap.add_argument("--suffix", default="", help="суффикс слага/папки (перезапуск шарда: bcsim1r с --cache-from)")
    ap.add_argument("--docker-image", default=None, help="образ (по умолчанию GOOD_IMAGE из prepare_kaggle_fusion.py)")
    ap.add_argument("--selftest", action="store_true", help="кернел на заглушках GL локально")
    ap.add_argument("--wandb", default="casmi26",
                    help="проект W&B кернела (offline в /kaggle/working/wandb, группа blockgate; '' — без W&B)")
    sub = ap.add_subparsers(dest="cmd")
    i = sub.add_parser("inputs", help="этап bccore: gl_cands / gl_queries для кернелов bcsim")
    i.add_argument("--bc-tag", dest="bc_tag_sub", default="bc1")
    i.add_argument("--tag", default=None, help="набор признаков окон валидации (по умолчанию — из meta bc)")
    i.add_argument("--bb-tag", default=None, help="набор eval_<split>_bb (по умолчанию — из meta bc)")
    i.add_argument("--with-in-spec", action="store_true",
                   help="скорить и молекулы обучения страта IN-SPEC (в BC-sim у них вес 0)")
    m = sub.add_parser("merge", help="этап bcsimtrain: шарды → bc/gl_scores.parquet")
    m.add_argument("--bc-tag", dest="bc_tag_sub", default="bc1")
    m.add_argument("--min-cov", type=float, default=MIN_COV,
                   help="минимум доли пар обучения, обработанных раннером GL (ok или none)")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.cmd == "inputs":
        build_inputs(config.artifacts_dir(), args.bc_tag_sub, args.tag, args.bb_tag, with_in_spec=args.with_in_spec)
        return
    if args.cmd == "merge":
        merge_scores(config.artifacts_dir(), args.bc_tag_sub, args.min_cov)
        return
    if args.selftest:
        selftest()
    if not args.user:
        if not args.selftest:
            ap.error("нужен --user (или --selftest, inputs, merge)")
        return
    dirs = build_kernels(args.user, args.shards, args.only, suffix=args.suffix, cache_from=args.cache_from,
                         image=args.docker_image, bc_tag=args.bc_tag, hours=args.hours, chunk_pairs=args.chunk_pairs,
                         max_chunks=args.max_chunks, retry_none=args.retry_none, wandb=args.wandb or None)
    for d in dirs:
        print(f"кернел: {d}  →  kaggle kernels push -p {d} --accelerator NvidiaTeslaT4")
    after = [f"bcsim{k}{args.suffix if args.only is None or k in args.only else ''}" for k in range(args.shards)]
    nxt = ("смоук: в логе BCSIM VERDICT и bcsim_result.json (статусы, gl_meta), затем полный прогон без --max-chunks"
           if args.max_chunks is not None else
           "затем prepare_kaggle_train.py --stage bcsimtrain" + (f" --bcsim-after {' '.join(after)}" if args.suffix else ""))
    print(f"шардов {args.shards}, бюджет {args.hours} ч на шард, кэш из {args.cache_from or '—'}"
          + (f", не больше {args.max_chunks} чанков" if args.max_chunks is not None else "") + f"; {nxt}")


if __name__ == "__main__":
    main()
