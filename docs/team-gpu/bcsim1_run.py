"""BC-sim BlockGate+: скоры GLACIER обучающих запросов и валидации (scripts/prepare_kaggle_bcsim.py).

GLACIER — gl_fuse.run_gl / gl_runner из ahmedberatozer/casmi26-glacier (чекпойнт MassSpecGym из ms-pred, MIT), вход —
fuse.build_ice_input из ahmedberatozer/casmi26-iceberg; флаги раннера и подготовка окружения — как в ноутбуке Ч-мин.
Лицензия кода обёрток (fuse, gl_runner, gl_fuse, shim) не объявлена (SIM-4, docs/compliance-2026-10-15.md).
Выход: art/bc/gl/gl_scores_<k>of<n>.parquet и bcsim_result.json (итог — строка BCSIM VERDICT OK|PARTIAL|FAIL).
"""
import glob, hashlib, json, os, shutil, subprocess, sys, time, traceback, zlib

import numpy as np
import pandas as pd

CFG = {'bc_tag': 'bc1', 'shard': 1, 'n_shards': 2, 'hours': 3.2, 'chunk_pairs': 10000, 'reserve_s': 600.0, 'min_budget_s': 300.0, 'chunk_budget_s': None, 'device': None, 'preseed': True, 'max_chunks': None, 'fail_min': 100, 'max_fail_chunks': 2, 'miss_tol': 0.05, 'retry_none': False, 'built': '2026-10-16 07:23:09 UTC'}
INPUT = os.environ.get("BCSIM_INPUT", "/kaggle/input")
WORK = os.environ.get("BCSIM_WORK", "/tmp/bcsim")
OUT = os.environ.get("BCSIM_OUT", "/kaggle/working")
RDKIT = "2026.3.3"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


SPEC_COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev', 'collision_energy_orig_units']
SIG_COLS = ('spectrum_id', 'adduct', 'precursor_mz', 'instrument_type', 'collision_energy_orig', 'collision_energy_ev', 'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities')
OUT_COLS = ['molecule_id', 'cand_smiles', 'set', 'split', 'fold', 'modes', 'qsig', 'build', 'gl', 'status', 'src', 'chunk']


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
    log(f"BCSIM VERDICT: {res['verdict']} (покрытие {res.get('coverage')}, статусы {res.get('status')}) → {out_path}")
    return res


if __name__ == "__main__":
    main()
