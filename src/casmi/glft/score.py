"""Трек B: скоринг GLACIER и модель для дообучения на чистом ядре casmi.glr (замена glft/runner.py, WP11 / R9).

Ядро — casmi.glr (clean room по docs/glr-spec.md): канонизация SMILES, план молекулы, задания, Featurizer, Predictor,
цикл чанков score_all, скор gl_ex_mean. Здесь только обвязка трека B:
  read_checkpoint / build_model / load_model — чекпойнт {hyper_parameters, state_dict} без пина sha256 (у каждого
      дообучения свой файл); для скоринга — eval и заморозка;
  linsat_scope — вариант LinSAT glr в joint_model вендора на время прогона (по умолчанию DEFAULT_LINSAT: на эталонах GL
      точное равенство, EXPERIMENTS §39; прежний glft/runner.py считал с вендорным LinSATNet — это linsat='official',
      с ним его скоры воспроизводятся точно, EXPERIMENTS §40); после прогона у вендора снова своя функция — скоринг
      не меняет дообучение в том же процессе;
  canon_heavy, batch_to_device — для цикла дообучения (casmi.glft.train);
  items_from_queries / scores_frame — пары и спектры в формате gl_queries ↔ in.json / out.json (docs/glr-spec.md
      §1.2–1.3);
  run — прогон в процессе: out.json (+ .meta.json) в порядке §1.5, но без site колёс, выгрузки модулей и пина;
  main — CLI для кернелов:
      python -m casmi.glft.score in.json out.json --ckpt glacier.pt [--device cuda] [--budget SEC] [--bs 32]
          [--chunk-jobs N] [--site DIR] [--linsat NAME] [--quiet]
Вендор ms-pred — casmi.glft.msp (src/casmi/glft/vendor, MIT).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import traceback

import numpy as np

from casmi.glft import msp
from casmi.glr.api import CUBLAS_CFG, GIB, Log, _pred_stats, align_onehot, write_json
from casmi.glr.core import _CANON, Predictor, build_plans, score_all, smiles_ok
from casmi.glr.pins import DEFAULT_LINSAT

RUNNER = "casmi.glft.score"
CHUNK_JOBS = 3000            # порог заданий чанка, как у CLI glr
ERR_TAIL = 3000              # хвост traceback в errors при status error
LOG_TAIL = 40
Q_MOL, Q_CAND = "molecule_id", "cand_smiles"
# поле спектра in.json ← колонка gl_queries / test.parquet
SPEC_FIELDS = (("mz", "ms2_mzs"), ("it", "ms2_normalized_intensities"), ("prec", "precursor_mz"), ("adduct", "adduct"),
               ("mode", "ionization_mode"), ("instrument", "instrument_type"), ("ce_ev", "collision_energy_ev"),
               ("ce_orig", "collision_energy_orig"), ("ce_units", "collision_energy_orig_units"),
               ("sid", "spectrum_id"))
LIST_FIELDS = ("mz", "it", "ce_ev")


# ---------------- модель ----------------

def read_checkpoint(path) -> tuple[dict, dict]:
    """Чекпойнт {hyper_parameters, state_dict} → (гиперпараметры без ключей на '_', state_dict); weights_only=True."""
    import torch
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    hp = {k: v for k, v in obj["hyper_parameters"].items() if not str(k).startswith("_")}
    return hp, obj["state_dict"]


def build_model(hp: dict, sd: dict | None = None):
    """JointModel вендора по hp; с sd — выравнивание таблиц one-hot под чекпойнт (glr.api.align_onehot, глобально для
    процесса) и строгая загрузка весов. Режим и requires_grad — как после конструктора (для дообучения)."""
    msp.load()
    from ms_pred import common
    from ms_pred.glacier.joint_model import JointModel
    if sd is not None:
        align_onehot(common, sd)
    model = JointModel(**hp)
    if sd is not None:
        model.load_state_dict(sd, strict=True)
    return model


def load_model(path, device, log=print):
    """Модель для скоринга: build_model из чекпойнта на device, eval, параметры заморожены, _predict_prepared (вендор
    не переключает режим сам). Вариант LinSAT — глобал вендора, его ставит linsat_scope."""
    hp, sd = read_checkpoint(path)
    model = build_model(hp, sd).to(device)
    model.eval()
    model.freeze()
    model._predict_prepared = True
    n_par = sum(p.numel() for p in model.parameters())
    log(f"GLACIER {path}: {n_par:,} параметров, {device}")
    return model


@contextlib.contextmanager
def linsat_scope(name: str | None = None):
    """Вариант LinSAT glr (name or DEFAULT_LINSAT) в ms_pred.glacier.joint_model на время блока → имя варианта; на
    выходе (и при исключении) — прежняя функция. Неизвестное имя — KeyError до подмены."""
    from casmi.glr.linsat import JOINT_MODEL, set_linsat
    msp.load()
    jm = sys.modules[JOINT_MODEL]
    prev = jm.linsat_layer
    name = name or DEFAULT_LINSAT
    set_linsat(name)
    try:
        yield name
    finally:
        jm.linsat_layer = prev


def canon_heavy(smi) -> tuple[str | None, int]:
    """SMILES → (каноническая форма раннера glr или None — отказ, число тяжёлых атомов) по записи smiles_ok
    (docs/glr-spec.md §2.11). Вендор должен быть подключён (msp.load)."""
    smiles_ok(smi)
    rec = _CANON[smi]
    return rec[0], rec[1]


def batch_to_device(batch: dict, device) -> dict:
    """Собранный батч (IntenDataset.collate_fn) → новый словарь: тензоры, в том числе во вложенных словарях
    (graphormer_input), на device; прочие значения (имена, numpy-массивы) — как есть."""
    import torch

    def move(v):
        if isinstance(v, torch.Tensor):
            return v.to(device, non_blocking=True)
        if isinstance(v, dict):
            return {k: move(x) for k, x in v.items()}
        return v

    return {k: move(v) for k, v in batch.items()}


# ---------------- кадры трека B ↔ in.json / out.json ----------------

def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _floats(v):
    """Значение колонки-списка → список python float; None / NaN → None, скаляр → список из одного числа."""
    if _missing(v):
        return None
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return [float(x) for x in a]


def _scalar(v):
    """Скаляр numpy / python → python-значение для JSON; None / NaN → None."""
    if _missing(v):
        return None
    if isinstance(v, np.generic):
        v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
    return v


def spectrum_item(row: dict) -> dict:
    """Строка спектра (колонки gl_queries / test.parquet) → спектр in.json (§1.2); отсутствующая колонка — поле None."""
    sp = {}
    for field, col in SPEC_FIELDS:
        v = row.get(col)
        sp[field] = _floats(v) if field in LIST_FIELDS else _scalar(v)
    if sp["prec"] is not None:
        sp["prec"] = float(sp["prec"])
    return sp


def items_from_queries(cands, queries, adducts=("[M+H]+",)) -> list[dict]:
    """Вход раннера из пар (molecule_id, cand_smiles) и спектров запросов (формат gl_queries) → [{mid, cands, spectra}].

    Молекулы — в порядке первого появления в cands, кандидаты — без повторов в порядке первого вхождения; спектры —
    строки queries этой молекулы в их порядке, только с аддуктом из adducts (None — все). Молекула без таких спектров
    остаётся во входе с пустым списком: раннер вернёт ей null (статус none в scores_frame), а не пропуск."""
    mids = [str(m) for m in cands[Q_MOL]]
    by_mol: dict[str, list] = {}
    for m, s in zip(mids, cands[Q_CAND]):
        by_mol.setdefault(m, []).append(s)
    want = None if adducts is None else set(adducts)
    spectra: dict[str, list] = {m: [] for m in by_mol}
    q = queries[queries[Q_MOL].astype(str).isin(set(by_mol))]
    for row in q.to_dict("records"):
        if want is not None and row.get("adduct") not in want:
            continue
        spectra[str(row[Q_MOL])].append(spectrum_item(row))
    return [{"mid": m, "cands": list(dict.fromkeys(cs)), "spectra": spectra[m]} for m, cs in by_mol.items()]


def scores_frame(result: dict, cands):
    """out.json раннера → кадр (gl, status) с индексом cands, строка на пару. Статусы как у шардов bcsim: ok — конечный
    скор; none — раннер вернул null; missing — пары нет в ответе."""
    import pandas as pd
    gl, status = [], []
    for m, s in zip(cands[Q_MOL].astype(str), cands[Q_CAND]):
        d = result.get(m) if isinstance(result, dict) else None
        if not isinstance(d, dict) or s not in d:
            gl.append(np.nan)
            status.append("missing")
            continue
        v = d[s]
        f = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
        ok = math.isfinite(f)
        gl.append(f if ok else np.nan)
        status.append("ok" if ok else "none")
    return pd.DataFrame({"gl": np.asarray(gl, np.float64), "status": status}, index=cands.index)


# ---------------- прогон ----------------

def _empty_out(mols: list) -> dict:
    """All-null выход: ключи — str(mid) по первому вхождению, кандидаты без повторов (§1.3)."""
    out = {}
    for m in mols:
        out[str(m.get("mid"))] = dict.fromkeys(m.get("cands") or [])
    return out


def run(mols: list, ckpt, out, device: str = "cuda", budget: float = 0.0, bs: int = 32, chunk_jobs: int = CHUNK_JOBS,
        log=None, linsat: str | None = None) -> dict:
    """Скоринг молекул in.json (список словарей) чекпойнтом ckpt → meta; out.json и out.json.meta.json пишутся атомарно.

    Порядок glr (docs/glr-spec.md §1.5): all-null out.json; модель (cuda без CUDA → cpu); планы всех молекул;
    score_all с записью out.json после каждого завершённого чанка; финал — out.json, затем meta. Бюджет budget > 0 (с)
    считается от начала вызова, включая загрузку модели. Статус ok | budget | error (исключение: скоры завершённых
    чанков остаются, traceback — в errors)."""
    log = log or Log()
    out = os.fspath(out)
    t0 = time.time()
    deadline = t0 + budget if budget and budget > 0 else math.inf
    res = _empty_out(mols)
    meta = dict(model="glacier", status="error", n_mols=len(res), n_mols_scored=0, n_mols_covered=0,
                n_cands=sum(len(v) for v in res.values()), n_scored=0, errors=[])
    write_json(out, res)
    try:
        import rdkit
        import torch
        meta.update(rdkit=rdkit.__version__, torch=torch.__version__)
        dev = str(device)
        if dev.startswith("cuda") and not torch.cuda.is_available():
            log(f"{dev} недоступно -> cpu")
            dev = "cpu"
        meta["device"] = dev
        with linsat_scope(linsat) as name:
            meta["linsat"] = name
            model = load_model(ckpt, dev, log=log)
            meta["t_load"] = round(time.time() - t0, 2)
            pred = Predictor(model, dev, bs, log)
            plans = build_plans(mols, meta["errors"])
            meta["n_mols_covered"] = sum(1 for p in plans.values() if p)
            finished, n_bad = score_all(mols, plans, pred, res, meta, chunk_jobs=chunk_jobs, deadline=deadline,
                                        save=lambda: write_json(out, res), log=log)
        meta.update(_pred_stats(pred, n_bad))
        if dev.startswith("cuda"):
            meta["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
        meta["status"] = "ok" if finished else "budget"
    except Exception as e:
        meta["status"] = "error"
        meta["errors"].append(traceback.format_exc()[-ERR_TAIL:])
        log("ERROR", repr(e)[:300])
    meta["seconds"] = round(time.time() - t0, 2)
    meta.update(runner=RUNNER, ckpt=str(ckpt))
    if isinstance(log, Log):
        meta["log_tail"] = log.lines[-LOG_TAIL:]
    write_json(out, res)
    write_json(out + ".meta.json", meta)
    log("status", meta["status"], {k: meta.get(k) for k in ("n_mols", "n_mols_covered", "n_mols_scored", "n_cands",
                                                            "n_scored")})
    return meta


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m casmi.glft.score",
                                 description="GLACIER candidate scoring for track B (casmi.glr core)")
    ap.add_argument("inp", help="in.json: [{mid, cands, spectra}]")
    ap.add_argument("out", help="out.json (+ out.json.meta.json)")
    ap.add_argument("--ckpt", required=True, help="checkpoint {hyper_parameters, state_dict}")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=float, default=0.0, help="wall-clock budget, s (<= 0: none)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--chunk-jobs", type=int, default=CHUNK_JOBS)
    ap.add_argument("--site", default=None, help="site dir prepended to sys.path before RDKit / vendor imports")
    ap.add_argument("--linsat", default=None, help=f"LinSAT variant of casmi.glr (default {DEFAULT_LINSAT})")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """CLI: детерминизм torch как у glr (§3.8, до импорта torch — CUBLAS_WORKSPACE_CONFIG), site и вендор, run.
    Код выхода 0 при любом статусе прогона; нечитаемый in.json — исключение."""
    a = parse(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_CFG)
    log = Log(a.quiet)
    with open(a.inp, "rb") as f:
        mols = json.load(f)
    if not isinstance(mols, list) or not all(isinstance(m, dict) for m in mols):
        raise ValueError(f"{a.inp}: нужен список молекул, получен {type(mols).__name__}")
    msp.load(site=a.site)
    import torch
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    run(mols, a.ckpt, a.out, device=a.device, budget=a.budget, bs=a.bs, chunk_jobs=a.chunk_jobs, log=log,
        linsat=a.linsat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
