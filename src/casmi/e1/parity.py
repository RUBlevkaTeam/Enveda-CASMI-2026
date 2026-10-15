"""Критерий паритета WP6 на псевдотесте: наша FPNet против fpnet_full1 / FPNet A (docs/compliance-2026-10-15.md, WP6).

Псевдотест (scripts/build_pseudotest.py, датасет kratosyan/casmi-pseudo: pseudo_test.parquet; ответы answers.csv
встраиваются в кернел) — структуры MassBank вне train, их не видела ни одна из сравниваемых моделей.

На молекулу:
  z — как Engine.model_logits в E006: 0.5 · (среднее логитов по спектрам + среднее по объединённым спектрам каждой
      полярности); банк из нескольких чекпойнтов усредняет логиты (fpnet.ModelBank), как пара A+B у pc_runner;
  истина — фингерпринт chem.raw_fingerprint(SMILES ответа)[fp_bits] (стандартизация как у пула: крупнейший фрагмент,
      без заряда, без стереохимии), масса и формула — chem.mol_props;
  соперники — строки пула в ±10 ppm от массы истины, кроме строк с её ключом (ключ ответа или score_key);
  window — MRR@25 истины среди соперников окна по f·z; formula — то же среди соперников той же формулы.
Виды z: mol (как у движка — по нему критерий), single (каждый спектр отдельно, среднее по спектрам молекулы),
merged (объединение по полярности). Молекулы весят одинаково.

Критерий (--gate CAND=REF1,REF2): mol_window и mol_formula кандидата не ниже, чем у каждого эталона, минус --delta
(0.01). Эталоны (fpnet_full1, fpnet_0/1 ahmedberatozer) — только для оценки в dev/обучающем кернеле, не в сабмите.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.e1 import chem, fpnet
from casmi.e1.spectra import merge_spectra

PPM = 10.0
K = 25
GATE_METRICS = ("mol_window", "mol_formula")
VIEWS = ("mol", "single", "merged")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_pool(pool_dir) -> dict:
    """Пул как у Data: pool_meta (по массе), pool_fp (packbits, mmap), fp_bits."""
    d = Path(pool_dir)
    pm = pd.read_parquet(d / "pool_meta.parquet", columns=["key", "mass", "formula"])
    mass = pm["mass"].to_numpy(np.float64)
    assert np.all(np.diff(mass) >= 0), "pool not mass-sorted"
    bits = np.load(d / "fp_bits.npy")
    return dict(mass=mass, key=pm["key"].astype(str).to_numpy(), formula=pm["formula"].astype(str).to_numpy(),
                fp=np.load(d / "pool_fp.npy", mmap_mode="r"), bits=bits, nbits=int(len(bits)))


def truth_records(answers: pd.DataFrame, bits: np.ndarray) -> dict:
    """molecule_id → {fp (nbits float32), mass, formula, keys}; маркушевы и неразборчивые ответы пропускаются."""
    out = {}
    for r in answers.itertuples(index=False):
        smi = str(r.smiles)
        if "*" in smi or "|" in smi:
            continue
        std = chem.standardize_smiles(smi, keep_charged=True) or smi
        props, fp = chem.mol_props(std), chem.raw_fingerprint(std)
        if props is None or fp is None:
            continue
        keys = {k for k in (getattr(r, "metric_key", None), chem.score_key(std), chem.score_key(smi))
                if isinstance(k, str) and k}
        contrib = getattr(r, "contributor", "")
        out[str(r.molecule_id)] = dict(fp=fp[bits].astype(np.float32), formula=props[0], mass=float(props[1]),
                                       keys=keys, contributor=contrib if isinstance(contrib, str) else "")
    return out


def molecule_spectra(test: pd.DataFrame) -> dict:
    """molecule_id → спектры {mz, it, mode, adduct, prec, ce, ce_n} (как pc_runner E006 читает test.parquet)."""
    out = {}
    for mid, sub in test.groupby("molecule_id", sort=True):
        specs = []
        for r in sub.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            specs.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                              mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                              ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        out[str(mid)] = specs[:16]
    return out


def _item(mz, it, prec, adduct, ce, n_merged, mode) -> dict:
    pm, pi = fpnet.prep_peaks(mz, it, prec)
    ok = ce is not None and not np.isnan(ce)
    return dict(mz=pm, it=pi, prec=float(prec), adduct_ix=chem.adduct_index(adduct), ce=float(ce) if ok else 0.0,
                ce_known=1.0 if ok else 0.0, n_merged=min(int(n_merged), 8), mode=float(mode))


def molecule_items(specs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Входы сети молекулы: по спектру и по объединённому спектру каждой полярности (прекурсор — медиана, аддукт —
    самый частый, при равенстве первый; CE — среднее известных), как Engine.model_logits."""
    single = [_item(s["mz"], s["it"], s["prec"], s["adduct"], s["ce"], s["ce_n"], s["mode"]) for s in specs]
    merged = []
    for md in (1, -1):
        grp = [s for s in specs if s["mode"] == md]
        if not grp:
            continue
        mz, it = merge_spectra([(s["mz"], s["it"]) for s in grp])
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        merged.append(_item(mz, it, float(np.median([s["prec"] for s in grp])), max(adducts, key=adducts.count),
                            float(np.mean(ces)) if ces else np.nan, sum(max(1, int(s["ce_n"])) for s in grp), md))
    return single, merged


def window(pool: dict, t: dict) -> dict:
    """Соперники истины: строки пула в ±PPM от её массы без её ключей; F (n, nbits) float32."""
    m = t["mass"]; tol = m * PPM * 1e-6
    lo = int(np.searchsorted(pool["mass"], m - tol, "left")); hi = int(np.searchsorted(pool["mass"], m + tol, "right"))
    same_key = np.isin(pool["key"][lo:hi], list(t["keys"]))
    F = np.unpackbits(np.asarray(pool["fp"][lo:hi]), axis=1)[:, :pool["nbits"]].astype(np.float32)
    other = ~same_key
    return dict(F=F[other], form=pool["formula"][lo:hi][other] == t["formula"], in_pool=bool(same_key.any()))


def truth_ranks(z: np.ndarray, t: dict, w: dict) -> tuple[int, int]:
    """(ранг в окне, ранг в формуле) истины по f·z; ранги с 1, ничьи — в пользу истины (как window_mrr)."""
    zt = float(t["fp"] @ z)
    gt = (w["F"] @ z) > zt
    return int(gt.sum()) + 1, int(gt[w["form"]].sum()) + 1


def rr(rank: int) -> float:
    return 1.0 / rank if rank <= K else 0.0


def score_bank(bank, mols: dict, truths: dict, windows: dict) -> dict:
    """Метрики одного банка: {mol,single,merged}_{window,formula}, число молекул; по вкладчикам — mol_window."""
    per = {f"{v}_{k}": [] for v in VIEWS for k in ("window", "formula")}
    contrib: dict[str, list] = {}
    for mid, t in truths.items():
        single, merged = molecule_items(mols[mid])
        zs, _ = bank.logits_el(single)
        zm, _ = bank.logits_el(merged)
        w = windows[mid]
        views = {"mol": [0.5 * (zs.mean(0) + zm.mean(0))], "single": list(zs), "merged": list(zm)}
        for v, zz in views.items():
            ranks = [truth_ranks(z.astype(np.float32), t, w) for z in zz]
            per[f"{v}_window"].append(np.mean([rr(a) for a, _ in ranks]))
            per[f"{v}_formula"].append(np.mean([rr(b) for _, b in ranks]))
        contrib.setdefault(t["contributor"], []).append(per["mol_window"][-1])
    res = {k: float(np.mean(v)) if v else 0.0 for k, v in per.items()}
    res["n_mol"] = len(truths)
    res["mol_window_by_contributor"] = {c: [round(float(np.mean(v)), 4), len(v)] for c, v in sorted(contrib.items())}
    return res


def gate(results: dict, specs: list[str], delta: float) -> dict:
    """CAND=REF1,REF2: метрики GATE_METRICS кандидата ≥ эталона − delta для каждого найденного эталона."""
    out = {}
    for spec in specs:
        cand, refs = spec.split("=", 1)
        if cand not in results:
            out[spec] = dict(ok=None, note=f"нет банка {cand}")
            continue
        rows, ok = [], True
        for ref in [r for r in refs.split(",") if r]:
            if ref not in results:
                rows.append(dict(ref=ref, note="нет эталона"))
                continue
            for m in GATE_METRICS:
                c, r = results[cand][m], results[ref][m]
                good = c >= r - delta
                ok &= good
                rows.append(dict(ref=ref, metric=m, cand=round(c, 4), ref_value=round(r, 4), diff=round(c - r, 4), ok=good))
        has_ref = any("metric" in x for x in rows)
        out[spec] = dict(ok=ok if has_ref else None, rows=rows)
    return out


def run(args) -> dict:
    import torch

    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pool = load_pool(args.pool)
    answers = pd.read_csv(args.answers)
    test = pd.read_parquet(args.test)
    mols = molecule_spectra(test)
    truths = {m: t for m, t in truth_records(answers, pool["bits"]).items() if m in mols}
    windows = {m: window(pool, t) for m, t in truths.items()}
    try:
        import rdkit
        rdv = rdkit.__version__
    except ImportError:
        rdv = None
    info = dict(n_answers=int(len(answers)), n_mol=len(truths), n_test_mol=len(mols), rdkit=rdv, nbits=pool["nbits"],
                truth_in_pool=int(sum(w["in_pool"] for w in windows.values())),
                window_median=float(np.median([len(w["F"]) for w in windows.values()])) if windows else 0.0,
                formula_median=float(np.median([int(w["form"].sum()) for w in windows.values()])) if windows else 0.0)
    log("parity:", json.dumps(info, ensure_ascii=False))
    results = {}
    for spec in args.bank:
        name, paths = spec.split("=", 1)
        paths = [p for p in paths.split(",") if p]
        bank = fpnet.ModelBank(paths, device=device)
        assert bank.nbits == pool["nbits"], (name, bank.nbits, pool["nbits"])
        results[name] = score_bank(bank, mols, truths, windows)
        results[name]["paths"] = paths
        del bank
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"parity {name}: " + ", ".join(f"{k} {results[name][k]:.4f}" for k in
                                           [f"{v}_{m}" for v in VIEWS for m in ("window", "formula")]))
    g = gate(results, args.gate or [], args.delta)
    for spec, r in g.items():
        verdict = {True: "PASS", False: "FAIL", None: "нет эталонов"}[r["ok"]]
        log(f"PARITY {spec}: {verdict} " + "; ".join(
            f"{x['ref']} {x['metric']} {x['cand']:.4f} vs {x['ref_value']:.4f} ({x['diff']:+.4f})" if "metric" in x
            else f"{x.get('ref', '')}: {x.get('note', '')}" for x in r.get("rows", [])))
    res = dict(info=info, results=results, gate=g, delta=args.delta, seconds=round(time.time() - t0, 1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if args.strict and any(r["ok"] is False for r in g.values()):
        raise SystemExit("PARITY FAIL")
    return res
