"""Трек B, G1 / G3: дообучение GLACIER (casmi.glft.train), мини-бенч V2 и ворота K1 (docs/glacier-ft-plan.md §3–4).

  python scripts/glft_train.py train --items artifacts/glft/data --init glacier.pt --out artifacts/glft/run_cal \\
         --mode cal --src AB --hours 1.0                                      # F-cal (G1), 1 ч
  python scripts/glft_train.py v2mini --data artifacts/glft/data --base glacier.pt \\
         --new artifacts/glft/run_cal/export_best.pt --n 300 --out artifacts/glft/run_cal/v2mini.json
  python scripts/glft_train.py k1 --summary artifacts/glft/run_cal/summary.json \\
         --v2mini artifacts/glft/run_cal/v2mini.json --out artifacts/glft/run_cal/k1.json

v2mini — по n молекул V2-A и V2-B (случайно, seed): свой скорер (casmi.glft.score на ядре casmi.glr) с базовым и новым
чекпойнтом на одних и тех же парах, iso-MRR GL в блоке и Δ (casmi.glft.evaluate.v2_compare).
K1 (заданы заранее; решение — по порядку изомеров, а не по косинусу: косинус в своём домене растёт почти всегда):
  сигнал — KILL, если Δ iso-MRR на V2-A < +0.01 или на V2-B < −0.01 (n = 300 на сплит, SE Δ ≈ 0.01–0.015);
  фрагменты — ONLY_F1, если Jaccard наборов фрагментов лучшего экспорта с официальной моделью на внутреннем val < 0.9
  (выбор фрагментов уехал — остаётся F1 с замороженным граформером);
  ресурсы — ONLY_F1, если элементов/с по стене (шаг GPU + ожидание загрузчика) < 25, OOM > 1% батчей или пропусков
  AMP > 5% шагов (за 11 ч < 1 млн элементов);
  иначе PASS; не хватает чисел — INCOMPLETE. Δ косинуса val A — только для справки.
→ k1.json (verdict, reasons, values, thresholds).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

K1_SPEED = 25.0          # элементов/с по стене
K1_OOM_SHARE = 0.01
K1_AMP_SKIP = 0.05
K1_JAC = 0.9             # Jaccard наборов фрагментов с официальной моделью (внутренний val, худший источник)
K1_ISO_A = 0.01          # Δ iso-MRR V2-A не меньше
K1_ISO_B = -0.01         # Δ iso-MRR V2-B не меньше


def cmd_v2mini(a) -> dict:
    from casmi.glft import evaluate as ev
    from casmi.glft import score
    t0 = time.time()
    data = Path(a.data)
    c = pd.read_parquet(data / "v2_cands.parquet")
    q = pd.read_parquet(data / "v2_queries.parquet")
    rng = np.random.default_rng(a.seed)
    take = []
    for s in a.splits:
        mids = np.array(sorted(c.loc[c["split"] == s, "molecule_id"].unique()))
        if len(mids):
            take += list(rng.choice(mids, min(a.n, len(mids)), replace=False))
    c = c[c["molecule_id"].isin(set(take))].reset_index(drop=True)
    items = score.items_from_queries(c, q)
    res, metas = {}, {}
    tmp = Path(tempfile.mkdtemp())
    for name, ck in (("base", a.base), ("new", a.new)):
        out = str(tmp / f"{name}.json")
        metas[name] = score.run(items, ck, out, device=a.device, budget=a.budget_min * 60, bs=a.bs)
        r = json.load(open(out))
        res[name] = {(m, s): v for m, d in r.items() for s, v in d.items() if v is not None}
    cmp_ = ev.v2_compare(c, res["base"], res["new"], a.n_boot)
    summ = {"n_mols": int(c["molecule_id"].nunique()), "n_pairs": int(len(c)), "splits": cmp_,
            "runner": {k: {x: m.get(x) for x in ("status", "n_scored", "pred_per_s", "seconds", "max_mem_gb")}
                       for k, m in metas.items()}, "seconds": round(time.time() - t0)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    for s, r in cmp_.items():
        d = r["cmp"]
        print(f"  {s}: n {r['n_eval']}, iso GL база {r['iso_base']} → новый {r['iso_new']} (случ. {r['rand']}); "
              f"Δ {d['delta']} [{d['ci'][0]}, {d['ci'][1]}] fix/brk {d['fix']}/{d['brk']}", flush=True)
    return summ


def k1_verdict(summary: dict, v2mini: dict | None) -> dict:
    """Ворота K1 по сводке обучения и мини-бенчу V2 (пороги — константы K1_*)."""
    speed = summary.get("items_per_s_wall", summary.get("items_per_s_train"))
    steps = max(summary.get("step", 0) or 0, 1)
    oom = (summary.get("n_oom", 0) or 0) / steps
    amp = summary.get("amp_skip_share", (summary.get("amp_skipped", 0) or 0) / steps)
    res_ok = None if speed is None else bool(speed >= K1_SPEED and oom <= K1_OOM_SHARE and amp <= K1_AMP_SKIP)
    jac = summary.get("frag_jaccard_best")
    frag_ok = None if jac is None else bool(jac >= K1_JAC)
    sp = (v2mini or {}).get("splits") or {}
    d_a = ((sp.get("V2-A") or {}).get("cmp") or {}).get("delta")
    d_b = ((sp.get("V2-B") or {}).get("cmp") or {}).get("delta")
    reasons = []
    if d_a is not None and d_a < K1_ISO_A:
        reasons.append(f"V2-A Δiso {d_a:+.4f} < +{K1_ISO_A}")
    if d_b is not None and d_b < K1_ISO_B:
        reasons.append(f"V2-B Δiso {d_b:+.4f} < {K1_ISO_B}")
    sig = False if reasons else (None if d_a is None or d_b is None else True)
    if frag_ok is False:
        reasons.append(f"Jaccard фрагментов {jac:.3f} < {K1_JAC}")
    if res_ok is False:
        reasons.append(f"ресурсы: {speed:.1f} эл/с (≥ {K1_SPEED}), OOM {oom:.3f} (≤ {K1_OOM_SHARE}), "
                       f"AMP-пропуски {amp:.3f} (≤ {K1_AMP_SKIP})")
    if sig is False:
        v = "KILL"
    elif frag_ok is False or res_ok is False:
        v = "ONLY_F1"
    elif sig is None or frag_ok is None or res_ok is None:
        v = "INCOMPLETE"
    else:
        v = "PASS"
    return {"verdict": v, "reasons": reasons, "signal_ok": sig, "frag_ok": frag_ok, "resources_ok": res_ok,
            "values": {"items_per_s_wall": speed, "loader_wait_share": summary.get("loader_wait_share"),
                       "oom_share": oom, "amp_skip_share": amp, "frag_jaccard_best": jac, "d_iso_V2A": d_a,
                       "d_iso_V2B": d_b, "d_cos_A": (summary.get("d_cos_best") or {}).get("A"),
                       "train_minutes": summary.get("train_minutes")},
            "thresholds": {"items_per_s_wall>=": K1_SPEED, "oom_share<=": K1_OOM_SHARE, "amp_skip_share<=": K1_AMP_SKIP,
                           "frag_jaccard>=": K1_JAC, "d_iso_V2A>=": K1_ISO_A, "d_iso_V2B>=": K1_ISO_B}}


def cmd_k1(a) -> dict:
    s = json.loads(Path(a.summary).read_text())
    v = json.loads(Path(a.v2mini).read_text()) if a.v2mini and Path(a.v2mini).exists() else None
    r = k1_verdict(s, v)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(f"K1: {r['verdict']} {r['reasons']} {r['values']}", flush=True)
    return r


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":
        from casmi.glft import train
        return train.main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="casmi.glft.train (аргументы — python -m casmi.glft.train --help)")
    v = sub.add_parser("v2mini")
    v.add_argument("--data", required=True)
    v.add_argument("--base", required=True)
    v.add_argument("--new", required=True)
    v.add_argument("--n", type=int, default=300)
    v.add_argument("--splits", nargs="+", default=["V2-A", "V2-B"])
    v.add_argument("--out", required=True)
    v.add_argument("--device", default="cuda")
    v.add_argument("--bs", type=int, default=32)
    v.add_argument("--budget-min", type=float, default=40.0)
    v.add_argument("--n-boot", type=int, default=1000)
    v.add_argument("--seed", type=int, default=0)
    k = sub.add_parser("k1")
    k.add_argument("--summary", required=True)
    k.add_argument("--v2mini", default=None)
    k.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "v2mini":
        return cmd_v2mini(a)
    if a.cmd == "k1":
        return cmd_k1(a)


if __name__ == "__main__":
    main()
