"""Идея B (EXPERIMENTS §184): что даёт правка лидера «родственника» — новые ответы и правило подъёма кандидата списка.

  .venv/bin/python scripts/family_gen_rule.py [--jobs 10]

Пары и продукты — как в scripts/family_gen_check.py (правила R1, до двух шагов, ≤ 120 продуктов), но продукты считаются пулом
процессов и сохраняются (/mnt/raid/ashot/gen/family/products_<набор>.json). Для молекулы u с соседями v:
  P(u) — ключи продуктов правки ЛИДЕРОВ соседей на Δ = M(u) − M(v) (как было бы в бою);
  новые ответы: ответ u ∈ P(u), а в списке его нет;
  правило подъёма: первый кандидат списка на местах 2–5, чей ключ ∈ P(u), становится лидером (библиотечные лидеры ≥ 0.9 не
  трогаются; если лидер сам ∈ P(u), ничего не меняется) — найдено / потеряно.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from family_gen_check import TEST, pairs_of  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/family")


def _products(job):
    from casmi.gen3 import edits
    s, d = job
    try:
        return [p["smiles"] for p in edits.derive_r(s, d, tol=0.004, max_steps=2, max_products=120)]
    except Exception:  # noqa: BLE001
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        run = ROOT / run
        ans = P.answers(af)
        sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        lists = {str(m): [x for x in v.split(";") if x] for m, v in zip(sub.molecule_id, sub.smiles)}
        ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        test = pd.read_parquet(ROOT / TEST[which], columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        prs = pairs_of(test)
        directed = [(u, v, d) for x, y, d, c in prs for u, v, d in ((y, x, d), (x, y, -d)) if u in ans and u in lists and v in lists and lists[v]]
        cf = OUT / f"products_{which}.json"
        cache = json.loads(cf.read_text()) if cf.exists() else {}
        jobs = sorted({(lists[v][0], round(d, 3)) for u, v, d in directed} - {tuple(json.loads(k)) for k in cache})
        print(f"{which}: пар {len(prs)}, направленных {len(directed)}, расчётов правок {len(jobs)}", flush=True)
        with Pool(a.jobs) as pool:
            for i, (job, res) in enumerate(zip(jobs, pool.imap(_products, jobs, chunksize=1))):
                cache[json.dumps(list(job))] = res
                if (i + 1) % 50 == 0:
                    print(f"   {i + 1}/{len(jobs)}", flush=True)
                    cf.write_text(json.dumps(cache))
        cf.write_text(json.dumps(cache))
        allp = [s for v in cache.values() for s in v]
        kc = P.keys_for([x for v in lists.values() for x in v] + allp)
        rows = {}
        for u, v, d in directed:
            r = rows.setdefault(u, dict(u=u, set=name_of(which, u, grp), keys=set(), n=0))
            pr = cache.get(json.dumps([lists[v][0], round(d, 3)]), [])
            r["keys"] |= {kc.get(s) for s in pr} - {None}
            r["n"] += len(pr)
        out = []
        for u, r in rows.items():
            ks = [kc.get(x) for x in lists[u]]
            rank = ks.index(ans[u]) + 1 if ans[u] in ks else 0
            hit = [i for i, k in enumerate(ks[:5]) if k in r["keys"]]
            sw = bool(hit) and hit[0] > 0 and lib.get(u, 0.0) < 0.9
            out.append(dict(set=r["set"], rank=rank, new=ans[u] in r["keys"] and rank == 0, inlist=sum(k in r["keys"] for k in ks), n=r["n"], sw=sw,
                            found=sw and rank == hit[0] + 1, lost=sw and rank == 1, lead_in=bool(hit) and hit[0] == 0))
        d = pd.DataFrame(out)
        for s, x in d.groupby("set"):
            n_all = sum(1 for m in ans if name_of(which, m, grp) == s)
            print(f"{s:28s} молекул {n_all:3d} | с соседом {len(x):3d}: ответа нет в списке у {int((x['rank'] == 0).sum())}, из них правка лидера соседа даёт ответ: {int(x.new.sum())} | "
                  f"продуктов на молекулу (медиана) {int(x.n.median())}, из них уже в списке (медиана) {int(x.inlist.median())} | лидер сам — продукт правки у {int(x.lead_in.sum())} | "
                  f"правило подъёма: замен {int(x.sw.sum())}, найдено {int(x.found.sum())}, потеряно {int(x.lost.sum())}", flush=True)


if __name__ == "__main__":
    main()
