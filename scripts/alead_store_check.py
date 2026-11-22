"""Слой атласа боевым кодом (casmi.alead.apply_layer) на списках псевдотестов с заданным хранилищем (EXPERIMENTS §174).

  .venv/bin/python scripts/alead_store_check.py <хранилище.npz> [ещё хранилища…]

В отличие от `atlas_r1h.py swap` (косинус по всем скачанным кандидатам), здесь слой видит только то, что лежит в хранилище, —
как в кернеле отправки: порог 0.75, у прежнего лидера должна быть оценка, библиотечные лидеры (совпадение ≥ 0.9) не трогаются.
Списки — стадия `pre_apex_extlib` (в кернеле слой стоит сразу после ExtLib; на псевдотестах ExtLib — утечка, поэтому до него).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

TEST = {"h": "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "t": "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet",
        "k": "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet"}


def main(stores):
    for sp in stores:
        store = isdb.Store(sp)
        print(f"\n== хранилище {sp}: ключей", {m: len(v[0]) for m, v in store.d.items()})
        for which in ("h", "t", "k"):
            run, af = P.SETS[which]
            run = ROOT / run
            ans = P.answers(af)
            sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
            test = pd.read_parquet(ROOT / TEST[which])
            ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
            lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
            new, rep = alead.apply_layer(sub, test, store, lib, [], gap2=0.75, log=lambda *a: None)
            kc = P.keys_for([x for t in (sub, new) for v in t.smiles for x in v.split(";") if x])
            ra, rb = P.ranks(sub, ans, kc), P.ranks(new, ans, kc)
            g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
            grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
            name = lambda m: {"h": "R1h " + ("NP" if grp.get(m) == "да" else "вне NP"), "k": "R1k " + ("MULTIPLEX" if grp.get(m) == "MULTIPLEX" else "вне MULTIPLEX"),  # noqa: E731
                              "t": {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}.get(m[:3], "t")}[which]
            sw = set(r["molecule_id"] for r in rep["rows"] if r.get("swapped"))
            d = pd.DataFrame([dict(m=m, set=name(m), a=ra[m], b=rb[m], sw=m in sw) for m in ra if m in rb])
            for s, x in d.groupby("set"):
                rr = lambda c: (1 / x[c].where(x[c] > 0)).fillna(0)  # noqa: E731
                print(f"  {s:18s} молекул {len(x):4d} | замен {int(x.sw.sum()):3d}: лидеров найдено {int(((x.a != 1) & (x.b == 1)).sum())}, потеряно {int(((x.a == 1) & (x.b != 1)).sum())}, "
                      f"замен без ответа в списке {int((x.sw & (x.a == 0)).sum())} | ΔRR {rr('b').sum() - rr('a').sum():+.2f}")
            print(f"  [{which}] списков с ≥ 3 оценёнными кандидатами: {rep['scored_lists']}, молекул со спектром нужного аддукта: {rep['with_spectra']}")


if __name__ == "__main__":
    main(sys.argv[1:])
