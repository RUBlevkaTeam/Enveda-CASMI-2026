"""Слой атласа в два прохода (EXPERIMENTS §187, поправка): сначала боевое хранилище 33 тыс. (v2); большое природное хранилище решает
только те списки, по которым первое замены не сделало. Боевой код, порог 0.75, настоящие хранилища.

  .venv/bin/python scripts/alead_two_pass.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from alead_store_check import TEST  # noqa: E402
from casmi import alead, isdb  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")


def main():
    s1, s2 = isdb.Store(str(AT / "store_versions/v2/atlas_store.npz")), isdb.Store(str(AT / "atlas_store_np.npz"))
    quiet = lambda *a: None  # noqa: E731
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        test = pd.read_parquet(ROOT / TEST[which])
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        a, ra = alead.apply_layer(sub, test, s1, lib, [], gap2=0.75, log=quiet)
        done = [r["molecule_id"] for r in ra["rows"] if r["swapped"]]
        b, rb = alead.apply_layer(a, test, s2, lib, done, gap2=0.75, log=quiet)
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        kc = P.keys_for([x for t in (sub, a, b) for v in t.smiles for x in v.split(";") if x])
        r0, r1, r2 = (P.ranks(t, ans, kc) for t in (sub, a, b))
        d = pd.DataFrame([dict(set=name_of(which, m, grp), r0=r0[m], r1=r1[m], r2=r2[m]) for m in r0])
        for s, x in d.groupby("set"):
            rr = lambda c: (1 / x[c].where(x[c] > 0)).fillna(0).sum()  # noqa: E731
            f = lambda c: f"найдено {int(((x.r0 != 1) & (x[c] == 1)).sum())}, потеряно {int(((x.r0 == 1) & (x[c] != 1)).sum())}, ΔRR {rr(c) - rr('r0'):+.2f}"  # noqa: E731
            print(f"{s:28s} {len(x):4d} | v2: {f('r1')} | v2 + большое: {f('r2')}")


if __name__ == "__main__":
    main()
