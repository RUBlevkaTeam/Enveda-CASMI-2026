"""Второй проход атласа: большое хранилище отдельно (как собрано в k505a2) против объединения с 33 тыс. (EXPERIMENTS §189, внешний разбор).

  .venv/bin/python scripts/alead_two_pass_union.py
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


class Union:
    def __init__(self, *s):
        self.s = s

    def get(self, mode, key):
        for x in self.s:
            p = x.get(mode, key)
            if p is not None:
                return p
        return None


def main():
    s1, s2 = isdb.Store(str(AT / "store_versions/v2/atlas_store.npz")), isdb.Store(str(AT / "atlas_store_np.npz"))
    quiet = lambda *a: None  # noqa: E731
    tot = {k: 0.0 for k in ("v2", "v2→np", "v2→объединение", "только объединение")}
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        test = pd.read_parquet(ROOT / TEST[which])
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
        lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        ap = lambda x, st, strong: alead.apply_layer(x, test, st, lib, strong, gap2=0.75, log=quiet)  # noqa: E731
        a, ra = ap(sub, s1, [])
        done = [r["molecule_id"] for r in ra["rows"] if r["swapped"]]
        res = {"v2": (a, ra), "v2→np": ap(a, s2, done), "v2→объединение": ap(a, Union(s1, s2), done), "только объединение": ap(sub, Union(s1, s2), [])}
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        kc = P.keys_for([x for t in [sub] + [v[0] for v in res.values()] for y in t.smiles for x in y.split(";") if x])
        r0 = P.ranks(sub, ans, kc)
        rk = {k: P.ranks(v[0], ans, kc) for k, v in res.items()}
        inv = lambda x: 1 / x if x else 0.0  # noqa: E731
        sets = sorted({name_of(which, m, grp) for m in r0})
        for s in sets:
            ms = [m for m in r0 if name_of(which, m, grp) == s]
            print(f"{s:28s} {len(ms):4d} | " + " | ".join(
                f"{k}: +{sum(r0[m] != 1 and rk[k][m] == 1 for m in ms)}/−{sum(r0[m] == 1 and rk[k][m] != 1 for m in ms)} ΔRR {sum(inv(rk[k][m]) - inv(r0[m]) for m in ms):+.2f}" for k in res))
        for k in res:
            tot[k] += sum(inv(rk[k][m]) - inv(r0[m]) for m in r0)
        for k in ("v2→np", "v2→объединение"):
            for m in r0:
                if rk[k][m] != rk["v2"][m] and (rk[k][m] == 1 or rk["v2"][m] == 1):
                    q = {n: next((x for x in res[n][1]["rows"] if x["molecule_id"] == m), {}) for n in ("v2", "v2→np", "v2→объединение")}
                    print(f"   {k}: {m} место ответа {rk['v2'][m]} → {rk[k][m]} | " + "; ".join(f"{n}: оценено {x.get('scored')}, вершина {x.get('top')}, отрыв {x.get('gap2')}, кос {x.get('cos_top')}" for n, x in q.items()))
    print("ИТОГО ΔRR:", {k: round(v, 2) for k, v in tot.items()})


if __name__ == "__main__":
    main()
