"""Оценка абляции яруса (EXPERIMENTS §202): база / атлас / ярус / оба на одних списках.

  .venv/bin/python scripts/vt_ablation_eval.py

Вход — выход кернела casmi-vt-ablation-run (artifacts/kaggle/vt_ablation_out). Стратум автора (`strat`) применяется здесь: вне него — исходный список.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402

OUT = P.ROOT / "artifacts/kaggle/vt_ablation_out"
RULES = ["author", "c1_125", "fill12", "nofill", "rank2only"]
rr = lambda r: np.array([1 / x if x else 0.0 for x in r])  # noqa: E731


def load():
    rows = []
    for w in "htk":
        d = pd.read_parquet(OUT / f"{w}_merged.parquet")
        ans = P.answers(P.SETS[w][1])
        kc = P.keys_for([x for c in ("plain", *RULES) for v in d[c] for x in v.split(";") if x])
        g = P.ROOT / f"artifacts/pseudo_{w}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        for n, x in d.groupby("lists"):
            t = {}
            for c in ("plain", *RULES):
                t[c] = P.ranks(x[["molecule_id", c]].rename(columns={c: "smiles"}), ans, kc)
                if c != "plain":
                    y = x.assign(smiles=np.where(x.strat, x[c], x.plain))
                    t[c + "|s"] = P.ranks(y[["molecule_id", "smiles"]], ans, kc)
            st = dict(zip(x.molecule_id, x.strat))
            rows += [dict(m=m, w=w, set=name_of(w, m, grp), lists=n, strat=st[m], **{c: v[m] for c, v in t.items()}) for m in t["plain"]]
    return pd.DataFrame(rows)


def line(name, a, b, rng):
    dl = rr(b) - rr(a)
    a, b = np.asarray(a), np.asarray(b)
    lo, hi = np.percentile(dl[rng.integers(0, len(dl), size=(5000, len(dl)))].sum(1), [2.5, 97.5])
    print(f"   {name:34s} MRR {rr(b).mean():.4f} ΔRR {dl.sum():+6.2f} [{lo:+.2f}; {hi:+.2f}] | 1-е найдено / потеряно {int(((a != 1) & (b == 1)).sum())} / {int(((a == 1) & (b != 1)).sum())}"
          f" | возвращено / вытеснено {int(((a == 0) & (b > 0)).sum())} / {int(((a > 0) & (b == 0)).sum())}")


def main():
    D = load()
    D.to_parquet(OUT / "eval.parquet")
    rng = np.random.default_rng(0)
    D["grp"] = np.where(D.w == "h", "R1h", np.where(D.w == "t", D.set, D.set))
    sets = [("R1h", D.grp == "R1h"), *[(s, D.grp == s) for s in sorted(D.grp.unique()) if s != "R1h"],
            ("ВСЕ без MULTIPLEX", ~D.grp.str.endswith(" MULTIPLEX") | D.grp.str.contains("вне"))]
    for s, q in sets:
        b = D[q & (D.lists == "base")].set_index("m")
        a = D[q & (D.lists == "atlas")].set_index("m").loc[b.index]
        print(f"\n== {s}: молекул {len(b)}, в стратуме автора {int(b.strat.sum())}, база MRR {rr(b.plain).mean():.4f}")
        line("атлас", b.plain, a.plain, rng)
        for r in RULES:
            line(f"ярус {r}, стратум автора", b.plain, b[r + "|s"], rng)
        line("ярус author, все молекулы", b.plain, b["author"], rng)
        line("ярус nofill, все молекулы", b.plain, b["nofill"], rng)
        line("ярус + атлас, стратум автора", b.plain, a["author|s"], rng)
        line("  ярус + атлас против атласа", a.plain, a["author|s"], rng)
        line("  ярус + атлас против яруса", b["author|s"], a["author|s"], rng)
    print("\n== молекулы, где атлас поменял место ответа: база / атлас / ярус / оба; стратум")
    b = D[D.lists == "base"].set_index("m")
    a = D[D.lists == "atlas"].set_index("m")
    for m in b.index[b.plain != a.plain.loc[b.index]]:
        print("  ", m, b.set[m], b.plain[m], a.plain[m], b["author|s"][m], a["author|s"][m], bool(b.strat[m]))


if __name__ == "__main__":
    main()
