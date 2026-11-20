"""Локализация правки на рёбрах сети внутри псевдотеста (EXPERIMENTS §153; два случая §108, где слой отказался от вставки из-за 29 и 34 вариантов).

  .venv/bin/python scripts/modloc_cases.py [tln|h] [--tau 0.7]

Ребро — пара молекул набора: разность масс = сдвиг одного правила, модифицированный косинус ≥ tau. Родитель — сосед: (а) его истинная
структура, (б) лидер его списка в прогоне форка (слепой вариант). Если ответ цели есть среди вариантов правки родителя — его место по
локализации (спектр соседа против спектра цели), по объяснению пиков фрагментами кандидата и по их сумме.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import modloc_pseudo as MP  # noqa: E402
from casmi import fragments as FR  # noqa: E402
from casmi import modloc as ML  # noqa: E402
from casmi import tnet  # noqa: E402
from casmi.e1 import chem  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def rkey(s):
    m = Chem.MolFromSmiles(s)
    std = chem.standardize_smiles(Chem.MolToSmiles(m)) if m is not None else None
    return chem.raw_key(std) if std else None


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else np.zeros(len(v))


def main(which="tln", tau=0.7):
    test, ans, mols, run = MP.load_set(which)
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    lead = {m: v.split(";")[0] for m, v in zip(sub.molecule_id.astype(str), sub.smiles)}
    lists = {m: v.split(";") for m, v in zip(sub.molecule_id.astype(str), sub.smiles)}
    edges = tnet.find_edges({m: x for m, x in mols.items() if m in ans}, tau=tau, max_steps=1)
    print(f"набор {which}: молекул {len(ans)}, рёбер {len(edges)} (изомерных {sum(e['iso'] for e in edges)})")
    rows = []
    for e in edges:
        if e["iso"]:
            continue
        for src, dst, d in ((e["a"], e["b"], e["delta"]), (e["b"], e["a"], -e["delta"])):
            ak = rkey(ans[dst])
            for kind, psmi in (("истинный", ans[src]), ("лидер", lead.get(src))):
                if not psmi:
                    continue
                mol, vs = ML.variants(psmi, d)
                keys = [v["key"] for v in vs]
                if mol is None or ak not in keys:
                    continue
                i = keys.index(ak)
                best = None
                for g in set(mols[src].spec) & set(mols[dst].spec):
                    pol = 1 if g.startswith("p") else -1
                    qs = mols[dst].spec[g][:4]
                    prs = [(x, y) for x in mols[src].spec[g][:4] for y in qs]
                    r = ML.atom_scores(mol, prs, d, pol) if g in ("pH", "nH") else None
                    sc = np.asarray(ML.rank_variants(vs, r[0]), float) if r is not None else np.zeros(len(vs))
                    ex = np.nan_to_num(np.array([np.nanmean([FR.explain(v["smiles"], y[0], y[1] ** 2, pol)[2] for y in qs]) for v in vs]))
                    cb = z(sc) + 0.5 * z(ex)
                    pl = lambda s: float(1 + (s > s[i]).sum() + 0.5 * ((s == s[i]).sum() - 1))  # noqa: E731
                    cand = dict(g=g, loc=pl(sc), ex=pl(ex), comb=pl(cb), n_shift=int(r[1]["shifted"]) if r is not None else 0)
                    if best is None or cand["n_shift"] > best["n_shift"]:
                        best = cand
                if best is None:
                    continue
                bk = [rkey(s) for s in lists.get(dst, [])]
                rows.append(dict(dst=dst, src=src, parent=kind, sim=round(e["sim"], 2), delta=round(d, 3), n_var=len(vs), rule="+".join(sorted(vs[i]["rules"])),
                                 base_rank=bk.index(ak) + 1 if ak in bk else 0, **best))
    r = pd.DataFrame(rows)
    if not len(r):
        print("случаев нет")
        return
    pd.set_option("display.width", 250)
    print(r.sort_values(["dst", "parent"]).to_string(index=False))
    for kind, q in r.groupby("parent"):
        rnd = np.mean([np.mean(1 / np.arange(1, n + 1)) for n in q.n_var])
        print(f"родитель {kind}: случаев {len(q)}, вариантов (медиана) {q.n_var.median():.0f}; MRR случайно {rnd:.3f}, локализация {np.mean(1 / q['loc']):.3f}, "
              f"объяснение {np.mean(1 / q.ex):.3f}, сумма {np.mean(1 / q.comb):.3f}; первым по сумме {int((q.comb <= 1).sum())}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0] if a else "tln", float(sys.argv[sys.argv.index("--tau") + 1]) if "--tau" in sys.argv else 0.7)
