"""Какую долю молекул псевдотестов накрыла бы загрузка формул атласа при бюджете N ГБ (EXPERIMENTS §192).

  .venv/bin/python scripts/atlas_budget.py

Формулы — из описи dav_index_top.parquet (6 000 самых весомых папок). Порядок загрузки выбирается только по нашим базам природных соединений, без псевдотестов: по числу
структур; по числу структур на МБ; то же с потолком на файл. Доля молекул — формула лидера списка базы есть среди взятых (R1h, R1n, R1k вне MULTIPLEX).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from layer_pseudo_eval import name_of  # noqa: E402


def main():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    d = pd.read_parquet("/mnt/raid/ashot/gen/ext/iceberg_atlas/dav_index_top.parquet")
    d = d[d.want].copy()
    print("нужных формул в описи", len(d), f"объём {d.bytes.sum() / 1e9:.0f} ГБ")
    form = {}
    for which in ("h", "t", "k"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        g = ROOT / f"artifacts/pseudo_{which}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if g.exists() else {}
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m in ans and v:
                s = name_of(which, m, grp)
                if s in ("R1t", "R1k MULTIPLEX"):
                    continue
                mol = Chem.MolFromSmiles(v.split(";")[0])
                form.setdefault(s, []).append(CalcMolFormula(mol))
    top = {f for x in form.values() for f in x}
    print("молекул в наборах", {s: len(x) for s, x in form.items()}, "| из них формула есть в описи", {s: f"{100 * sum(f in set(d.formula) for f in x) / len(x):.0f}%" for s, x in form.items()})
    orders = {"по числу структур": d.sort_values("np_structures", ascending=False),
              "по структурам на МБ": d.assign(r=d.np_structures / (d.bytes / 1e6 + 1)).sort_values("r", ascending=False),
              "без файлов > 300 МБ, по структурам": d[d.bytes < 3e8].sort_values("np_structures", ascending=False),
              "масса < 700, по структурам на МБ": d[d.mass < 700].assign(r=d.np_structures / (d.bytes / 1e6 + 1)).sort_values("r", ascending=False)}
    for nm, o in orders.items():
        cum = o.bytes.cumsum() / 1e9
        line = []
        for gb in (20, 50, 100, 200, 400):
            got = set(o.formula[cum <= gb])
            line.append(f"{gb} ГБ ({len(got)} ф.): " + " ".join(f"{s.split(',')[0][:12]} {100 * sum(f in got for f in x) / len(x):.0f}%" for s, x in form.items()))
        print(nm, "\n   " + "\n   ".join(line))


if __name__ == "__main__":
    main()
