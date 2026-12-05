"""Слой атласа по группам молекул на псевдотестах (EXPERIMENTS §214): где замена лидера верна, где вредна, при разных порогах отрыва.

  OMP_NUM_THREADS=8 .venv/bin/python scripts/atlas_group_check.py

Группа «слабые» — как STRAT базы 0.524 (и страта яруса restpos): library_max < 0.825 и все спектры положительного режима
(условие «ExtLib не менял лидера» на списках c3ins не проверяется). Хранилище — 33k (как в o524a). Решение слоя считается один раз
с gap2 = 0 (отчёт содержит отрыв и кандидата), дальше — пороги 0.3…1.0. Печать по набору, группе и порогу: замен, найдено, потеряно.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

SRC = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo"
GAPS = (0.3, 0.4, 0.5, 0.6, 0.75, 1.0)


def main():
    st = isdb.Store(str(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz"))))
    tot = {}
    for which in "htk":
        sub = pd.read_csv(SRC / f"{which}_lists.csv", dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
        ans = P.answers(P.SETS[which][1])
        test = pd.read_parquet(SRC / f"{which}_test.parquet")
        lm = pd.read_csv(SRC / f"{which}_libmax.csv", dtype={"molecule_id": str})
        lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
        pos = test.assign(p=test.ionization_mode.astype(str).str.lower().str.startswith("pos")).groupby("molecule_id").p.all().to_dict()
        weak = {str(m) for m in sub.molecule_id if lib.get(str(m), 0.0) < 0.825 and pos.get(m, pos.get(str(m), False))}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ra = P.ranks(sub, ans, kc)
        lists = {str(m): v.split(";") for m, v in zip(sub.molecule_id, sub.smiles)}
        _, rep = alead.apply_layer(sub, test, st, lib, [], gap2=0.0, log=lambda *a: None)
        rows = [r for r in rep["rows"] if r.get("top") not in (None, 0) and r.get("gap2") is not None]
        print(f"== {which}: молекул {len(sub)}, слабых {len(weak)}, списков-кандидатов на замену (gap ≥ 0) {len(rows)}")
        for g in GAPS:
            line = []
            for grp in ("weak", "rest"):
                sel = [r for r in rows if r["gap2"] >= g and ((r["molecule_id"] in weak) == (grp == "weak"))]
                found = sum(kc.get(lists[r["molecule_id"]][r["top"]]) == ans.get(r["molecule_id"]) for r in sel)
                lost = sum(ra.get(r["molecule_id"]) == 1 for r in sel)
                line.append(f"{grp}: замен {len(sel):3d} найдено {found:2d} потеряно {lost:2d}")
                t = tot.setdefault((g, grp), [0, 0, 0]); t[0] += len(sel); t[1] += found; t[2] += lost
            print(f"   gap ≥ {g:4.2f} | " + " | ".join(line))
    print("== всего (h + t + k)")
    for g in GAPS:
        print(f"   gap ≥ {g:4.2f} | " + " | ".join(f"{grp}: замен {tot[(g, grp)][0]:3d} найдено {tot[(g, grp)][1]:2d} потеряно {tot[(g, grp)][2]:2d}"
                                          for grp in ("weak", "rest")))


if __name__ == "__main__":
    main()
