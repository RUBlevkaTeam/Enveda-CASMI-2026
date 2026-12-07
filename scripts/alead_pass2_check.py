"""Второй проход слоя атласа на полном хранилище (EXPERIMENTS §220) — проверка на псевдотестах той же логикой, что в кернеле.

  OMP_NUM_THREADS=8 .venv/bin/python scripts/alead_pass2_check.py [gap2 ...]

Проход 1: хранилище 33k, gap 0.75 (боевой слой). Проход 2: atlas_store_full.npz, gap2 (по умолчанию 2.0) на результате прохода 1;
у списков, где проход 1 сменил лидера, остаётся результат прохода 1. Печать: замены, найдено / потеряно по наборам h / t / k.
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
FULL = Path("/mnt/raid/ashot/gen/ext/atlas_store_full/atlas_store_full.npz")


def main():
    gaps = [float(x) for x in sys.argv[1:]] or [2.0]
    st0 = isdb.Store(str(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz"))))
    st1 = isdb.Store(str(FULL))
    print("full store keys", {m: len(v[0]) for m, v in st1.d.items()}, flush=True)
    tot = {}
    for which in "htk":
        sub = pd.read_csv(SRC / f"{which}_lists.csv", dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
        ans = P.answers(P.SETS[which][1])
        test = pd.read_parquet(SRC / f"{which}_test.parquet")
        lm = pd.read_csv(SRC / f"{which}_libmax.csv", dtype={"molecule_id": str})
        lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        lead = lambda s: kc.get(s.split(";")[0])  # noqa: E731
        s1, _ = alead.apply_layer(sub, test, st0, lib, [], gap2=0.75, log=lambda *a: None)
        sw1 = {m for m, a, b in zip(sub.molecule_id, sub.smiles, s1.smiles) if a.split(";")[0] != b.split(";")[0]}
        for g in [None] + gaps:
            if g is None:
                fin = s1
            else:
                s2, _ = alead.apply_layer(s1, test, st1, lib, [], gap2=g, log=lambda *a: None)
                fin = s1.copy()
                fin["smiles"] = [a if m in sw1 else b for m, a, b in zip(s1.molecule_id, s1.smiles, s2.smiles)]
            sw = [m for m, a, b in zip(sub.molecule_id, sub.smiles, fin.smiles) if a.split(";")[0] != b.split(";")[0]]
            found = [m for m in sw if lead(fin.set_index("molecule_id").smiles[m]) == ans.get(m)]
            lost = [m for m in sw if lead(sub.set_index("molecule_id").smiles[m]) == ans.get(m)]
            tag = "pass1 33k" if g is None else f"pass1 + pass2 full gap {g}"
            print(f"[{which}] {tag}: замен {len(sw)}, найдено {len(found)} {found}, потеряно {len(lost)} {lost}", flush=True)
            t = tot.setdefault(tag, [0, 0])
            t[0] += len(found); t[1] += len(lost)
    for k, (f, l_) in tot.items():
        print(f"ИТОГО {k}: найдено {f}, потеряно {l_}")


if __name__ == "__main__":
    main()
