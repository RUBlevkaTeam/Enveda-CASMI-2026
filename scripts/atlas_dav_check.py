"""Польза скачанной части атласа (fz_dav) на сохранённых списках псевдотестов при боевом правиле (EXPERIMENTS §202; повторять по мере загрузки).

  .venv/bin/python scripts/atlas_dav_check.py

Хранилище 33 тыс. (как в k505a) против него же + fz_dav (ключи 33 тыс. имеют приоритет; в память берутся только ключи кандидатов списков).
Печать: новых ключей, у скольких молекул выросло число оценённых кандидатов, замены, найдено / потеряно.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import alead, isdb  # noqa: E402

import os
GAPS = [float(x) for x in os.environ.get("GAPS", "0.75").split(",")]
FZS = [Path(x) for x in os.environ.get("FZ_DIRS", "/mnt/raid/ashot/gen/ext/iceberg_atlas/fz_dav").split(":")]   # FZ_DIRS=a:b — несколько папок
SRC = ROOT / "artifacts/kaggle/casmi_c3ins_pseudo"


def main():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    st0 = isdb.Store(str(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz"))))
    st1 = isdb.Store(str(next((ROOT / "artifacts/kaggle/casmi_atlas_store_33k").glob("*.npz"))))
    data, need = {}, set()
    for which in "htk":
        sub = pd.read_csv(SRC / f"{which}_lists.csv", dtype=str, keep_default_na=False)[["molecule_id", "smiles"]]
        data[which] = sub
        for s in {x for v in sub.smiles for x in v.split(";") if x}:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                need.add(Chem.MolToInchiKey(m)[:14])
    ix, off, mz, w = st1.d["pos"]
    ix = dict(ix)
    files = [p for FZ in FZS for p in sorted(FZ.glob("*.npz")) if not p.name.endswith(".part.npz")]
    nk, add_mz, add_w, add_l, seen = 0, [], [], [], set(ix)
    for p in files:
        z = np.load(p, allow_pickle=False)
        ks, o = z["keys"].tolist(), z["off"]
        a, b = z["mz"], z["w"]
        for i, k in enumerate(ks):
            if k in seen:
                continue
            seen.add(k)
            nk += 1
            if k in need:
                ix[k] = len(off) - 1 + len(add_l)
                add_l.append(int(o[i + 1] - o[i]))
                add_mz.append(a[o[i]:o[i + 1]].astype(np.float32))
                add_w.append(b[o[i]:o[i + 1]].astype(np.float32))
    if add_l:
        st1.d["pos"] = (ix, np.concatenate([off, off[-1] + np.cumsum(add_l)]), np.concatenate([mz] + add_mz), np.concatenate([w] + add_w))
    print(f"файлов {len(files)} ({[str(x.name) for x in FZS]}), новых ключей {nk}, из них кандидаты списков {len(add_l)}", flush=True)
    for which, sub in data.items():
        ans = P.answers(P.SETS[which][1])
        test = pd.read_parquet(SRC / f"{which}_test.parquet")
        lm = pd.read_csv(SRC / f"{which}_libmax.csv", dtype={"molecule_id": str})
        lib = {m: float(v) for m, v in zip(lm.molecule_id, lm.library_max)}
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ra = P.ranks(sub, ans, kc)
        lists = {str(m): v.split(";") for m, v in zip(sub.molecule_id, sub.smiles)}
        R = {}
        for n, st, g in [("33k", st0, 0.75)] + [(f"33k+dav gap {g}", st1, g) for g in GAPS]:
            _, rep = alead.apply_layer(sub, test, st, lib, [], gap2=g, log=lambda *a: None)
            R[n] = {r["molecule_id"]: r for r in rep["rows"]}
            sw = [r for r in rep["rows"] if r.get("swapped")]
            good = [r["molecule_id"] for r in sw if kc.get(lists[r["molecule_id"]][r["top"]]) == ans.get(r["molecule_id"])]
            lost = [r["molecule_id"] for r in sw if ra.get(r["molecule_id"]) == 1]
            print(f"[{which}] {n}: списков с ≥ 3 оценёнными {rep['scored_lists']}, замен {len(sw)} {sorted(r['molecule_id'] for r in sw)}, найдено {len(good)} {good}, потеряно {len(lost)} {lost}", flush=True)
        up = [m for m, r in R[f"33k+dav gap {GAPS[0]}"].items() if (r.get("scored") or 0) > (R["33k"].get(m, {}).get("scored") or 0)]
        print(f"[{which}] молекул {len(sub)}, число оценённых выросло у {len(up)}")


if __name__ == "__main__":
    main()
