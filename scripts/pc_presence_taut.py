"""12 молекул R1h без ответа в списке, чей ответ не найден в локальном PubChem по обычному ключу: поиск по ключу метрики (EXPERIMENTS §190).

  .venv/bin/python scripts/pc_presence_taut.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402

S = Path("/mnt/raid/ashot/gen/pubchem_store")


def main():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    run, af = P.SETS["h"]
    ans = P.answers(af)
    a = pd.read_csv(ROOT / af[""]).set_index("molecule_id")
    sub = pd.read_csv(P.ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
    ra = P.ranks(sub, ans, kc)
    miss = [m for m, r in ra.items() if r == 0]
    r = pd.read_csv("/mnt/raid/ashot/gen/pcrank_check/isomer_rank_r1h_true.csv")
    r["m"] = r.name.str.split(":").str[1]
    have = set(r[r["rank"].notna()].m)
    todo = [m for m in miss if m not in have]
    mass, off, txt = np.load(S / "pc_mass.npy", mmap_mode="r"), np.load(S / "pc_off.npy", mmap_mode="r"), np.load(S / "pc_smiles.npy", mmap_mode="r")
    print("без ответа", len(miss), "не найдены по обычному ключу", len(todo))
    with Pool(14) as pool:
        for m in todo:
            mol = Chem.MolFromSmiles(a.smiles[m])
            w, f = ExactMolWt(mol), CalcMolFormula(mol)
            lo, hi = np.searchsorted(mass, w - 0.0005), np.searchsorted(mass, w + 0.0005)
            c = [bytes(txt[off[i]:off[i + 1]]).decode().strip() for i in range(lo, hi)]
            c = [s for s in c if s]
            k14 = ans[m]
            n, hit = 0, False
            for k in pool.imap_unordered(P._key, c, chunksize=32):
                n += 1
                if k == k14:
                    hit = True
                    break
            print(f"{m}: масса {w:.3f} {f}, кандидатов {len(c)}, просмотрено {n}, ответ есть: {hit}", flush=True)


if __name__ == "__main__":
    main()
