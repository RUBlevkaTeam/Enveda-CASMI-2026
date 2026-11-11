"""Where does the answer stand among all PubChem isomers of its formula by FPNet f·z? (EXPERIMENTS §84; labelled pseudotests only.)

  .venv/bin/python scripts/pubchem_isomer_rank.py          # 61 molecules of the FRIGID set (FPNet H logits known)

Isomers: PubChem fastformula (no other elements) -> connectivity SMILES via PUG REST, cached on the RAID. Score: raw fingerprint of
Engine 1 (casmi.e1.chem.raw_fingerprint) at the FPNet bits (fp_bits of the v2 pool) times the logits z, as the PubChem channel
ranks (f·z). Rank of the answer by InChIKey14 among unique isomers. Only public structures of the pseudotest go to PubChem.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CACHE = Path("/mnt/raid/ashot/gen/pcrank_check")
UA = {"User-Agent": "casmi-isomer-rank/1.0"}
FPB = None
TOPK = 100


def get(url, data=None):
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def isomers(formula: str) -> list:
    f = CACHE / f"{formula}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastformula/{formula}/cids/JSON?AllowOtherElements=false")
    cids = (r or {}).get("IdentifierList", {}).get("CID", [])
    smis = []
    for i in range(0, len(cids), 500):
        time.sleep(0.25)
        rr = get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/ConnectivitySMILES/JSON",
                 urllib.parse.urlencode({"cid": ",".join(map(str, cids[i:i + 500]))}).encode())
        smis += [p.get("ConnectivitySMILES") for p in (rr or {}).get("PropertyTable", {}).get("Properties", []) if p.get("ConnectivitySMILES")]
    f.write_text(json.dumps(smis))
    return smis


def _init(fpb):
    global FPB
    FPB = fpb


def featurize(s):
    from rdkit import Chem, RDLogger
    from casmi.e1.chem import raw_fingerprint
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    fp = raw_fingerprint(s)
    return (Chem.MolToInchiKey(m)[:14], None if fp is None else np.packbits(fp[FPB]))


def main() -> None:
    q = pd.read_parquet(ROOT / "artifacts/x1/frigid_x/c3_queries_x.parquet")
    zf = np.load(ROOT / "artifacts/x1/frigid_x_z/c3_z_x.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    rows, tops = [], {}
    with Pool(8, initializer=_init, initargs=(fpb,)) as pool:
        for r in q.itertuples():
            smis = isomers(r.formula)
            feats = pool.map(featurize, smis, chunksize=200)
            best, smi_of = {}, {}
            z = zmap[int(r.gid)].astype(np.float32)
            for s, f in zip(smis, feats):
                if f is None or f[1] is None:
                    continue
                k, bits = f
                sc = float(np.unpackbits(bits)[: len(fpb)].astype(np.float32) @ z)
                if sc > best.get(k, -1e9):
                    best[k], smi_of[k] = sc, s
            order = sorted(best, key=lambda k: -best[k])
            rank = order.index(r.key) + 1 if r.key in best else None
            rows.append(dict(name=r.name, formula=r.formula, isomers=len(best), rank=rank))
            tops[r.name] = [[smi_of[k], round(best[k], 4)] for k in order[:TOPK]]
            print(r.name, r.formula, len(best), rank, flush=True)
    df = pd.DataFrame(rows)
    rk = df["rank"]
    print("found in PubChem isomers:", rk.notna().sum(), "of", len(df))
    for lo, hi in ((1, 1), (2, 5), (6, 25), (26, 100), (101, 500), (501, 2000), (2001, 10**9)):
        print(f"rank {lo}-{hi}: {int(rk.between(lo, hi).sum())}")
    df.to_csv(CACHE / "isomer_rank_frigid61.csv", index=False)
    (CACHE / f"isomer_top{TOPK}_frigid61.json").write_text(json.dumps(tops))


if __name__ == "__main__":
    main()
