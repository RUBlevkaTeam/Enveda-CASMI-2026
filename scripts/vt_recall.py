"""Сколько ответов псевдотестов лежит в ярусе виртуальных структур и как их ранжируют наши модели (EXPERIMENTS §198).

  .venv/bin/python scripts/vt_recall.py keys      # ключи метрики виртуальных структур в окнах (формула лидера) → vt_keys.parquet
  /mnt/raid/ashot/gen/venv/bin/python scripts/vt_recall.py score   # наши MSNet-DANN / DreaMS-DANN на них: место ответа
"""
import gzip
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = Path("/mnt/raid/ashot/gen/vt")
W = Path("/mnt/raid/ashot/gen/kg_out/vt_windows/vt_windows.json.gz")


def _f(args):
    import full_iso_build as B
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    if "gen" not in B.W:
        B.init()
    m, formula, rows = args
    out = []
    for s, npar, pc in rows:
        mol = Chem.MolFromSmiles(s)
        if mol is None or CalcMolFormula(mol) != formula:
            continue
        try:
            t = B.W["te"].Canonicalize(mol)
        except Exception:  # noqa: BLE001
            t = mol
        bits = np.packbits(B.W["gen"].GetFingerprintAsNumPy(t).astype(np.uint8))
        m2 = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m2)
        try:
            mk = Chem.MolToInchiKey(B.W["te"].Canonicalize(m2))[:14]
        except Exception:  # noqa: BLE001
            mk = Chem.MolToInchiKey(m2)[:14]
        out.append((m, s, npar, pc, mk, bits.tobytes()))
    return out


def keys():
    OUT.mkdir(exist_ok=True)
    tasks = {t["m"]: t for t in json.load(open("/mnt/raid/ashot/gen/full_iso/tasks.json"))}
    win = json.load(gzip.open(W, "rt"))
    jobs = []
    for m, rows in win.items():
        for i in range(0, len(rows), 300):
            jobs.append((m, tasks[m]["formula"], rows[i:i + 300]))
    with Pool(16) as p:
        rec = [r for part in p.imap_unordered(_f, jobs, chunksize=1) for r in part]
    d = pd.DataFrame(rec, columns=["m", "smiles", "npar", "pc", "mk", "bits"])
    d.to_parquet(OUT / "vt_keys.parquet")
    d["set"] = d.m.map(lambda m: tasks[m]["set"])
    ans = {m: t["key"] for m, t in tasks.items()}
    hit = d[d.mk == d.m.map(ans)].drop_duplicates("m")
    tot = pd.Series([t["set"] for t in tasks.values()]).value_counts()
    print("строк в формуле лидера", len(d), "молекул с ними", d.m.nunique())
    print("ответ в ярусе (среди промахов):", hit.groupby("set").size().to_dict(), "из", tot.to_dict())
    print("из них ответ есть и в PubChem (vt_pc):", int(hit.pc.sum()), "| родителей (медиана)", hit.npar.median())
    print("кандидатов яруса на молекулу (медиана)", d.groupby("m").size().median())


def score():
    import torch
    from casmi import fpnet, msnet
    from casmi.msnet_infer import molecule_embedding
    from full_iso_eval import MOD, TESTS
    d = pd.read_parquet(OUT / "vt_keys.parquet")
    tasks = {t["m"]: t for t in json.load(open("/mnt/raid/ashot/gen/full_iso/tasks.json"))}
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    by = {m: g for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    dev = "cuda:0"
    models = {k: msnet.load_model(p, dev) for k, p in MOD.items()}
    rows = []
    for m, g in d.groupby("m"):
        i0 = np.flatnonzero((g.mk == tasks[m]["key"]).to_numpy())
        if not len(i0):
            continue
        bits = torch.as_tensor(np.unpackbits(np.frombuffer(b"".join(g.bits), np.uint8).reshape(len(g), -1), axis=1)[:, :fpnet.N_BITS].astype(np.float32), device=dev)
        enc = fpnet.encode_rows(by[m])
        r = dict(m=m, set=tasks[m]["set"], n=len(g))
        with torch.no_grad():
            for k, mod in models.items():
                c = torch.cat([mod.embed_candidates(bits[i:i + 4096], None) for i in range(0, len(bits), 4096)])
                s = (c @ molecule_embedding(mod, enc, dev)).float().cpu().numpy()
                r[k] = int(min((s >= s[i]).sum() for i in i0))
        rows.append(r)
    r = pd.DataFrame(rows)
    print(r.groupby("set").agg(n=("m", "size")).T.to_string())
    for s, x in list(r.groupby("set")) + [("ВСЕ", r)]:
        for k in models:
            print(f"{s} {k}: молекул с ответом в ярусе {len(x)} | место среди структур яруса: 1-е {int((x[k] <= 1).sum())}, ≤3 {int((x[k] <= 3).sum())}, ≤25 {int((x[k] <= 25).sum())}, медиана {x[k].median():.0f} из {x.n.median():.0f}")


if __name__ == "__main__":
    {"keys": keys, "score": score}[sys.argv[1]]()
