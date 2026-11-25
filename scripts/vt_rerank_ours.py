"""Наши модели как третий и четвёртый скорер в переранжировании первых 40 структур яруса (EXPERIMENTS §204).

  /mnt/raid/ashot/gen/venv/bin/python scripts/vt_rerank_ours.py score   # MSNet-DANN / DreaMS-DANN на 50 структурах яруса каждой молекулы (GPU)
  .venv/bin/python scripts/vt_rerank_ours.py eval                       # слияние правилом автора, ΔRR к базе и к ярусу автора
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "artifacts/kaggle/vt_ablation_out"
SC = Path("/mnt/raid/ashot/gen/vt/vt_rerank_ours.json")


def _bits(s):
    import full_iso_build as B
    from rdkit import Chem
    if "gen" not in B.W:
        B.init()
    mol = Chem.MolFromSmiles(s)
    try:
        mol = B.W["te"].Canonicalize(mol)
    except Exception:  # noqa: BLE001
        pass
    return np.packbits(B.W["gen"].GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()


def score():
    import torch
    from casmi import fpnet, msnet
    from casmi.msnet_infer import molecule_embedding
    from full_iso_eval import MOD
    R = {}
    for w in "htk":
        R.update({(w, m): d for m, d in json.load(open(OUT / f"{w}_vt_lists.json")).items()})
    uniq = sorted({s for d in R.values() for s in d["smiles"]})
    with Pool(12) as p:
        fp = dict(zip(uniq, p.map(_bits, uniq, chunksize=200)))
    print("структур", len(uniq), flush=True)
    dev = "cuda:0"
    models = {k: msnet.load_model(p, dev) for k, p in MOD.items()}
    res = {}
    for w in "htk":
        te = pd.read_parquet(ROOT / f"artifacts/kaggle/casmi_vt_ablation/{w}_test.parquet")
        by = {m: g for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
        for (ww, m), d in R.items():
            if ww != w or not d["smiles"]:
                continue
            bits = np.unpackbits(np.frombuffer(b"".join(fp[s] for s in d["smiles"]), np.uint8).reshape(len(d["smiles"]), -1), axis=1)[:, :fpnet.N_BITS]
            bits = torch.as_tensor(bits.astype(np.float32), device=dev)
            enc = fpnet.encode_rows(by[m])
            r = {}
            with torch.no_grad():
                for k, mod in models.items():
                    q = molecule_embedding(mod, enc, dev)
                    if q is not None:
                        r[k] = [float(x) for x in (mod.embed_candidates(bits, None) @ q).float().cpu()]
            res[f"{w}|{m}"] = r
        print(w, len(res), flush=True)
    SC.write_text(json.dumps(res))


def evaluate():
    import pseudo2_profile as P
    from vt_rules import merge
    S = json.loads(SC.read_text())
    zs = lambda v: (v - v.mean()) / (v.std() or 1.0)  # noqa: E731
    rows, M = [], []
    for w in "htk":
        d = pd.read_parquet(OUT / f"{w}_merged.parquet")
        d = d[d.lists == "base"]
        R = json.load(open(OUT / f"{w}_vt_lists.json"))
        ans = P.answers(P.SETS[w][1])
        g = P.ROOT / f"artifacts/pseudo_{w}/groups.csv"
        grp = pd.read_csv(g, index_col=0).iloc[:, 0].astype(str).to_dict() if w == "k" and g.exists() else {}
        for r in d.itertuples():
            a = ans.get(r.molecule_id)
            if a is None or grp.get(r.molecule_id) == "MULTIPLEX":
                continue
            M.append((w, r.molecule_id, [t for t in r.plain.split(";") if t][:25], R[r.molecule_id], a, r.strat))
    kc = P.keys_for([x for x in (s for a in M for s in a[2])])

    def rank(L, key, a):
        lk = []
        for x in L:
            k = kc.get(x) or key.get(x)
            if k and k not in lk:
                lk.append(k)
        return lk.index(a) + 1 if a in lk else 0
    grid = [("автор", {})]
    for lam in (0.25, 0.5, 1.0, 2.0):
        grid += [(f"+{lam} MSNet", dict(msnet=lam)), (f"+{lam} DreaMS", dict(dreams=lam)), (f"+{lam} оба", dict(msnet=lam / 2, dreams=lam / 2))]
    base = None
    rng = np.random.default_rng(0)
    for name, wt in grid:
        rr, tr, full = [], [], []
        for w, m, L, d, a, st in M:
            n = min(40, len(d["smiles"]))
            e = d
            s = S.get(f"{w}|{m}", {})
            if wt and n >= 2 and all(k in s for k in wt) and len(d.get("sn") or []) >= n:
                comb = np.asarray(d["sn"][:n], float)
                for k, v in wt.items():
                    comb = comb + v * zs(np.asarray(s[k][:n]))
                o = [int(i) for i in np.argsort(-comb, kind="stable")]
                e = dict(d, **{k: [d[k][i] for i in o] + list(d[k][n:]) for k in ("smiles", "keys", "s")})
            if a in e["keys"]:
                tr.append((w, m, e["keys"].index(a) + 1, a in d["tower_keys"]))
            key = dict(zip(e["smiles"], e["keys"]))
            rk = rank(merge(L, e, 1.0, 1.5, fill=(3, 8)), key, a)
            rr.append(1 / rk if rk and st else (0.0 if st else np.nan))
            full.append(1 / rk if rk else 0.0)
        rr, full = np.array(rr), np.array(full)
        t = pd.DataFrame(tr, columns=["w", "m", "r", "tow"])
        if base is None:
            base = (rr, full)
        dl = np.nan_to_num(rr - base[0])
        df = full - base[1]
        bs = np.percentile(df[rng.integers(0, len(df), size=(3000, len(df)))].sum(1), [2.5, 97.5])
        x = [f"{c}: n {len(q)}, 1-х {int((q.r == 1).sum())}, ≤3 {int((q.r <= 3).sum())}, ≤10 {int((q.r <= 10).sum())}, MRR {np.mean(1 / q.r):.3f}" for c, q in (("R1h", t[t.w == "h"]), ("прочие", t[t.w != "h"]))]
        print(f"{name:14s} место ответа в ярусе {' | '.join(x)} || ΔRR к автору: стратум {dl.sum():+.2f}, все списки {df.sum():+.2f} [{bs[0]:+.2f}; {bs[1]:+.2f}]")


if __name__ == "__main__":
    {"score": score, "eval": evaluate}[sys.argv[1]]()
