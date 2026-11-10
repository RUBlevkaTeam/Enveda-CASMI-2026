"""Check of our generator on the 61 FRIGID molecules (EXPERIMENTS §79, §74): FPNet H condition, how many answers it finds.

  /mnt/raid/ashot/gen/venv/bin/python scripts/gen_check.py --ckpt /mnt/raid/ashot/gen/ckpt/run1/mlm_training_step_4000.pt

Same queries as FRIGID (artifacts/x1/frigid_x/c3_queries_x.parquet, logits c3_z_x.npz of FPNet H, bit selection fp_bits.npy of
the v2 pool): posterior of the 1 464 Morgan r2 4096 bits that FPNet predicts, a band of thresholds (MS-GPT's query band), formula
= the true one (truef) or the first formula of our final list (lead). Samples are decoded SAFE -> SMILES, kept if the formula
matches, ranked by frequency, then by the expected Tanimoto to the posterior. Runs on CPU (both GPUs train); labels stay local.
FRIGID on the same set: 31 without the answer in our lists -> top-10 2 (true formula) and 1 (lead formula).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
GEN = Path("/mnt/raid/ashot/gen")
sys.path.insert(0, str(GEN / "src/msgpt/src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.7)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--absent-only", action="store_true")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from omegaconf import OmegaConf
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import safe as sf
    from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel, normalize_mlm_checkpoint_state_dict
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec, load_molecule_tokenizer
    RDLogger.DisableLog("rdApp.*")

    q = pd.read_parquet(ROOT / "artifacts/x1/frigid_x/c3_queries_x.parquet")
    zf = np.load(ROOT / "artifacts/x1/frigid_x_z/c3_z_x.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    sel = np.flatnonzero(fpb < 4096)
    lists = {}
    for s in ("r1l", "r1n", "r1t"):
        sub = pd.read_csv(ROOT / f"artifacts/x1/{s}_v1/submission.csv")
        lists[s] = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))

    def k14(smi):
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else None

    cfg = OmegaConf.load(Path(a.ckpt).parent / "train.yaml")
    tok = load_molecule_tokenizer(str(GEN / "safe_gpt"))
    model = ConditionalMoleculeLanguageModel.from_config(cfg, len(tok), dropout=0.0)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("model_state_dict", sd)
    model.load_state_dict(normalize_mlm_checkpoint_state_dict(sd))
    model.eval()
    bos, eos = tok.bos_token_id, tok.eos_token_id
    thr = np.linspace(a.lo, a.hi, a.queries, dtype=np.float32)
    rows = []
    t0 = time.time()
    for n, r in enumerate(q.itertuples()):
        if a.limit and n >= a.limit:
            break
        tag, mid = r.name.split(":")
        keys = [k14(x) for x in lists[tag].get(mid, "").split(";") if x and x != "CCO"][:25]
        absent = r.key not in keys
        if a.absent_only and not absent:
            continue
        z = zmap[int(r.gid)]
        pi = np.zeros(4096, np.float32)
        pi[fpb[sel]] = 1.0 / (1.0 + np.exp(-z[sel]))
        fps = np.stack([(pi > t).astype(np.float32) for t in thr])
        res = dict(name=r.name, key=r.key, absent=bool(absent), formula=r.formula)
        for var, form in (("truef", r.formula), ("lead", list(r.a_formulas)[0] if len(r.a_formulas) else r.formula)):
            fv = np.asarray(formula_str_to_vec(form), np.float32)
            F = np.repeat(fps, a.samples, axis=0)
            V = np.repeat(fv[None], len(F), axis=0)
            seqs = []
            with torch.no_grad():
                for c in range(0, len(F), a.chunk):
                    ids = model.generate(fingerprint=torch.tensor(F[c:c + a.chunk]), formula_vec=torch.tensor(V[c:c + a.chunk]),
                                         max_len=a.max_len, temperature=1.0, top_k=50, top_p=0.95,
                                         bos_token_id=bos, eos_token_id=eos, num_samples=1)
                    for row in ids.tolist():
                        toks = []
                        for t in row[1:]:
                            if t == eos:
                                break
                            toks.append(t)
                        seqs.append(tok.decode(toks, skip_special_tokens=True))
            cnt, valid, fok, fp_of = Counter(), 0, 0, {}
            for s in seqs:
                try:
                    smi = sf.decode(s.replace(" ", ""), canonical=True, ignore_errors=True)
                except Exception:
                    smi = None
                m = Chem.MolFromSmiles(smi) if smi else None
                if m is None:
                    continue
                valid += 1
                if CalcMolFormula(m) != form:
                    continue
                fok += 1
                k = Chem.MolToInchiKey(m)[:14]
                cnt[k] += 1
                if k not in fp_of:
                    bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096)
                    on = np.zeros(4096, np.float32)
                    on[list(bv.GetOnBits())] = 1.0
                    fp_of[k] = float((on * pi).sum() / max(on.sum() + pi.sum() - (on * pi).sum(), 1e-6))
            order = sorted(cnt, key=lambda k: (-cnt[k], -fp_of[k]))
            rank = order.index(r.key) + 1 if r.key in order else None
            res[var] = dict(rank=rank, valid=valid, formula_ok=fok, unique=len(cnt), n=len(seqs))
        rows.append(res)
        print(n, r.name, "absent" if absent else "in-list", {v: res[v]["rank"] for v in ("truef", "lead")},
              {v: (res[v]["valid"], res[v]["formula_ok"], res[v]["unique"]) for v in ("truef", "lead")}, round(time.time() - t0), flush=True)

    def summ(sel_rows, var):
        if not sel_rows:
            return {}
        rk = [x[var]["rank"] for x in sel_rows]
        return dict(n=len(rk), top1=sum(r == 1 for r in rk), top10=sum(r is not None and r <= 10 for r in rk), any=sum(r is not None for r in rk),
                    valid=round(np.mean([x[var]["valid"] / x[var]["n"] for x in sel_rows]), 3),
                    formula_ok=round(np.mean([x[var]["formula_ok"] / x[var]["n"] for x in sel_rows]), 3),
                    unique=round(np.mean([x[var]["unique"] for x in sel_rows]), 1))
    out = {f"{grp}_{var}": summ([x for x in rows if grp == "all" or x["absent"]], var) for grp in ("all", "absent") for var in ("truef", "lead")}
    out.update(ckpt=a.ckpt, queries=a.queries, samples=a.samples, band=[a.lo, a.hi], seconds=round(time.time() - t0))
    print("GEN-CHECK", json.dumps(out), flush=True)
    path = Path(a.out or GEN / "logs" / f"gen_check_{Path(a.ckpt).stem}.json")
    path.write_text(json.dumps(dict(summary=out, rows=rows), indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
