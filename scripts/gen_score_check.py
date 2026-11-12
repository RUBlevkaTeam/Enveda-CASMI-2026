"""Our generator (EXPERIMENTS §79) as a scorer: log P(SAFE of the isomer | FPNet fingerprint, formula) on the isomer sets of
the MSNet check (EXPERIMENTS §86); compared with FPNet f·z and MSNet on the same sets.

  <gen venv>/python scripts/gen_score_check.py --ckpt /mnt/raid/ashot/gen/ckpt/run1/mlm_training_step_52000.pt

Sets: /mnt/raid/ashot/gen/msnet_check/sets.json (answer + 300 random same-formula isomers, 328 molecules), MSNet scores
msnet_f0_both_hard.json. Condition: FPNet H posterior on the 1 464 predictable Morgan bits, binarised at 0.3 and 0.5 (mean of
the two log-likelihoods). Teacher forcing as in training (bos + SAFE tokens + eos), bf16 on one GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
GEN = Path("/mnt/raid/ashot/gen")
sys.path.insert(0, str(GEN / "src/msgpt/src"))
CHK = GEN / "msnet_check"


def to_safe(s):
    from ms_gpt.data.mlm_pretraining_dataset import smiles_to_safe
    return smiles_to_safe(s) or s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.5])
    a = ap.parse_args()
    from omegaconf import OmegaConf
    from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel, normalize_mlm_checkpoint_state_dict
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec, load_molecule_tokenizer
    sets = json.loads((CHK / "sets.json").read_text())
    ms = json.loads((CHK / "msnet_f0_both_hard.json").read_text())
    q = pd.read_parquet(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_queries.parquet").set_index("name")
    zf = np.load(ROOT / "artifacts/x1/pseudo_fpz_v1/fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    fpb = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    sel = np.flatnonzero(fpb < 4096)
    cfg = OmegaConf.load(Path(a.ckpt).parent / "train.yaml")
    tok = load_molecule_tokenizer(str(GEN / "safe_gpt"))
    model = ConditionalMoleculeLanguageModel.from_config(cfg, len(tok), dropout=0.0)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(normalize_mlm_checkpoint_state_dict(sd.get("model_state_dict", sd)))
    dev = torch.device("cuda")
    model.to(dev).eval()
    bos, eos, pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
    allsmi = sorted({s for v in sets.values() for s, *_ in v})
    with Pool(12) as p:
        safe = dict(zip(allsmi, p.map(to_safe, allsmi, chunksize=500)))
    print("safe", len(safe), flush=True)

    def z(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        return np.where(ok, (v - np.nanmean(v[ok])) / (np.nanstd(v[ok]) + 1e-9), -9.0) if ok.sum() > 1 else np.zeros(len(v))

    rows = []
    for n, (name, out) in enumerate(sets.items()):
        smis = [s for s, *_ in out]
        lab = np.array([y for *_, y in out])
        fz = np.array([f for _, _, f, _ in out], float)
        msv = np.array([np.nan if (ms.get(name) or {}).get(s) is None else ms[name][s] for s in smis], float)
        zz = zmap[int(q.gid[name])]
        pi = np.zeros(4096, np.float32)
        pi[fpb[sel]] = 1.0 / (1.0 + np.exp(-zz[sel]))
        fv = torch.tensor(np.asarray(formula_str_to_vec(q.formula[name]), np.float32), device=dev)
        seqs = []
        for s in smis:
            t = tok.encode(safe[s])[: cfg.model.max_seq_len - 2]
            seqs.append([bos] + t + [eos])
        ll = np.zeros((len(a.thr), len(seqs)))
        for ti, thr in enumerate(a.thr):
            fp = torch.tensor((pi > thr).astype(np.float32), device=dev)
            for c in range(0, len(seqs), a.batch):
                chunk = seqs[c:c + a.batch]
                L = max(len(x) for x in chunk)
                ids = torch.full((len(chunk), L), pad, dtype=torch.long, device=dev)
                msk = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
                for i, x in enumerate(chunk):
                    ids[i, :len(x)] = torch.tensor(x, device=dev)
                    msk[i, :len(x)] = 1
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(ids, fp[None].expand(len(chunk), -1), fv[None].expand(len(chunk), -1), attention_mask=msk).logits.float()
                lp = F.log_softmax(lg[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0] * msk[:, 1:]
                ll[ti, c:c + len(chunk)] = lp.sum(1).cpu().numpy()
        gen = ll.mean(0)
        cols = {"fpnet": fz, "msnet": msv, "gen": gen, "fpnet+msnet": z(fz) + z(msv), "fpnet+msnet+gen": z(fz) + z(msv) + z(gen), "fpnet+gen": z(fz) + z(gen)}
        r = {"name": name, "set": name[:3]}
        for c, v in cols.items():
            v = np.where(np.isfinite(v), v, -1e18)
            r[c] = int((v > v[lab == 1][0]).sum()) + 1
        rows.append(r)
        if (n + 1) % 50 == 0:
            print(n + 1, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CHK / f"gen_score_{Path(a.ckpt).stem}.csv", index=False)
    for c in ("fpnet", "msnet", "gen", "fpnet+gen", "fpnet+msnet", "fpnet+msnet+gen"):
        for g, sub in [("all", df)] + list(df.groupby("set")):
            rk = sub[c]
            print(f"{c:16s} {g:4s} n {len(sub):3d} top1 {int((rk == 1).sum()):3d} top5 {int((rk <= 5).sum()):3d} mrr {np.mean(1 / rk):.3f}")


if __name__ == "__main__":
    main()
