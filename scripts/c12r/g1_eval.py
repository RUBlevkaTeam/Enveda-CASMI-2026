"""c12-R G1 harness (docs/c12r-runbook.md §3.5 «Контроль харнесса G1», §3.6 G1): ahmed's frozen v2lib Evaluator on
evalq.parquet (15 517 queries, 3 247 windows), logit-sum ensembles, query-level MRR (quick_summary keys: np_merged,
nplib_single, ...). ahmed's s2_eval script is not published; this is our replacement (deviation 17).

Run as a subprocess with cwd = R and C12R_ROOT = R (ahmed's code is imported only inside main()):
  python g1_eval.py --out g1.json --model A=fpnet:work/fpnet_a.pt --model D=dreams:<ckpt> --sets A,D,A+D
FPNet checkpoints load through ahmed's casmi.fpnet.load_model (weights_only=False inside his function); DreamsFP
checkpoints through torch.load(weights_only=True) -> dreams_model.dreams_fp_from_ckpt, then the fp16 inference recipe of
fpnet6.apply_dreams_recipe (Fourier path and attention in fp32), set by hand here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=fpnet|dreams:path")
    ap.add_argument("--sets", required=True, help="comma list of '+'-joined model names")
    a = ap.parse_args(argv)
    root = os.environ["C12R_ROOT"]
    os.chdir(root)
    for p in ("work/analysis/dreams_ft", "work/analysis/fpnet_v2", "src"):
        sys.path.insert(0, os.path.join(root, p))
    import torch
    from casmi import fpnet
    from casmi.traindata import Data
    import dreams_model as dm
    import v2lib
    t0 = time.time()
    models, info = {}, {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        info[name] = dict(kind=kind, path=path)
        try:                                                 # one bad checkpoint must not cost the other sets (G1 of D')
            info[name]["sha256"] = sha256(path)
            if kind == "fpnet":
                models[name] = fpnet.load_model(path, "cuda")
            elif kind == "dreams":
                ck = torch.load(path, map_location="cpu", weights_only=True)
                assert ck.get("arch") == "dreams_fp", (path, ck.get("arch"))
                m = dm.dreams_fp_from_ckpt(ck, "cuda")
                info[name].update(step=ck.get("step"), attn_fp32_trained=bool(m.backbone.cfg.attn_fp32))
                m.backbone.cfg.fourier_fp32 = True
                m.backbone.cfg.attn_fp32 = True              # fp16 recipe: attention in fp32 (fpnet6.apply_dreams_recipe)
                for att in m.backbone.transformer_encoder.atts:
                    att.fp32 = True
                models[name] = m.eval()
            else:
                raise ValueError(kind)
        except Exception as e:                               # noqa: BLE001 (recorded; its sets are skipped)
            info[name]["error"] = repr(e)[:2000]
        print(f"[g1] model {name}: {info[name]}", flush=True)
    D = Data("cuda", K=63, seed=11, holdout_folds=("np", "nplib", "syn", "plusk", "twin"))
    ev = v2lib.Evaluator(D, "cuda")
    out = dict(models=info, sets={}, skipped={}, n_queries=int(len(ev.Q)), n_windows=int(len(ev.groups)),
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    for s in a.sets.split(","):
        bad = [n for n in s.split("+") if n not in models]
        if bad:
            out["skipped"][s] = f"model(s) not loaded: {bad}"
            print(f"[g1] {s}: SKIPPED ({out['skipped'][s]})", flush=True)
            continue
        ms = [models[n] for n in s.split("+")]
        res = ev.run(ms, tag=s)
        q = res.groupby(["qset", "level"]).rr.mean()
        out["sets"][s] = {f"{x}_{y}": round(float(v), 6) for (x, y), v in q.items()}
        print(f"[g1] {s}: " + " ".join(f"{k}={v:.4f}" for k, v in out["sets"][s].items()), flush=True)
    out["secs"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("[g1] done", out["secs"], "s", flush=True)
    return out


if __name__ == "__main__":
    main()
