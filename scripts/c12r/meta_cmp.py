"""c12-R k5: metadata of our fe_D' (extract_step20k_ema.py output) against ahmed's fe_D.pt (docs/c12r-runbook.md §3.6
step 6; extract_step20k_ema.py --check cannot be used: it requires equal bcfg, and D' has attn_fp32 True by construction,
deviation 13). Both files load with torch.load(weights_only=True).

  arch, step, nbits, fcfg and the tensor names equal; bcfg differs only in attn_fp32 (True vs False); args differ only in
  the allowed keys (attn_bf16, save_every and — when k3 decided so or a second session ran — grad_ckpt, mem_cap_gb,
  resume); relative norms of the tensor differences are printed (report).
"""
from __future__ import annotations

import argparse
import json


def compare(ours: dict, ref: dict, allowed_args) -> dict:
    rep = {}
    for k in ("arch", "step", "nbits", "fcfg"):
        rep[k] = dict(equal=ours.get(k) == ref.get(k), ours=ours.get(k), ref=ref.get(k))
    names_o, names_r = list(ours["model"]), list(ref["model"])
    rep["tensor_names"] = dict(equal=names_o == names_r, n_ours=len(names_o), n_ref=len(names_r))
    bo, br = dict(ours.get("bcfg") or {}), dict(ref.get("bcfg") or {})
    bdiff = sorted(k for k in set(bo) | set(br) if bo.get(k) != br.get(k))
    rep["bcfg"] = dict(diff=bdiff, ok=bdiff == ["attn_fp32"] and bo.get("attn_fp32") is True
                       and br.get("attn_fp32") is False)
    ao, ar = dict(ours.get("args") or {}), dict(ref.get("args") or {})
    adiff = sorted(k for k in set(ao) | set(ar) if ao.get(k) != ar.get(k))
    rep["args"] = dict(diff={k: [ao.get(k), ar.get(k)] for k in adiff}, ok=set(adiff) <= set(allowed_args),
                       allowed=sorted(allowed_args))
    norms = {}
    if rep["tensor_names"]["equal"]:
        import torch
        for k in names_o:
            a, b = ours["model"][k].float(), ref["model"][k].float()
            if a.shape != b.shape:
                norms[k] = dict(shape_ours=list(a.shape), shape_ref=list(b.shape))
                continue
            nb = float(b.norm())
            norms[k] = round(float((a - b).norm()) / nb, 6) if nb else float((a - b).norm())
        vals = sorted(v for v in norms.values() if isinstance(v, float))
        rep["rel_diff"] = dict(max=vals[-1] if vals else None, median=vals[len(vals) // 2] if vals else None,
                               n=len(vals), shape_mismatch=[k for k, v in norms.items() if isinstance(v, dict)])
    rep["ok"] = bool(all(rep[k]["equal"] for k in ("arch", "step", "nbits", "fcfg", "tensor_names"))
                     and rep["bcfg"]["ok"] and rep["args"]["ok"] and not (rep.get("rel_diff") or {}).get("shape_mismatch"))
    rep["per_tensor_rel_diff"] = norms
    return rep


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--allowed_args", default="attn_bf16,save_every")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    ours = torch.load(a.ours, map_location="cpu", weights_only=True)
    ref = torch.load(a.ref, map_location="cpu", weights_only=True)
    rep = compare(ours, ref, [x for x in a.allowed_args.split(",") if x])
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True, default=str)
    print("[meta_cmp]", json.dumps({k: v for k, v in rep.items() if k != "per_tensor_rel_diff"}, default=str)[:3000],
          flush=True)
    return rep


if __name__ == "__main__":
    main()
