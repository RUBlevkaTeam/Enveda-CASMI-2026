"""k0 casmi-c12r-snap (docs/c12r-runbook.md §3.1): snapshot of ahmed's inputs under pins. CPU, no internet, never public.

1. sha256 + bytes of every file of TC (casmi26-training-code) and SC (casmi26-spec-cache) -> out/tc_sha.json, sc_sha.json;
2. POOL / V4B files used by c12-R: copied with on-the-fly sha256, checked against scripts/ahmed_sha.json (embedded),
   else PIN FAIL; the originals of the files c12-R patches are checked against the patch table (orig_sha);
3. sha256 of models/A4R.json in the output of kratosyan/casmi-train-a4ptrain -> out/a4r_sha.json (c20, §4);
4. copies: out/snap/tc/<every TC file>, out/snap/pool/<7 files>, out/snap/v4b/<used files>; out/snap/MANIFEST.json.
G0 proper (TC sha = local copy of 23.10) is checked locally by `prepare_kaggle_c12r.py release k0`.
"""
from __future__ import annotations

import glob
import os

import c12r_driver as D


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    snap = os.path.join(D.OUT, "snap")
    # 1. full listings of TC and SC
    for key, fn in (("TC", "tc_sha.json"), ("SC", "sc_sha.json")):
        files = D.hash_tree(roots[key])
        D.write_json(os.path.join(D.OUT, fn), dict(ref=cfg["inputs"][key]["ref"], root=roots[key], files=files,
                                                   n_files=len(files), bytes=sum(v["bytes"] for v in files.values())))
        D.log(f"{key}: {len(files)} files, {sum(v['bytes'] for v in files.values())} bytes")
    tc = D.read_json(os.path.join(D.OUT, "tc_sha.json"))["files"]
    run.gate("tc_listing", len(tc) > 0, n_files=len(tc), expected_listing=cfg["tc_n_files_listing"])
    # 2a. originals of the patched TC files (early warning; G0 proper is local)
    bad = {}
    for var, spec in sorted(cfg["patches"].items()):
        got = tc.get(spec["file"], {}).get("sha256")
        if got != spec["orig_sha"]:
            bad[var] = dict(file=spec["file"], got=got, pin=spec["orig_sha"])
    run.gate("tc_patch_originals", not bad, n=len(cfg["patches"]), bad=bad)
    # 3. A4R
    hits = sorted(glob.glob(os.path.join(roots["A4PT"], cfg["a4r_glob"]), recursive=True), key=len)
    if hits:                                                 # as OURS_KERNEL_LINK: shortest **/models/A4R.json
        a4r = dict(ref=cfg["inputs"]["A4PT"]["ref"], path=os.path.relpath(hits[0], roots["A4PT"]),
                   sha256=D.sha256_file(hits[0]), bytes=os.path.getsize(hits[0]), n_hits=len(hits))
    else:
        a4r = dict(ref=cfg["inputs"]["A4PT"]["ref"], path=None, sha256=None, bytes=None,
                   listing=sorted(os.listdir(roots["A4PT"]))[:50])
    D.write_json(os.path.join(D.OUT, "a4r_sha.json"), a4r)
    run.gate("a4r", a4r["sha256"] is not None, **{k: v for k, v in a4r.items() if k != "listing"})
    # 4. copies: TC (all files), POOL / V4B (used files, pinned)
    man = {}
    for rel in sorted(tc):
        sha, n = D.copy_hashed(os.path.join(roots["TC"], rel), os.path.join(snap, "tc", rel))
        man[f"tc/{rel}"] = dict(source=cfg["inputs"]["TC"]["ref"], rel=rel, sha256=sha, bytes=n)
        if sha != tc[rel]["sha256"]:
            raise D.C12RFail(f"COPY FAIL tc/{rel}: sha changed during copy")
    pin_bad = {}
    for key, sub in (("POOL", "pool"), ("V4B", "v4b")):
        for rel, (sha_pin, n_pin) in sorted(cfg["pins_ahmed"][key].items()):
            src = os.path.join(roots[key], rel)
            if not os.path.isfile(src):
                pin_bad[f"{key}/{rel}"] = "missing"
                continue
            sha, n = D.copy_hashed(src, os.path.join(snap, sub, rel))
            man[f"{sub}/{rel}"] = dict(source=cfg["inputs"][key]["ref"], rel=rel, sha256=sha, bytes=n)
            if (sha, n) != (sha_pin, n_pin):
                pin_bad[f"{key}/{rel}"] = dict(sha256=sha, bytes=n, pin=sha_pin, pin_bytes=n_pin)
    run.gate("pins_pool_v4b", not pin_bad, n=sum(len(v) for v in cfg["pins_ahmed"].values()), bad=pin_bad)
    D.write_json(os.path.join(snap, "MANIFEST.json"), dict(files=man, n_files=len(man),
                                                           bytes=sum(v["bytes"] for v in man.values())))
    D.log(f"snapshot: {len(man)} files, {sum(v['bytes'] for v in man.values())} bytes")
    ok = all(g["ok"] for g in run.gates.values())
    return "PASS" if ok else "FAIL"
