"""Our scorers inside the fork's neural blend (EXPERIMENTS §107). Embedded into the fork notebook by scripts/make_fork_nblend.py.

  score  EVIDENCE TEST OUT FP_ASSETS CODE_PKG M0_DIR M2_DIR   # nb_fp.json (FPNet H f.z), nb_m0.json (MSNet-DANN), nb_m2.json (DreaMS-DANN)
  blend  NEURAL_PARQUET OUT W                                 # neural_score := (1-W) z(fork neural) + W z(z fp + z m0 [+ z m2])

`score` reads the candidate rows of the fork (molecule_id, smiles) from EVIDENCE, runs the two MSNet models as subprocesses
(casmi.msnet_infer of CODE_PKG; one GPU each when two are visible) and FPNet H in this process (casmi.e1 of FP_ASSETS).
Every part writes its own JSON {molecule_id: {smiles: score}}; a failed part leaves no file. `blend` uses the parts that exist
(FPNet and MSNet-DANN are required), keeps the fork's file as neural_candidate_features_fork.parquet, and touches only
molecules where the fork's neural scores are usable. Any failure leaves the fork's file as it was.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd


def log(*a):
    print("NBLEND", *a, flush=True)


def arr(v):
    return np.asarray(json.loads(v) if isinstance(v, str) else v, np.float32)


def fpnet_scores(cands, test, assets):
    hits = sorted(glob.glob(os.path.join(assets, "**", "e1", "fpnet.py"), recursive=True), key=len)
    assert hits, "no e1/fpnet.py in the FPNet assets"
    pkg = os.path.dirname(os.path.dirname(hits[0]))
    if os.path.basename(pkg) == "casmi":
        sys.path.insert(0, os.path.dirname(pkg))
    else:   # Kaggle may flatten the uploaded folder
        os.makedirs("/tmp/nb_fppkg", exist_ok=True)
        if not os.path.lexists("/tmp/nb_fppkg/casmi"):
            os.symlink(pkg, "/tmp/nb_fppkg/casmi")
        sys.path.insert(0, "/tmp/nb_fppkg")
    import torch
    from casmi.e1 import chem, fpnet
    from casmi.e1.spectra import merge_spectra
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    bits = np.load(sorted(glob.glob(os.path.join(assets, "**", "msf_fp_bits.npy"), recursive=True), key=len)[0]).astype(np.int64)
    model = sorted(glob.glob(os.path.join(assets, "**", "msf_fpnet_H.pt"), recursive=True), key=len)[0]
    bank = fpnet.ModelBank([model], device="cuda" if torch.cuda.is_available() else "cpu")

    def query_logits(spectra, max_spec=16):   # as the MSFUSE runner of EXPERIMENTS §92 (pseudo_fpz z vectors)
        spectra = spectra[:max_spec]
        items_s = []
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]), ce=float(s["ce"]) if ce_ok else 0.0,
                                ce_known=1.0 if ce_ok else 0.0, n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"])))
        items_m = []
        for md in (1, -1):
            grp = [s for s in spectra if s["mode"] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            ads = [s["adduct"] for s in grp]
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)), ce=float(np.mean(ces)) if ces else 0.0,
                                ce_known=1.0 if ces else 0.0, n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md)))
        zs, _ = bank.logits_el(items_s)
        zm, _ = bank.logits_el(items_m)
        return 0.5 * (zs.mean(0) + zm.mean(0))

    te = pd.read_parquet(test)
    out, bad = {}, 0
    for mid, sub in te.groupby("molecule_id", sort=False):
        mid = str(mid)
        if mid not in cands:
            continue
        sp = []
        for r in sub.itertuples():
            ce = arr(r.collision_energy_ev) if r.collision_energy_ev is not None else np.zeros(0)
            sp.append(dict(mz=arr(r.ms2_mzs), it=arr(r.ms2_normalized_intensities), prec=float(r.precursor_mz), adduct=str(r.adduct),
                           ce=float(np.mean(ce)) if len(ce) else None, ce_n=max(len(ce), 1),
                           mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
        try:
            z = np.asarray(query_logits(sp), np.float32)
        except Exception as e:
            bad += 1
            if bad <= 3:
                log("fpnet query failed", mid, repr(e)[:200])
            continue
        d = {}
        for s in cands[mid]:
            fp = chem.raw_fingerprint(s)
            if fp is not None:
                d[s] = round(float(np.asarray(fp)[bits].astype(np.float32) @ z), 5)
        out[mid] = d
    return out, bad


def score(evidence, test, outdir, assets, code_pkg, m0_dir, m2_dir):
    t0 = time.time()
    os.makedirs(outdir, exist_ok=True)
    ev = pd.read_parquet(evidence, columns=["molecule_id", "smiles"])
    cands = {str(m): list(dict.fromkeys(g.smiles.astype(str))) for m, g in ev.groupby("molecule_id", sort=False)}
    cj = os.path.join(outdir, "nb_cands.json")
    json.dump(cands, open(cj, "w"))
    code = os.path.join(outdir, "nb_code")
    os.makedirs(code, exist_ok=True)
    if not os.path.lexists(os.path.join(code, "casmi")):
        os.symlink(code_pkg, os.path.join(code, "casmi"))
    try:
        import torch
        ngpu = torch.cuda.device_count()
    except Exception:
        ngpu = 0
    procs = {}
    for i, (tag, mdir) in enumerate((("m0", m0_dir), ("m2", m2_dir))):
        if not mdir:
            continue
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([code] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]), OMP_NUM_THREADS="2")
        if ngpu:
            env["CUDA_VISIBLE_DEVICES"] = str(i % ngpu if ngpu > 1 else 0)
        cmd = [sys.executable, "-W", "ignore", "-m", "casmi.msnet_infer", "--models", mdir, "--test", test, "--cands", cj,
               "--out", os.path.join(outdir, f"nb_{tag}.json.tmp"), "--device", "cuda" if ngpu else "cpu", "--jobs", "2"]
        procs[tag] = subprocess.Popen(cmd, stdout=open(os.path.join(outdir, f"nb_{tag}.log"), "w"), stderr=subprocess.STDOUT, cwd="/tmp", env=env)
    try:
        fp, bad = fpnet_scores(cands, test, assets)
        json.dump(fp, open(os.path.join(outdir, "nb_fp.json"), "w"))
        log(f"fpnet molecules {len(fp)} failed {bad} {time.time() - t0:.0f}s")
    except Exception as e:
        log("fpnet failed", repr(e)[:400])
    for tag, p in procs.items():
        rc = p.wait()
        tmp = os.path.join(outdir, f"nb_{tag}.json.tmp")
        if rc == 0 and os.path.isfile(tmp):
            os.replace(tmp, os.path.join(outdir, f"nb_{tag}.json"))
        tail = open(os.path.join(outdir, f"nb_{tag}.log")).read()[-400:]
        log(f"{tag} rc {rc} {time.time() - t0:.0f}s", tail.replace("\n", " | "))
    log(f"score done {time.time() - t0:.0f}s")


def zg(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros(len(v))
    return np.where(ok, (v - v[ok].mean()) / max(v[ok].std(), 1e-6), -3.0)


def blend(neural, outdir, w):
    w = float(w)
    parts = {}
    for tag in ("fp", "m0", "m2"):
        p = os.path.join(outdir, f"nb_{tag}.json")
        if os.path.isfile(p):
            parts[tag] = json.load(open(p))
    st = dict(parts=sorted(parts), w=w, molecules=0, blended=0, skipped_inactive=0, skipped_missing=0, top_changed=0)
    if "fp" not in parts or "m0" not in parts:
        log("blend skipped: FPNet and MSNet-DANN are required, have", sorted(parts))
        st["status"] = "skipped"
        json.dump(st, open(os.path.join(outdir, "nblend_report.json"), "w"))
        return st
    nf = pd.read_parquet(neural)
    nf.to_parquet(os.path.join(os.path.dirname(neural), "neural_candidate_features_fork.parquet"), index=False)
    new = nf.neural_score.astype(float).values.copy()
    for mid, g in nf.groupby(nf.molecule_id.astype(str), sort=False):
        st["molecules"] += 1
        idx = g.index.values
        if not (bool(g.neural_ok.astype(bool).all()) and np.isfinite(g.neural_score.astype(float)).all()):
            st["skipped_inactive"] += 1
            continue
        use = [t for t in parts if parts[t].get(mid)]
        if "fp" not in use or "m0" not in use:
            st["skipped_missing"] += 1
            continue
        sm = g.smiles.astype(str).tolist()
        own = sum(zg([np.nan if parts[t][mid].get(x) is None else parts[t][mid][x] for x in sm]) for t in use)
        s = (1 - w) * zg(g.neural_score.astype(float).values) + w * zg(own)
        st["top_changed"] += int(np.argmax(s) != np.argmax(g.neural_score.astype(float).values))
        new[nf.index.get_indexer(idx)] = s
        st["blended"] += 1
    nf["neural_score"] = new
    nf.to_parquet(neural + ".tmp", index=False)
    os.replace(neural + ".tmp", neural)
    st["status"] = "applied"
    json.dump(st, open(os.path.join(outdir, "nblend_report.json"), "w"))
    log("blend", json.dumps(st))
    return st


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(*sys.argv[2:9])
    elif sys.argv[1] == "blend":
        blend(*sys.argv[2:5])
