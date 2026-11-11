"""ICEBERG + GLACIER on the top-100 PubChem isomers by FPNet f·z of the 61 FRIGID molecules (EXPERIMENTS §84).

  python scripts/make_isomer_ice.py      # dataset kratosyan/casmi-isomer-ice + script kernel casmi26-isomer-ice

Dataset: iso_test.parquet (spectra of the 61 molecules from the pseudotest test files, molecule_id = 'set:id', competition
columns) and iso_cands.json ({molecule_id: [smiles, ...]}); no answers. Kernel: the environment part of our replay kernel
(artifacts/kaggle/icr_replay/run.py up to setup(): casmi-icr, casmi-glr, checkpoints, wheels, site) verbatim, then
build_ice_input + run_ice and run_gl on these items. Ranks are computed locally (labels stay here).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/mnt/raid/ashot/gen/pcrank_check")
DS = ROOT / "artifacts/kaggle/casmi_isomer_ice"
KD = ROOT / "artifacts/kaggle/isomer_ice_kernel"
REPLAY = ROOT / "artifacts/kaggle/icr_replay"

MAIN = r'''

# ---------- isomer ICE (kratosyan, EXPERIMENTS §84) ----------
if __name__ == "__main__":
    import pandas as pd
    os.makedirs(WORK, exist_ok=True)
    st = {}
    setup(st)
    log("setup", json.dumps({k: st[k] for k in ("icr", "glr", "site") if k in st}, default=str)[:600])
    te = pd.read_parquet(find("iso_test.parquet"))
    cands = read_json(find("iso_cands.json"))
    items = CTX["ice_fuse"].build_ice_input(te, cands)
    log("items", len(items), sum(len(it["cands"]) for it in items))
    t = time.time()
    ice = CTX["ice_fuse"].run_ice(ICE_PKG, items, workdir=os.path.join(OUT, "ice_work"), device="cuda", budget_s=14000.0,
                                  site=SITE, log=log)
    log("ice done", round(time.time() - t), sum(v is not None for d in ice.values() for v in d.values()))
    t = time.time()
    gl = CTX["gl_fuse"].run_gl(GL_PKG, items, workdir=os.path.join(OUT, "gl_work"), device="cuda", budget_s=9000.0,
                               site=SITE, log=log)
    log("gl done", round(time.time() - t), sum(v is not None for d in gl.values() for v in d.values()))
    with open(os.path.join(OUT, "iso_scores.json"), "w") as f:
        json.dump({"ice": ice, "gl": gl}, f)
    log("ISO-ICE DONE")
'''


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", default="isomer_top100_frigid61.json")
    ap.add_argument("--tag", default="", help="suffix of dataset / kernel slugs, e.g. 'all'")
    a = ap.parse_args()
    global DS, KD
    sfx = f"-{a.tag}" if a.tag else ""
    DS = ROOT / f"artifacts/kaggle/casmi_isomer_ice{sfx.replace('-', '_')}"
    KD = ROOT / f"artifacts/kaggle/isomer_ice{sfx.replace('-', '_')}_kernel"
    top = json.loads((CACHE / a.top).read_text())
    names = set(top)
    parts = []
    for tag in ("r1l", "r1n", "r1t"):
        t = pd.read_parquet(ROOT / f"artifacts/x1/{tag}_v1/pseudo_comp/test.parquet")
        want = {n.split(":")[1] for n in names if n.startswith(tag + ":")}
        t = t[t.molecule_id.astype(str).isin(want)].copy()
        t["molecule_id"] = tag + ":" + t.molecule_id.astype(str)
        parts.append(t)
    te = pd.concat(parts, ignore_index=True)
    DS.mkdir(parents=True, exist_ok=True)
    te.to_parquet(DS / "iso_test.parquet", index=False)
    (DS / "iso_cands.json").write_text(json.dumps({m: [s for s, _ in v] for m, v in top.items()}))
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title=f"casmi-isomer-ice{sfx}", id=f"kratosyan/casmi-isomer-ice{sfx}",
                                                               licenses=[dict(name="CC0-1.0")]), indent=1))
    src = (REPLAY / "run.py").read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(src) if l.startswith("def env_info("))
    KD.mkdir(parents=True, exist_ok=True)
    (KD / "run.py").write_text("".join(src[:cut]) + MAIN)
    meta = json.loads((REPLAY / "kernel-metadata.json").read_text())
    meta.update(id=f"kratosyan/casmi26-isomer-ice{sfx}", title=f"casmi26-isomer-ice{sfx}", code_file="run.py",
                dataset_sources=["kratosyan/casmi-glr", "kratosyan/casmi-icr", f"kratosyan/casmi-isomer-ice{sfx}"],
                kernel_sources=["kratosyan/casmi-glacier-ckpt", "kratosyan/casmi-iceberg-ckpt", "kratosyan/casmi-sim-wheels"])
    (KD / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(te), "spectra", te.molecule_id.nunique(), "molecules", sum(len(v) for v in top.values()), "cands")


if __name__ == "__main__":
    main()
