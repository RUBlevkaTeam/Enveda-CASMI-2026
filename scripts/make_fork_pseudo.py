"""The fork (zz3t3rn41 v2, 0.487) on our pseudotests instead of the hidden test (EXPERIMENTS §95; user decision 13.11).

  python scripts/make_fork_pseudo.py        # dataset kratosyan/casmi-fork-pseudo + kernel casmi26-fork-pseudo

Dataset: fpz_test.parquet (R1t + R1l + R1n spectra, competition columns, molecule_id '<set>_<id>') and fpz_sample.csv; unique
names, so no lookup of the fork or of its datasets can pick them up by accident. Kernel: the fork notebook with
  1) a first cell that builds /kaggle/working/pcomp (train.parquet -> the competition's, test.parquet and sample_submission.csv ->
     ours) and sets CASMI_COMP_DIR / CASMI_TEST_PATH / CASMI_SAMPLE_PATH;
  2) the outer COMP = that folder;
  3) the frozen 0.465 pipeline with one line changed: COMP = CASMI_COMP_DIR or dirname(find('test.parquet')); its own
     locate_data_dir already reads CASMI_TEST_PATH / CASMI_SAMPLE_PATH. FROZEN_B64 and FROZEN_SHA256 are rewritten together.
Our test signature differs from the visible one, so the fork runs as in the scoring rerun. Output: submission.csv (the fork's
final lists for our molecules) plus its intermediate files; labels stay local.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/kaggle/fork_zz3v2_kernel"
DS = ROOT / "artifacts/kaggle/casmi_fork_pseudo"
KD = ROOT / "artifacts/kaggle/fork_pseudo_kernel"
SLUG = "casmi26-fork-pseudo"

FIRST = '''# FORK-PSEUDO (kratosyan, EXPERIMENTS §95): run this notebook on our labelled pseudotests instead of the hidden test.
import os as _o, glob as _g
_src = sorted(_g.glob('/kaggle/input/**/fpz_test.parquet', recursive=True), key=len)[0]
_smp = sorted(_g.glob('/kaggle/input/**/fpz_sample.csv', recursive=True), key=len)[0]
_trn = [p for p in sorted(_g.glob('/kaggle/input/**/train.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()][0]
_PC = '/kaggle/working/pcomp'
_o.makedirs(_PC, exist_ok=True)
for _dst, _from in (('train.parquet', _trn), ('test.parquet', _src), ('sample_submission.csv', _smp)):
    if not _o.path.lexists(_o.path.join(_PC, _dst)):
        _o.symlink(_from, _o.path.join(_PC, _dst))
_o.environ.update(CASMI_COMP_DIR=_PC, CASMI_TEST_PATH=_PC + '/test.parquet', CASMI_SAMPLE_PATH=_PC + '/sample_submission.csv')
print('FORK-PSEUDO comp', _PC, _src, _trn, flush=True)
'''


def main() -> None:
    parts = []
    answers = {"r1t": "pseudo_e180", "r1l": "pseudo_light", "r1n": "pseudo"}
    for tag in ("r1t", "r1l", "r1n"):
        t = pd.read_parquet(ROOT / f"artifacts/x1/{tag}_v1/pseudo_comp/test.parquet")
        a = pd.read_csv(ROOT / f"artifacts/{answers[tag]}/answers.csv")
        ok = set(a.molecule_id[a.metric_key.apply(lambda v: isinstance(v, str) and len(v) == 14)].astype(str))
        drop = sorted(set(t.molecule_id.astype(str)) - ok)   # v3: molecules without an answer (r1n p_da39a3 = sha1 of ''): Engine 2 skips them
        if drop:
            print(tag, "dropped without answer:", drop)
        t = t[t.molecule_id.astype(str).isin(ok)]
        t["molecule_id"] = tag + "_" + t.molecule_id.astype(str)
        t["spectrum_id"] = tag + "_" + t.spectrum_id.astype(str)
        parts.append(t)
    te = pd.concat(parts, ignore_index=True)
    DS.mkdir(parents=True, exist_ok=True)
    te.to_parquet(DS / "fpz_test.parquet", index=False)
    pd.DataFrame({"molecule_id": sorted(te.molecule_id.unique()), "smiles": "C"}).to_csv(DS / "fpz_sample.csv", index=False)
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-fork-pseudo", id="kratosyan/casmi-fork-pseudo",
                                                               licenses=[dict(name="other")])))
    nbf = next(BASE.glob("*.ipynb"))
    nb = json.loads(nbf.read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    src_all = ["".join(c["source"]) for c in nb["cells"]]
    # outer COMP
    hit = [i for i, s in enumerate(src_all) if "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26" in s]
    assert len(hit) == 1, hit
    s = src_all[hit[0]]
    m = re.search(r"COMP = next\(\(p for p in \(.*?\), None\)\n", s, re.S)
    assert m, "outer COMP not found"
    s = s.replace(m.group(0), "COMP = Path(os.environ['CASMI_COMP_DIR'])   # FORK-PSEUDO: our pseudotest folder\n")
    nb["cells"][hit[0]]["source"] = s.splitlines(keepends=True)
    # frozen pipeline
    hit = [i for i, s in enumerate(src_all) if "FROZEN_B64 = '" in s]
    assert len(hit) == 1
    s = "".join(nb["cells"][hit[0]]["source"])
    b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", s).group(1)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", s).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == old_sha
    fz = json.loads(raw)
    n = 0
    guard = "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
    g = 0
    for c in fz["cells"]:
        t = "".join(c["source"])
        if guard in t:              # the E004 preflight accepts only the competition folder -> also ours
            t = t.replace(guard, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}', "
                                 "os.path.realpath(os.environ.get('CASMI_COMP_DIR', '/nonexistent'))}")
            c["source"] = t.splitlines(keepends=True)
            g += 1
    assert g == 1, g
    for c in fz["cells"]:
        t = "".join(c["source"])
        if "COMP = os.path.dirname(find('test.parquet'))" in t:
            t = t.replace("COMP = os.path.dirname(find('test.parquet'))",
                          "COMP = os.environ.get('CASMI_COMP_DIR') or os.path.dirname(find('test.parquet'))")
            c["source"] = t.splitlines(keepends=True)
            n += 1
    assert n == 1, n
    new_raw = json.dumps(fz, ensure_ascii=False).encode()
    new_sha = hashlib.sha256(new_raw).hexdigest()
    s = s.replace(b64, base64.b64encode(new_raw).decode()).replace(old_sha, new_sha)
    nb["cells"][hit[0]]["source"] = s.splitlines(keepends=True)
    # external-library overlay: it looks for test.parquet itself (competition first) -> our test first
    old_xl = "test_paths = sorted(glob.glob(inp + '/**/test.parquet', recursive=True),"
    hit = [i for i, c in enumerate(nb["cells"]) if old_xl in "".join(c["source"])]
    assert len(hit) == 1, hit
    t = "".join(nb["cells"][hit[0]]["source"])
    t = t.replace(old_xl, "test_paths = ([os.environ['CASMI_TEST_PATH']] if os.environ.get('CASMI_TEST_PATH') else []) + sorted(glob.glob(inp + '/**/test.parquet', recursive=True),")
    nb["cells"][hit[0]]["source"] = t.splitlines(keepends=True)
    nb["cells"].insert(0, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=FIRST.splitlines(keepends=True)))
    meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True,
                dataset_sources=meta["dataset_sources"] + ["kratosyan/casmi-fork-pseudo"])
    KD.mkdir(parents=True, exist_ok=True)
    (KD / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (KD / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(len(te), "spectra", te.molecule_id.nunique(), "molecules; frozen sha", old_sha[:12], "->", new_sha[:12])


if __name__ == "__main__":
    main()
