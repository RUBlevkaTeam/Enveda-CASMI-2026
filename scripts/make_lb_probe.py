"""LB probes on A0 (EXPERIMENTS §64): the A0 notebook unchanged plus one last cell that cuts submission.csv.

  python scripts/make_lb_probe.py top1      # one guess per molecule: the first place of A0
  python scripts/make_lb_probe.py top2      # one guess per molecule: the second place of A0

A guess at rank 1 scores RR 1, so the public score of top2 is the share of answers at A0's second place, not half of it.
No fallback on purpose: a failed cut stops the kernel, a full list must never score under a probe's name.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "kaggle" / "e006_a0_kernel"
SRC_SLUG = "casmi26-e006-a0"

CELL = '''# LB-PROBE (kratosyan, EXPERIMENTS §64): one guess per molecule, MODE = {mode!r}; every cell above is A0 unchanged.
import shutil as _shq
_shq.copyfile('submission.csv', 'submission_full.csv')
_full = pd.read_csv('submission_full.csv')
def _keyq(s):
    try:
        return chem.score_key(s) or s
    except Exception:
        return s
_st = dict(mode={mode!r}, rows=0, no_guess=0)
_rows = []
for m, s in zip(_full.molecule_id, _full.smiles):
    _st['rows'] += 1
    toks = [t for t in str(s).split(';') if t and t != 'CCO']
    if {mode!r} == 'top1':
        pick = toks[:1]
    else:
        pick = [t for t in toks[1:] if _keyq(t) != _keyq(toks[0])][:1]
    _st['no_guess'] += not pick
    _rows.append((m, pick[0] if pick else 'CCO'))
_fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
_samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
assert len(_fs) == len(_full) == len(_samp) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
assert set(_fs.molecule_id.astype(str)) == set(_samp.molecule_id.astype(str))
_fs.to_csv('submission.csv', index=False)
open('lb_probe.json', 'w').write(json.dumps(_st))
print('LB-PROBE APPLIED:', json.dumps(_st), flush=True)
'''


def build(mode: str) -> Path:
    slug = f"casmi26-e006-a0{mode}"
    out = ROOT / "artifacts" / "kaggle" / f"e006_a0{mode}_kernel"
    nb = json.loads((SRC / f"{SRC_SLUG}.ipynb").read_text())
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[],
                            source=CELL.format(mode=mode).splitlines(keepends=True)))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb")
    out.mkdir(exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("top1", "top2"))
    print(build(ap.parse_args().mode))
