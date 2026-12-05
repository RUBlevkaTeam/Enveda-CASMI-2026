"""vt509h = vt509e без блока fill в ярусе VT (EXPERIMENTS §215): одна вставка по счёту, остальные кандидаты яруса не вставляются.

  .venv/bin/python scripts/make_fork_vt509h.py     # artifacts/kaggle/fork_ml492_vt509h_kernel

Пересчёт слияния на псевдотестах (kmax = 1, fill [3, 8] против None): +2.76 / +3.16 / +0.75 RR на h/vt509b, h/p509b, tln/p509b
(лучше 31 / 32 / 6, хуже 2 / 2 / 0), лидеры не меняются. Единственное отличие от vt509e — 'fill': None в VT_RULE (vt_core.merge: rule.get('fill')).
"""
import json
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509e_kernel", K / "fork_ml492_vt509h_kernel"
EDITS = [("'fill': [3, 8], 'cmp1'", "'fill': None, 'cmp1'")]   # kratosyan (EXPERIMENTS 215): was [3, 8]

B.mkdir(exist_ok=True)
nb = json.loads(next(A.glob("*.ipynb")).read_text())
cells = [c for c in nb["cells"] if "VT_RULE = {" in "".join(c["source"])]
assert len(cells) == 1
s = "".join(cells[0]["source"])
for a, b in EDITS:
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
compile(s, "cell", "exec")
cells[0]["source"] = s
name = "casmi26-fork-ml492-vt509h"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
