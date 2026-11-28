"""vt509e = vt509d с kmax = 1 в ярусе VT (EXPERIMENTS §211): одна вставка по счёту на молекулу, остальное — блоком fill.

  .venv/bin/python scripts/make_fork_vt509e.py     # artifacts/kaggle/fork_ml492_vt509e_kernel

Пересчёт слияния яруса на псевдотестах (`scripts/vt_kmax_eval.py`): kmax = 1 против 10 — +0.28 / +0.28 / +0.53 RR на h/vt509b, h/p509b,
tln/p509b, лучше 5 молекул, хуже 0 на каждом наборе. Единственное отличие от vt509d — `'kmax': 1` в VT_RULE.
"""
import json
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509d_kernel", K / "fork_ml492_vt509e_kernel"
EDITS = [("'kmax': 10, 'strat'", "'kmax': 1, 'strat'")]   # kratosyan (EXPERIMENTS 211): as the public kmax1 line; was 10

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
name = "casmi26-fork-ml492-vt509e"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
