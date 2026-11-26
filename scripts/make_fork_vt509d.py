"""vt509d = vt509b без запасной ветки UNIQ по фингерпринтам (EXPERIMENTS §210).

  .venv/bin/python scripts/make_fork_vt509d.py     # artifacts/kaggle/fork_ml492_vt509d_kernel

Полные прогоны баз на псевдотестах (§206, §210): ветка `_UNIQ_FP` (дубли лидера без опорных спектров решает FPNet) сменила 12 лидеров
на R1h + tln и отдала верного лидера чужой молекуле в 5 случаях против 1 обратного (ΔRR −2.0); ветка по опорным спектрам (6 смен) нейтральна.
Единственное отличие от vt509b — `_UNIQ_FP = False`.
"""
import json
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509b_kernel", K / "fork_ml492_vt509d_kernel"
EDITS = [("_UNIQ_FP = True ", "_UNIQ_FP = False  # kratosyan (EXPERIMENTS 210): fingerprint fallback off; was True ")]

B.mkdir(exist_ok=True)
nb = json.loads(next(A.glob("*.ipynb")).read_text())
cells = [c for c in nb["cells"] if "_UNIQ_NOTEBOOK = True" in "".join(c["source"])]
assert len(cells) == 1
s = "".join(cells[0]["source"])
for a, b in EDITS:
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
compile(s, "cell", "exec")
cells[0]["source"] = s
name = "casmi26-fork-ml492-vt509d"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
