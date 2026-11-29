"""vt509f = vt509e + третья нейросеть (v80, popwenman, уже подключена как OURS_BUNDLE) в переранжировании яруса VT, вес 0.15 (EXPERIMENTS §211).

  .venv/bin/python scripts/make_fork_vt509f.py     # artifacts/kaggle/fork_ml492_vt509f_kernel

Публичная линия koushikrudra «v80» (27.11): та же стопка с kmax = 1 и тремя нейросетями в ярусе; модель v80 у нас уже смонтирована
(kernel_sources popwenman/casmi26-scorer-train-v80, «OURS BUNDLE READY» в логе), но ярус берёт только две. Отличия от vt509e — третья запись NEURAL и `_vt_find`, принимающий абсолютный путь (v1 упал: FileNotFoundError /kaggle/working/ours_bundle).
"""
import json
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509e_kernel", K / "fork_ml492_vt509f_kernel"
EDITS = [("['casmi-scorer-x1full/**/final_model.pt', 0.375]], 'W_TF'", "['casmi-scorer-x1full/**/final_model.pt', 0.375], [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]], 'W_TF'"),
         ("def _vt_find(pattern):\n    hits = ", "def _vt_find(pattern):\n    if os.path.isabs(pattern) and os.path.isfile(pattern):   # kratosyan: the v80 bundle lives in /kaggle/working\n        return pattern\n    hits = ")]   # as koushikrudra v80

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
name = "casmi26-fork-ml492-vt509f"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
