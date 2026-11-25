"""vt509c = vt509b с блоком `fill` на местах 8–15 вместо 3–10 (EXPERIMENTS §203, vt_rules.py).   .venv/bin/python scripts/make_fork_vt509c.py"""
import json
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509b_kernel", K / "fork_ml492_vt509c_kernel"
B.mkdir(exist_ok=True)
nb = json.loads(next(A.glob("*.ipynb")).read_text())
c = [x for x in nb["cells"] if "VT_RULE =" in "".join(x["source"])]
assert len(c) == 1
s = "".join(c[0]["source"])
assert s.count("'fill': [3, 8]") == 1
s = s.replace("'fill': [3, 8]", "'fill': [8, 8]")
compile(s, "cell", "exec")
c[0]["source"] = s
name = "casmi26-fork-ml492-vt509c"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
