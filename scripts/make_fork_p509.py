"""p509b = pablodiegoo V30/v31 (страница 0.509: его база 0.506 + ярус ishankarnick) + наш атлас + ячейка яруса из vt509b (EXPERIMENTS §203).

  .venv/bin/python scripts/make_fork_p509.py     # artifacts/kaggle/fork_ml492_p509b_kernel

Отличия от его ноутбука: после ExtLib — слой атласа (33 тыс., отрыв 0.75) и CELL_PRE; его ячейка яруса (тот же ярус, переписанный, бюджет 6000 с) заменена
ячейкой vt509b (LOUD, бюджет 14000 с, замены атласа ярусу недоступны); выброшены тексты и рисунки (ячейки ≥ 40), вход nakhun/casmi26-extlib2 (у него выключен).
"""
import json
from pathlib import Path

import make_fork_alead as M

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts/pubnb_1125/pablodiegoo_enveda-casmi26-starter-notebook"
B = ROOT / "artifacts/kaggle/fork_ml492_p509b_kernel"
code = lambda s: dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(keepends=True))  # noqa: E731

cells = [c for c in json.loads(next(SRC.glob("*.ipynb")).read_text())["cells"] if c["cell_type"] == "code"]
S = ["".join(c["source"]) for c in cells]
ext = [i for i, s in enumerate(S) if s.startswith("# ── Stage 7: Dual-Band External Spectral Library")]
vt = [i for i, s in enumerate(S) if s.startswith("# ── Stage 8e: Virtual Natural-Product Tier")]
assert len(ext) == len(vt) == 1 and ext[0] < vt[0]
t = ["".join(c["source"]) for c in json.loads(next((ROOT / "artifacts/kaggle/fork_ml492_vt509b_kernel").glob("*.ipynb")).read_text())["cells"]]
tier = [s for s in t if "VT_RULE =" in s]
assert len(tier) == 1 and "'LOUD': True" in tier[0] and "_al_sw" in tier[0]
src = {"isdb.py": (ROOT / "src/casmi/isdb.py").read_text(), "alead.py": (ROOT / "src/casmi/alead.py").read_text()}
al = M.CELL.replace("__MODE__", repr("layer")).replace("__GAP2__", repr(0.75)).replace("__SRC__", repr(src)).replace(
    "__RUNNER__", repr((ROOT / "scripts/kaggle_alead_runner.py").read_text()))
out = S[:ext[0] + 1] + [al, M.CELL_PRE] + S[ext[0] + 1:vt[0]] + [tier[0]]
for s in out:
    compile(s, "cell", "exec")
nb = json.loads(next(SRC.glob("*.ipynb")).read_text())
nb["cells"] = [code(s) for s in out]
B.mkdir(exist_ok=True)
name = "casmi26-fork-ml492-p509b"
f = B / f"{name}.ipynb"
f.write_text(json.dumps(nb, ensure_ascii=False))
m = json.loads((SRC / "kernel-metadata.json").read_text())
m.pop("id_no", None)
m.update(id=f"kratosyan/{name}", title=name, code_file=f.name, is_private=True, enable_internet=False, keywords=["chemistry"],
         dataset_sources=[d for d in m["dataset_sources"] if d != "nakhun/casmi26-extlib2"] + [M.STORE_33K])
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
print(f, f.stat().st_size, "cells", len(out), m["dataset_sources"])
assert f.stat().st_size < 1_048_576
