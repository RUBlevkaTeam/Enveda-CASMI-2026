"""vt509g = vt509f + свидетельство спектра родителя в ярусе VT (ishankarnick, «CASMI26 | LB 0.512 | Parent-Spectrum Evidence», EXPERIMENTS §212).

  .venv/bin/python scripts/make_fork_vt509g.py     # artifacts/kaggle/fork_ml492_vt509g_kernel

Источник: kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence v1 (публичный, 0.512 на странице; та же линия kmax 1 + v80,
что у нас). Переносится только ячейка яруса, по частям, поверх нашей (LOUD, бюджет 14000 с, сохранение замен атласа, абсолютный путь v80):
  * _VT_FILES — vt_core.py / vt_runner.py автора 0.512 (ps_consensus, ps_modcos, ps_evidence; один проход по train.parquet за спектрами
    родителей; свидетельство только упорядочивает кандидатов яруса, gate False — в сравнение с ответом пайплайна не входит);
  * блок `if cfg.get('PS')` в _vt_overlay (путь vt_pid.npy и train.parquet);
  * VT_CFG['PS'] = {'w': 1.0, 'minm': 4, 'gate': False}, как у автора;
  * датасет ishankarnick/casmi26-vtpid (родитель каждой строки яруса).
Источник ноутбука: /mnt/raid/ashot/gen/pubnb_1130/ish512 (kaggle kernels pull).
"""
import json
import re
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509f_kernel", K / "fork_ml492_vt509g_kernel"
SRC = Path("/mnt/raid/ashot/gen/pubnb_1130/ish512/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
FILES_RE = re.compile(r"_VT_FILES = \{.*?\}\n", re.S)


def vt_cell(cells):
    hit = [c for c in cells if "VT_RULE = {" in "".join(c["source"])]
    assert len(hit) == 1
    return hit[0]


src = "".join(vt_cell(json.loads(SRC.read_text())["cells"])["source"])
new_files = FILES_RE.search(src).group(0)
ps_block = src[src.index("    if cfg.get('PS'):"):src.index("    if cfg.get('EXTRA'):")]
assert ps_block.count("\n") == 3, ps_block

nb = json.loads(next(A.glob("*.ipynb")).read_text())
cell = vt_cell(nb["cells"])
s = "".join(cell["source"])
assert len(FILES_RE.findall(s)) == 1
s = FILES_RE.sub(lambda m: new_files, s)
a = "'LP': 'vt_lp_e1.npy'}"
assert s.count(a) == 1
s = s.replace(a, "'LP': 'vt_lp_e1.npy', 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}   # kratosyan (EXPERIMENTS 212): ishankarnick 0.512 parent-spectrum evidence")
a = "    if cfg.get('EXTRA'):"
assert s.count(a) == 1 and "cfg.get('PS')" not in s
s = s.replace(a, ps_block + a)
compile(s, "cell", "exec")
cell["source"] = s
name = "casmi26-fork-ml492-vt509g"
B.mkdir(exist_ok=True)
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
if "ishankarnick/casmi26-vtpid" not in m["dataset_sources"]:
    m["dataset_sources"].append("ishankarnick/casmi26-vtpid")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
print(B, [f.name for f in B.iterdir()])
