"""vt509i = vt509e + «хвост» в ярусе VT (EXPERIMENTS §216): первый новый кандидат яруса остаётся на своём месте, остальные новые кандидаты
блока fill уходят в конец той же двадцатипятки (состав списка и лидер не меняются; приём ТРИЗ «дробление» — блок fill делает две работы:
вернуть пропущенный ответ в список и решить, кто заслуживает высокого места; высокое место остаётся только у первой ставки).

  .venv/bin/python scripts/make_fork_vt509i.py     # artifacts/kaggle/fork_ml492_vt509i_kernel

Пересчёт слияния на псевдотестах (kmax 1; к fill [3, 8]): +2.20 / +2.57 / +0.68 RR на h/vt509b, h/p509b, tln/p509b (ответ выше 26 / 28 / 6,
ниже 1 / 1 / 0); без fill (vt509h) ещё +0.55 / +0.60 / +0.07, но выбрасывает вставки 2…8. Правка: vt_core.merge — флаг rule['tail'] после
блока fill; VT_RULE + 'tail': True.
"""
import ast
import base64
import json
import re
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509e_kernel", K / "fork_ml492_vt509i_kernel"
A1 = """            seen = set(); out = [x for x in out if not (x in seen or seen.add(x))][:25]
        return out"""
B1 = """            seen = set(); out = [x for x in out if not (x in seen or seen.add(x))][:25]
        if rule.get('tail'):                   # kratosyan (EXPERIMENTS 216): the first new candidate keeps its rank, the other new ones go to the end of the 25
            ns = {x for x, _ in new}; nv = [x for x in out if x in ns]
            if len(nv) > 1:
                out = [x for x in out if x not in ns or x == nv[0]] + nv[1:]
        return out"""
R0, R1 = "'fill': [3, 8], 'cmp1': True}", "'fill': [3, 8], 'cmp1': True, 'tail': True}   # kratosyan (EXPERIMENTS 216)"

B.mkdir(exist_ok=True)
nb = json.loads(next(A.glob("*.ipynb")).read_text())
cells = [c for c in nb["cells"] if "VT_RULE = {" in "".join(c["source"])]
assert len(cells) == 1
s = "".join(cells[0]["source"])
fm = re.search(r"_VT_FILES = (\{.*?\})\n", s, re.S)
files = {k: base64.b64decode(v).decode() for k, v in ast.literal_eval(fm.group(1)).items()}
core = files["vt_core.py"]
assert core.count(A1) == 1
files["vt_core.py"] = core.replace(A1, B1)
compile(files["vt_core.py"], "vt_core", "exec")
ns = {}
exec(compile(files["vt_core.py"].split("def merge", 1)[0][:0] + "import numpy as np\n" + "def merge" + files["vt_core.py"].split("def merge", 1)[1].split("\ndef ", 1)[0], "m", "exec"), ns)
d = dict(smiles=["V1", "V2", "V3"], keys=["k1", "k2", "k3"], s=[9.0, 0.0, 0.0], tower_keys=["a", "b", "c", "d"], tower_fz=[1.0, 0.9, 0.0, 0.0], fz_mean=0.0, fz_sd=1.0)
rule = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'fill': [3, 8]}
o_fill, o_tail = ns["merge"](list("ABCD"), d, rule), ns["merge"](list("ABCD"), d, dict(rule, tail=True))
print("fill:", o_fill, "| tail:", o_tail)
assert sorted(o_fill) == sorted(o_tail) and o_tail[0] == o_fill[0] and o_tail[-2:] == ["V2", "V3"]
enc = {k: base64.b64encode(v.encode()).decode() for k, v in files.items()}
s = s[:fm.start(1)] + repr(enc) + s[fm.end(1):]
assert s.count(R0) == 1
s = s.replace(R0, R1)
compile(s, "cell", "exec")
cells[0]["source"] = s
name = "casmi26-fork-ml492-vt509i"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
