"""vt509b = vt509a, но ярус не может отказать молча (EXPERIMENTS §202).

  .venv/bin/python scripts/make_fork_vt509b.py     # artifacts/kaggle/fork_ml492_vt509b_kernel

Отличия от vt509a: LOUD (сбой яруса в скрытом прогоне = ошибка сабмита), бюджет яруса 6000 → 14000 с (охрана сессии автора 8.75 ч остаётся),
списки с заменой лидера атласом ярус не трогает.
"""
import json
import shutil
from pathlib import Path

K = Path(__file__).resolve().parents[1] / "artifacts/kaggle"
A, B = K / "fork_ml492_vt509a_kernel", K / "fork_ml492_vt509b_kernel"

SW = """    _al_sw = set()                             # kratosyan (EXPERIMENTS 202): lists whose leader the atlas layer swapped are left to it
    _p0, _p1 = os.path.join(work, 'submission_pre_alead.csv'), os.path.join(work, 'alead', 'submission_alead.csv')
    if os.path.exists(_p0) and os.path.exists(_p1):
        _o = dict(pd.read_csv(_p0, dtype=str, keep_default_na=False).values)
        _al_sw = {str(m) for m, x in pd.read_csv(_p1, dtype=str, keep_default_na=False)[['molecule_id', 'smiles']].values if _o.get(m, x).split(';')[0] != x.split(';')[0]}
    print(f'[vt] atlas swaps kept from the tier: {len(_al_sw)}', flush=True)
    _probe = """
EDITS = [("VT_CFG = {'BUDGET_S': 6000,", "VT_CFG = {'LOUD': True, 'BUDGET_S': 14000,"), ("    _probe = ", SW),
         ("        if strat is not None and str(mid) not in strat:", "        if str(mid) in _al_sw or (strat is not None and str(mid) not in strat):")]

B.mkdir(exist_ok=True)
nb = json.loads(next(A.glob("*.ipynb")).read_text())
cells = [c for c in nb["cells"] if "VT_RULE =" in "".join(c["source"])]
assert len(cells) == 1
s = "".join(cells[0]["source"])
for a, b in EDITS:
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
compile(s, "cell", "exec")
cells[0]["source"] = s
name = "casmi26-fork-ml492-vt509b"
(B / f"{name}.ipynb").write_text(json.dumps(nb))
m = json.loads((A / "kernel-metadata.json").read_text())
m.update(id=f"kratosyan/{name}", title=name, code_file=f"{name}.ipynb")
assert m["is_private"] is True
(B / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
for f in A.iterdir():
    if f.suffix not in (".ipynb", ".json") and f.is_file():
        shutil.copy(f, B / f.name)
print(B, [f.name for f in B.iterdir()])
