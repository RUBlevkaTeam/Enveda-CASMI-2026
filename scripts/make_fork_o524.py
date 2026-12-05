"""o524a = публичный 0.524 (omerfarukmerey «Rerank only where it helps», 04.12) + наш слой атласа (33k), как на прошлых базах (EXPERIMENTS §213).

  .venv/bin/python scripts/make_fork_o524.py [a|ab]     # artifacts/kaggle/fork_o524{a,ab}_kernel

Источник: /mnt/raid/ashot/gen/pubnb_1205/om524 (kaggle kernels pull omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps).
Правки (код автора не трогается, кроме указанного):
  1. после ячейки Stage 7 ExtLib (пишет submission_pre_apex_extlib.csv) — ячейка слоя атласа (make_fork_alead.CELL, layer, gap 0.75,
     хранилище kratosyan/casmi-atlas-store-33k) и CELL_PRE (замена лидера атласом не выглядит для страты как смена ExtLib), как в vt509;
  2. ячейка яруса VT (упакованная V66AG 31: lzma + b85 + sha256) — списки с заменой лидера атласом ярусу недоступны (как vt509b, §202);
     вариант ab — ещё и BUDGET_S 6000 -> 10000 (у нас 14000 дало 0.510 -> 0.516 на vt509; здесь после яруса идут оверлей, AN2, ICE+GL);
  3. последней ячейкой: молекулам с заменой лидера атласом — список из submission_pre_overlay.csv (поздние переранжировщики эту
     замену не отменяют; сам снимок — после яруса, т.е. уже с заменой).
"""
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_alead as MA  # noqa: E402

KIND = sys.argv[1] if len(sys.argv) > 1 else "a"
assert KIND in ("a", "ab")
SRC = next(Path("/mnt/raid/ashot/gen/pubnb_1205/om524").glob("*.ipynb"))
SLUG = f"casmi26-fork-o524{KIND}"
DDIR = ROOT / "artifacts/kaggle" / f"fork_o524{KIND}_kernel"
PACK = re.compile(r"_v66ag_b64\.b85decode\('([^']*)'\)\)\nassert _v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")

CELL_END = r'''# ── kratosyan (EXPERIMENTS §213): lists whose leader the atlas layer swapped keep the pre-overlay list ──
try:
    import os as _oe, pandas as _pde
    _w = '/kaggle/working'
    _p0, _p1, _ps = (_oe.path.join(_w, n) for n in ('submission_pre_alead.csv', 'alead/submission_alead.csv', 'submission_pre_overlay.csv'))
    if (PIPELINE_DONE or IS_RERUN) and all(_oe.path.exists(p) for p in (_p0, _p1, _ps)):
        _o = dict(_pde.read_csv(_p0, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _sw = {str(m) for m, x in _pde.read_csv(_p1, dtype=str, keep_default_na=False).iloc[:, :2].values if _o.get(m, x).split(';')[0] != x.split(';')[0]}
        _snap = dict(_pde.read_csv(_ps, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _sub = _pde.read_csv(_oe.path.join(_w, 'submission.csv'), dtype=str, keep_default_na=False)
        _new = [(_snap[str(m)] if str(m) in _sw and _snap.get(str(m)) else x) for m, x in zip(_sub.molecule_id, _sub.smiles)]
        _n = sum(a != b for a, b in zip(_new, _sub.smiles))
        _sub = _sub.assign(smiles=_new)
        assert all(1 <= len(v.split(';')) <= 25 for v in _sub.smiles)
        _sub.to_csv(_oe.path.join(_w, 'submission.csv.alend'), index=False); _oe.replace(_oe.path.join(_w, 'submission.csv.alend'), _oe.path.join(_w, 'submission.csv'))
        print(f'ALEAD END: atlas swaps {len(_sw)}, lists restored from the pre-overlay snapshot {_n}', flush=True)
    else:
        print('ALEAD END: nothing to do', flush=True)
except Exception as _e:
    print('ALEAD END failed -> submission kept:', repr(_e), flush=True)
'''


def unpack(src):
    m = PACK.search(src)
    assert m, "packed body not found"
    body = lzma.decompress(base64.b85decode(m.group(1)))
    assert hashlib.sha256(body).hexdigest() == m.group(2)
    return body.decode(), m


def repack(src, m, body):
    raw = body.encode()
    enc = base64.b85encode(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)).decode()
    assert "'" not in enc
    new = f"_v66ag_b64.b85decode('{enc}'))\nassert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{hashlib.sha256(raw).hexdigest()}'"
    return src[:m.start()] + new + src[m.end():]


nb = json.loads(SRC.read_text())
cells = nb["cells"]
srcs = ["".join(c["source"]) for c in cells]
# ячейка ExtLib и ячейка яруса — по распакованному содержимому
ext_i, vt_i = [], []
for i, s in enumerate(srcs):
    if cells[i]["cell_type"] == "code" and "_v66ag_b64.b85decode" in s and s.startswith("# Upstream V66AG code cell"):
        body, _ = unpack(s)
        if body.startswith("# ── Stage 7: Dual-Band External Spectral Library Promotion"):
            ext_i.append(i)
        if "VT_RULE = {" in body:
            vt_i.append(i)
assert len(ext_i) == 1 and len(vt_i) == 1 and ext_i[0] < vt_i[0], (ext_i, vt_i)

# 2. ярус: замены атласа не трогать (+ бюджет в варианте ab)
body, m = unpack(srcs[vt_i[0]])
a = "    for mid, x in zip(sub.molecule_id, sub.smiles):\n"
b = "        if strat is not None and str(mid) not in strat:"
assert body.count(a) == 1 and body.count(b) == 1
body = body.replace(a, '''    _al_sw = set()                             # kratosyan (EXPERIMENTS 202, 213): lists whose leader the atlas layer swapped are left to it
    _p0, _p1 = os.path.join(work, 'submission_pre_alead.csv'), os.path.join(work, 'alead', 'submission_alead.csv')
    if os.path.exists(_p0) and os.path.exists(_p1):
        _o = dict(pd.read_csv(_p0, dtype=str, keep_default_na=False).values)
        _al_sw = {str(m) for m, x in pd.read_csv(_p1, dtype=str, keep_default_na=False)[['molecule_id', 'smiles']].values if _o.get(m, x).split(';')[0] != x.split(';')[0]}
    print(f'[vt] atlas swaps kept from the tier: {len(_al_sw)}', flush=True)
''' + a, 1)
body = body.replace(b, "        if str(mid) in _al_sw or (strat is not None and str(mid) not in strat):", 1)
if KIND == "ab":
    c = "VT_CFG = {'BUDGET_S': 6000,"
    assert body.count(c) == 1
    body = body.replace(c, "VT_CFG = {'BUDGET_S': 10000,   # kratosyan (EXPERIMENTS 213): was 6000\n          ", 1)
compile(body, "vt", "exec")
new_vt = repack(srcs[vt_i[0]], m, body)
assert unpack(new_vt)[0] == body
compile(new_vt, "vtcell", "exec")
cells[vt_i[0]]["source"] = new_vt

# 1. слой атласа после ExtLib
src = {"isdb.py": (ROOT / "src/casmi/isdb.py").read_text(), "alead.py": (ROOT / "src/casmi/alead.py").read_text()}
cell = MA.CELL.replace("__MODE__", repr("layer")).replace("__GAP2__", repr(0.75)).replace("__SRC__", repr(src)).replace(
    "__RUNNER__", repr((ROOT / "scripts/kaggle_alead_runner.py").read_text()))
for s in (cell, MA.CELL_PRE, CELL_END):
    compile(s, "cell", "exec")
mk = lambda s: dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(keepends=True))
cells.insert(ext_i[0] + 1, mk(cell))
cells.insert(ext_i[0] + 2, mk(MA.CELL_PRE))
# 3. в самом конце
cells.append(mk(CELL_END))

DDIR.mkdir(parents=True, exist_ok=True)
out = DDIR / f"{SLUG}.ipynb"
if len(json.dumps(nb, ensure_ascii=False, indent=1).encode()) > 1_040_000:
    nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
assert out.stat().st_size < 1_048_576, out.stat().st_size
meta = json.loads((SRC.parent / "kernel-metadata.json").read_text())
meta = {k: v for k, v in meta.items() if k not in ("id_no",)}
meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=out.name, is_private=True, enable_internet=False,
            dataset_sources=meta["dataset_sources"] + [MA.STORE_33K])
(DDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "gpu", meta.get("enable_gpu"), meta.get("machine_shape"), meta.get("docker_image", "")[-12:])
