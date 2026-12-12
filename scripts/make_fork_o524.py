"""o524a = публичный 0.524 (omerfarukmerey «Rerank only where it helps», 04.12) + наш слой атласа (33k), как на прошлых базах (EXPERIMENTS §213).

  .venv/bin/python scripts/make_fork_o524.py [a|ab|c]     # artifacts/kaggle/fork_o524{a,ab,c}_kernel

Источник: /mnt/raid/ashot/gen/pubnb_1205/om524 (kaggle kernels pull omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps).
Правки (код автора не трогается, кроме указанного):
  1. после ячейки Stage 7 ExtLib (пишет submission_pre_apex_extlib.csv) — ячейка слоя атласа (make_fork_alead.CELL, layer, gap 0.75,
     хранилище kratosyan/casmi-atlas-store-33k) и CELL_PRE (замена лидера атласом не выглядит для страты как смена ExtLib), как в vt509;
  2. ячейка яруса VT (упакованная V66AG 31: lzma + b85 + sha256) — списки с заменой лидера атласом ярусу недоступны (как vt509b, §202);
     вариант ab — ещё и BUDGET_S 6000 -> 10000 (у нас 14000 дало 0.510 -> 0.516 на vt509; здесь после яруса идут оверлей, AN2, ICE+GL);
  3. последней ячейкой: молекулам с заменой лидера атласом — список из submission_pre_overlay.csv (поздние переранжировщики эту
     замену не отменяют; сам снимок — после яруса, т.е. уже с заменой).
  n (EXPERIMENTS §215): = a + 'fill': None в VT_RULE + в последней ячейке лидер атласа ставится первым в снимок до оверлея (между
     атласом и снимком работают aprior / uniq / npx / npf / e180x — они могли сдвинуть замену; у a / ab / c восстанавливается только снимок).
  nu (EXPERIMENTS §216): = n + отмена эффекта UNIQ ячейкой сразу после него (UNIQ работает и пишет снимок, список возвращается к снимку).
  z (EXPERIMENTS §215): контроль — ноутбук автора без изменений под нашим id.
  c (EXPERIMENTS §214, идея по ТРИЗ): = a + «соседи-родители» в свидетельстве яруса. vt_runner: модифицированный косинус консенсусных
     спектров каждой пары молекул теста (один аддукт, [M+H]+ / [M-H]-; vc.ps_modcos), связь при cos >= 0.7 и >= 6 общих пиках; лидер соседа
     (текущий список) становится «родителем» молекулы с весом cos. vt_core.ps_evidence: строке яруса, чей родитель (pool_meta.key) — лидер
     связанного соседа, свидетельство = max(прежнее, w * cos). Как у автора PS — только порядок внутри яруса (gate False).
"""
import base64
import hashlib
import json
import lzma
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_alead as MA  # noqa: E402

KIND = sys.argv[1] if len(sys.argv) > 1 else "a"
assert KIND in ("a", "ab", "c", "n", "nu", "z", "k", "q", "qk", "kf", "s", "sf", "s5")
PUB = ROOT / "artifacts/pubnb_1206"
SRC = next(Path("/mnt/raid/ashot/gen/pubnb_1205/om524").glob("*.ipynb"))
if KIND in ("k", "kf"):     # yunlong v111: та же база 0.524 + TOP_NEIGHBOURS 8 -> 12 в analog_core (публичный LB 0.525)
    SRC = next((PUB / "casmi26-v111-v524-nb12").glob("*.ipynb"))
if KIND in ("q", "qk"):   # ozertuu «6-Paradigm … Fusion» (публичный LB 0.526) на той же базе 0.524
    SRC = next((PUB / "0-524-casmi26-dual-neural-physical-isomer").glob("*.ipynb"))
if KIND in ("s", "sf"):    # sanpier «Neural Rank-1 Swap» (публичный LB 0.531) = ozertuu 0.526 + nb12 + экспорт состояния e160 + ячейка swap (§222)
    SRC = next((ROOT / "artifacts/pubnb_1207b/casmi26-lb-0-531-neural-rank-1-swap").glob("*.ipynb"))
if KIND == "s5":            # cosmorin «0.532 Reproduction» (публичный LB 0.532, 10.12) = sanpier 0.531 + ячейка neon17 (ранги 2–25, KEEP1) (§224)
    SRC = next((ROOT / "artifacts/pubnb_1212/cosmorin").glob("*.ipynb"))
SLUG = f"casmi26-fork-o524{KIND}"
DDIR = ROOT / "artifacts/kaggle" / f"fork_o524{KIND}_kernel"
PACK = re.compile(r"_v66ag_b64\.b85decode\('([^']*)'\)\)\nassert _v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")

CELL_END = r'''# ── kratosyan (EXPERIMENTS §213, §215): lists whose leader the atlas layer swapped keep the pre-overlay list (§215: atlas leader first) ──
FORCE_LEAD = __FORCE__
try:
    import os as _oe, pandas as _pde
    _w = '/kaggle/working'
    _p0, _p1, _ps = (_oe.path.join(_w, n) for n in ('submission_pre_alead.csv', 'alead/submission_alead.csv', 'submission_pre_overlay.csv'))
    if (PIPELINE_DONE or IS_RERUN) and all(_oe.path.exists(p) for p in (_p0, _p1, _ps)):
        _o = dict(_pde.read_csv(_p0, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _sw = {str(m): x.split(';')[0] for m, x in _pde.read_csv(_p1, dtype=str, keep_default_na=False).iloc[:, :2].values if _o.get(m, x).split(';')[0] != x.split(';')[0]}
        _snap = dict(_pde.read_csv(_ps, dtype=str, keep_default_na=False).iloc[:, :2].values)
        _sub = _pde.read_csv(_oe.path.join(_w, 'submission.csv'), dtype=str, keep_default_na=False)
        def _fix(m, x):
            m = str(m)
            if m not in _sw:
                return x
            if not FORCE_LEAD:
                return _snap.get(m) or x
            _l = [s for s in (_snap.get(m) or x).split(';') if s]     # later layers (aprior, npx, e180x...) may have moved the atlas leader
            return ';'.join(([_sw[m]] + [s for s in _l if s != _sw[m]])[:25])
        _new = [_fix(m, x) for m, x in zip(_sub.molecule_id, _sub.smiles)]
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


CELL_UNDO_UNIQ = r'''# ── kratosyan (EXPERIMENTS §216): UNIQ effect undone (pseudo-tests: 18 leader changes, 5 right leaders lost, 1 found; author LB 0.495 -> 0.495) ──
try:
    import os as _ou, json as _oj, shutil as _osh
    _w = str(ROOT); _pu = _ou.path.join(_w, 'submission_pre_uniq.csv'); _sb = _ou.path.join(_w, 'submission.csv')
    _st = (_oj.load(open(_ou.path.join(_w, 'uniq_audit.json'))) if _ou.path.exists(_ou.path.join(_w, 'uniq_audit.json')) else {}).get('status')
    if _ou.path.exists(_pu) and _ou.path.exists(_sb) and _st == 'applied':
        _a, _b = open(_pu, 'rb').read(), open(_sb, 'rb').read()
        _osh.copyfile(_pu, _sb + '.unuq'); _ou.replace(_sb + '.unuq', _sb)
        print(f'UNIQ UNDO: submission restored from submission_pre_uniq.csv (changed {_a != _b})', flush=True)
    else:
        print(f'UNIQ UNDO: nothing to do (status {_st})', flush=True)
except Exception as _e:
    print('UNIQ UNDO failed -> submission kept:', repr(_e), flush=True)
'''


STORE_FULL = "kratosyan/casmi-atlas-store-full"   # build_atlas_store_full.py: 33k ∪ fz_plus ∪ fz_dav, 2 374 106 ключей [M+H]+ (§220)
CELL_PASS2 = r'''# ── kratosyan (EXPERIMENTS §220): second atlas pass on the full store (2.37 M keys), strict gap 2.0, only lists the 33k pass left alone ──
AL2_GAP = 2.0
try:
    _p0 = str(ROOT / 'submission_pre_alead.csv')
    _h2 = sorted(_gal.glob('/kaggle/input/**/atlas_store_full.npz', recursive=True), key=len)
    if (PIPELINE_DONE or IS_RERUN) and _oal.path.exists(_p0) and _h2:
        _sub_p, _out2 = str(ROOT / 'submission.csv'), AL_DIR + '/submission_alead2.csv'
        _pre_p, _ev_p = str(ROOT / 'submission_pre_apex_extlib.csv'), str(ROOT / 'frozen_candidate_evidence.parquet')
        _left = 8.7 * 3600 - (_tal.time() - NB_T0)
        if _left < 900:
            raise RuntimeError('no time left for pass 2')
        _r2 = _spal.run([_sal.executable, AL_DIR + '/alead_run.py', 'apply', AL_DIR, _sub_p, _pre_p if _oal.path.exists(_pre_p) else '-',
                         _ev_p if _oal.path.exists(_ev_p) else '-', str(COMP / 'test.parquet'), _h2[0], _out2, 'layer', str(AL2_GAP)],
                        capture_output=True, text=True, timeout=min(2400, _left - 300), env=_AL_ENV)
        print(_r2.stdout[-2000:], _r2.stderr[-1500:], flush=True)
        if _r2.returncode != 0 or not _oal.path.exists(_out2):
            raise RuntimeError('pass 2 runner failed')
        _b0 = pd.read_csv(_p0, dtype=str, keep_default_na=False)
        _c1 = pd.read_csv(_sub_p, dtype=str, keep_default_na=False)
        _n2 = pd.read_csv(_out2, dtype=str, keep_default_na=False)
        assert _b0.molecule_id.tolist() == _c1.molecule_id.tolist() == _n2.molecule_id.tolist()
        assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(_c1.smiles, _n2.smiles))
        _sw1 = {m for m, a, b in zip(_b0.molecule_id, _b0.smiles, _c1.smiles) if a.split(';')[0] != b.split(';')[0]}
        _fin = [a if m in _sw1 else b for m, a, b in zip(_c1.molecule_id, _c1.smiles, _n2.smiles)]
        _n_new = sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(_c1.smiles, _fin))
        _c1['smiles'] = _fin
        assert _c1.smiles.str.split(';').map(len).between(1, 25).all()
        _c1.to_csv(_sub_p + '.al2.tmp', index=False); _oal.replace(_sub_p + '.al2.tmp', _sub_p)
        _c1.to_csv(AL_DIR + '/submission_alead.csv', index=False)      # later cells read the swaps from this file
        print('ALEAD2 APPLIED: pass-1 swaps', len(_sw1), 'new leader swaps', _n_new, flush=True)
    else:
        print('ALEAD2 skipped:', 'store' if not _h2 else 'pass 1 snapshot missing / commit', flush=True)
        assert IS_RERUN or not PIPELINE_DONE, 'ALEAD2: full store or pass-1 snapshot missing in the commit'   # review 08.12: fail loudly in the commit
except Exception as _e:
    print('ALEAD2 failed -> pass-1 result kept:', repr(_e), flush=True)
    if not IS_RERUN:
        raise                                   # commit: a broken pass 2 must stop the run; the scoring rerun keeps pass 1
'''

NBP_RUNNER = """            if PS.get('nbp'):                    # kratosyan (EXPERIMENTS 214): leaders of spectrally linked test neighbours as parents
                _t2 = time.time(); _nc = dict(PS['nbp']); _cut = float(_nc.get('cos', 0.7)); _mm = int(_nc.get('minm', 6))
                from casmi import chem as _ch
                _mids = list(PSQ)
                _lk = {}
                for _m in _mids:
                    _l = TOWER.get(str(_m)) or []
                    try:
                        _lk[_m] = _ch.score_key(_l[0]) if _l else None
                    except Exception:
                        _lk[_m] = None
                _nbp = {}; _ne = 0
                for _i, _a in enumerate(_mids):
                    for _b in _mids[_i + 1:]:
                        _best = 0.0
                        for _ad, _qa in PSQ[_a].items():
                            _qb = PSQ[_b].get(_ad)
                            if _qb is None or isinstance(_qa, str) or isinstance(_qb, str):
                                continue
                            _sc, _n = vc.ps_modcos(_qa, _qb)
                            if _n >= _mm and _sc > _best:
                                _best = _sc
                        if _best >= _cut:
                            _ne += 1
                            for _x, _y in ((_a, _b), (_b, _a)):
                                _k = _lk.get(_y)
                                if _k and _k != _lk.get(_x):
                                    _d = _nbp.setdefault(_x, {}); _d[_k] = max(_d.get(_k, 0.0), float(_best))
                _keys = {k for d in _nbp.values() for k in d}
                _pm2 = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'key'])
                _pm2 = _pm2[_pm2.key.isin(_keys)]
                vc._PS['nbp'] = _nbp; vc._PS['pkall'] = {int(p): k for p, k in zip(_pm2.pid.values, _pm2.key.values)}; vc._PS['w_nb'] = float(_nc.get('w', 1.0))
                for _m in _nbp:
                    PSQ[_m]['__mid__'] = _m      # the task tuples hold the same dicts: ps_evidence sees which molecule it scores
                print(f'neighbour parents: {len(_mids)} molecules, {_ne} links (cos >= {_cut}, >= {_mm} peaks), {len(_nbp)} molecules with a neighbour leader, '
                      f'{len(_keys)} leader keys, {len(vc._PS["pkall"])} pool rows, {time.time()-_t2:.0f}s', flush=True)
                if MAXM:
                    print('neighbour parents smoke: ok', flush=True)
"""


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
if KIND == "qk":    # + analog_core из yunlong v111 (TOP_NEIGHBOURS 12): строка с упакованным analog_core.py заменяется целиком
    _L = lambda f: [l for c in json.loads(f.read_text())["cells"] for l in "".join(c["source"]).splitlines(keepends=True)
                    if l.startswith("for _name, (_sha, _payload) in {'analog_core.py'")]
    _base, _k12 = _L(next(Path("/mnt/raid/ashot/gen/pubnb_1205/om524").glob("*.ipynb"))), _L(next((PUB / "casmi26-v111-v524-nb12").glob("*.ipynb")))
    assert len(_base) == 1 and len(_k12) == 1 and _base != _k12
    _hit = 0
    for c in nb["cells"]:
        t = "".join(c["source"])
        if _base[0] in t:
            c["source"] = t.replace(_base[0], _k12[0]); _hit += 1
    assert _hit == 1, _hit
cells = nb["cells"]
CELL_END = CELL_END.replace("__FORCE__", repr(KIND in ("n", "nu")))
srcs = ["".join(c["source"]) for c in cells]
if KIND == "z":                       # control: the author's notebook unchanged, only our private kernel id
    DDIR.mkdir(parents=True, exist_ok=True)
    out = DDIR / f"{SLUG}.ipynb"; out.write_text(SRC.read_text())
    meta = json.loads((SRC.parent / "kernel-metadata.json").read_text())
    meta = {k: v for k, v in meta.items() if k not in ("id_no",)}
    meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=out.name, is_private=True, enable_internet=False)
    (DDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "size", out.stat().st_size, "gpu", meta.get("enable_gpu"))
    sys.exit(0)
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
if KIND in ("n", "nu"):
    c = "'fill': [3, 8], 'cmp1'"
    assert body.count(c) == 1
    body = body.replace(c, "'fill': None, 'cmp1'", 1)   # kratosyan (EXPERIMENTS 215): was [3, 8]
if KIND == "ab":
    c = "VT_CFG = {'BUDGET_S': 6000,"
    assert body.count(c) == 1
    body = body.replace(c, "VT_CFG = {'BUDGET_S': 10000,   # kratosyan (EXPERIMENTS 213): was 6000\n          ", 1)
if KIND == "c":
    import ast
    fm = re.search(r"_VT_FILES = (\{.*?\})\n", body, re.S)
    files = {k: base64.b64decode(v).decode() for k, v in ast.literal_eval(fm.group(1)).items()}
    run, core = files["vt_runner.py"], files["vt_core.py"]
    a1 = "            assert len(_pk) > 0 or not MAXM, 'smoke run: no parent with a library spectrum'\n"
    assert run.count(a1) == 1
    run = run.replace(a1, a1 + NBP_RUNNER, 1)
    a2 = """    e = np.zeros(len(pids)); lib = _PS['lib']; pk = _PS['pk']; minm = int(_PS.get('minm', 4)); cache = {}
    for j, p in enumerate(pids):
        k = pk.get(int(p))
        if k is None:
            continue
        if k not in cache:"""
    assert core.count(a2) == 1
    core = core.replace(a2, """    e = np.zeros(len(pids)); lib = _PS['lib']; pk = _PS['pk']; minm = int(_PS.get('minm', 4)); cache = {}
    nb = (_PS.get('nbp') or {}).get(q.get('__mid__')) or {}; pka = _PS.get('pkall') or {}; wnb = float(_PS.get('w_nb', 1.0))   # kratosyan (EXPERIMENTS 214)
    for j, p in enumerate(pids):
        if nb:
            k2 = pka.get(int(p))
            if k2 is not None and k2 in nb:
                e[j] = wnb * nb[k2]
        k = pk.get(int(p))
        if k is None:
            continue
        if k not in cache:""", 1)
    a3 = "        e[j] = cache[k]\n    return e"
    assert core.count(a3) == 1
    core = core.replace(a3, "        e[j] = max(e[j], cache[k])\n    return e", 1)
    compile(run, "run", "exec"); compile(core, "core", "exec")
    files["vt_runner.py"], files["vt_core.py"] = run, core
    enc = {k: base64.b64encode(v.encode()).decode() for k, v in files.items()}
    body = body[:fm.start(1)] + repr(enc) + body[fm.end(1):]
    c = "'PS': {'w': 1.0, 'minm': 4, 'gate': False}"
    assert body.count(c) == 1
    body = body.replace(c, "'PS': {'w': 1.0, 'minm': 4, 'gate': False, 'nbp': {'cos': 0.7, 'minm': 6, 'w': 1.0}}", 1)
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
if KIND in ("kf", "sf"):    # sf = o524s + второй проход по полному хранилищу (§220)
    compile(CELL_PASS2, "cell", "exec")
    cells.insert(ext_i[0] + 2, mk(CELL_PASS2))
    cells.insert(ext_i[0] + 3, mk(MA.CELL_PRE))
else:
    cells.insert(ext_i[0] + 2, mk(MA.CELL_PRE))
# nu: отмена эффекта UNIQ сразу после его ячейки (снимок submission_pre_uniq.csv остаётся — на него опираются STRAT и ярус)
if KIND == "nu":
    uq = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# Upstream V66AG code cell")
          and "_v66ag_b64.b85decode" in "".join(c["source"]) and "def uniq_run" in unpack("".join(c["source"]))[0]]
    assert len(uq) == 1, uq
    compile(CELL_UNDO_UNIQ, "cell", "exec")
    cells.insert(uq[0] + 1, mk(CELL_UNDO_UNIQ))
# 3. в самом конце
cells.append(mk(CELL_END))
if KIND == "s5":            # ревью 12.12: у neon17 проверка времени только на старте — стартовать не позже 8.35 ч (у автора 8.75; у нас ещё слой атласа);
    _nh = [c for c in cells if c["cell_type"] == "code" and "NEON17_END_HOURS = 8.75\n" in "".join(c["source"])]   # markdown автора — про его ноутбук
    assert len(_nh) == 1, len(_nh)
    _nh[0]["source"] = "".join(_nh[0]["source"]).replace("NEON17_END_HOURS = 8.75\n", "NEON17_END_HOURS = 8.35   # kratosyan: was 8.75 (our atlas layer adds time)\n", 1)
    nb["cells"] = cells = [c for c in cells if c["cell_type"] == "code"]

DDIR.mkdir(parents=True, exist_ok=True)
out = DDIR / f"{SLUG}.ipynb"
if len(json.dumps(nb, ensure_ascii=False, indent=1).encode()) > 1_040_000:
    nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
assert out.stat().st_size < 1_048_576, out.stat().st_size
meta = json.loads((SRC.parent / "kernel-metadata.json").read_text())
meta = {k: v for k, v in meta.items() if k not in ("id_no",)}
meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=out.name, is_private=True, enable_internet=False,
            dataset_sources=meta["dataset_sources"] + [MA.STORE_33K] + ([STORE_FULL] if KIND in ("kf", "sf") else []))
if os.environ.get("ANY_GPU"):                 # очередь T4 забита: без machine_shape Kaggle берёт свободный GPU (T4×2 / P100)
    meta.pop("machine_shape", None)
(DDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "gpu", meta.get("enable_gpu"), meta.get("machine_shape"), meta.get("docker_image", "")[-12:])
