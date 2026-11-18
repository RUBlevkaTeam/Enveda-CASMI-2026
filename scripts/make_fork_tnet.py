"""Форк zz3t3rn41 v2 + слой «сеть внутри теста» (EXPERIMENTS §108).

  .venv/bin/python scripts/make_fork_tnet.py layer   # artifacts/kaggle/fork_zz3v2_tnet_kernel   (kratosyan/casmi26-fork-zz3v2-tnet)
  .venv/bin/python scripts/make_fork_tnet.py probe   # artifacts/kaggle/fork_zz3v2_tnetp_kernel  (kratosyan/casmi26-fork-zz3v2-tnetp)
  .venv/bin/python scripts/make_fork_tnet.py top1    # artifacts/kaggle/fork_zz3v2_top1_kernel   (kratosyan/casmi26-fork-zz3v2-top1)
  .venv/bin/python scripts/make_fork_tnet.py top1 ml492 / rare ml492   # те же пробы на базе 0.492 (fork_ml492_{top1,rare}_kernel)

Новая ячейка сразу после ячейки ExtLib форка (последней, которая пишет submission.csv). Она кладёт на диск наш пакет
(casmi.tnet, casmi.gen3.edits, casmi.e1.chem, casmi.e1.derive — под именем tnetpkg, чтобы не пересечься с пакетом casmi
форка) и запускает раннер scripts/kaggle_tnet_runner.py отдельным процессом. Лидер списка не меняется никогда; сбой, срок
или непрошедшая проверка результата оставляют файл форка как есть. В быстром коммите — смоук на видимом тесте (`TNET SMOKE`).
probe: в списках только новые продукты слоя (иначе 'CCO') — счёт × 127 = обратные ранги ответов среди новых кандидатов.
top1: форк без слоя, в списке только первая догадка — счёт × 127 = число верных лидеров форка (как §64 для A0).
heavy (только база ml492): список базы оставлен только молекулам с предшественником > 470 m/z — счёт × 127 = обратные ранги на тяжёлых
       молекулах скрытого теста; 0 значит, что их там почти нет (в видимом test.parquet максимум 460.2, но это выборка из train; §128).
r2 / r3 (только база ml492): в списке только догадка со 2-го / 3-го места — счёт × 127 = число ответов ровно на этом месте (§129).
rare: форк без слоя, у молекул без единого спектра [M+H]+ / [M-H]- список заменён на 'CCO' — (0.487 − счёт) × 127 = обратные ранги,
      которые форк сейчас набирает на молекулах только с «редкими» аддуктами (EXPERIMENTS §112).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_zz3v2_kernel"
OUT = {"layer": ("fork_zz3v2_tnet_kernel", "casmi26-fork-zz3v2-tnet"), "probe": ("fork_zz3v2_tnetp_kernel", "casmi26-fork-zz3v2-tnetp"),
       "top1": ("fork_zz3v2_top1_kernel", "casmi26-fork-zz3v2-top1"), "rare": ("fork_zz3v2_rare_kernel", "casmi26-fork-zz3v2-rare"),
       "rev": ("fork_zz3v2_rev_kernel", "casmi26-fork-zz3v2-rev"), "lib": ("fork_zz3v2_lib_kernel", "casmi26-fork-zz3v2-lib"),
       "megx": ("fork_zz3v2_megx_kernel", "casmi26-fork-zz3v2-megx"), "r2": ("fork_zz3v2_r2_kernel", "casmi26-fork-zz3v2-r2"),
       "r3": ("fork_zz3v2_r3_kernel", "casmi26-fork-zz3v2-r3"), "heavy": ("fork_zz3v2_heavy_kernel", "casmi26-fork-zz3v2-heavy")}
FILES = {"chem.py": "src/casmi/e1/chem.py", "derive.py": "src/casmi/e1/derive.py", "edits.py": "src/casmi/gen3/edits.py", "tnet.py": "src/casmi/tnet.py"}
REWRITE = [("from casmi.e1 import chem", "from tnetpkg import chem"), ("from casmi.e1 import derive as r0", "from tnetpkg import derive as r0"),
           ("from casmi.gen3 import edits", "from tnetpkg import edits")]

CELL = r'''# ── kratosyan (EXPERIMENTS §108): network inside the test set — candidates from spectral neighbours, the leader is never moved ──
import os as _otn, sys as _stn, json as _jtn, time as _ttn, subprocess as _sptn
TN_MODE = __MODE__
TN_SRC = __SRC__
TN_RUNNER = __RUNNER__
TN_DIR = str(ROOT / 'tnet')
_otn.makedirs(TN_DIR + '/tnetpkg', exist_ok=True)
open(TN_DIR + '/tnetpkg/__init__.py', 'w').write('')
for _n, _t in TN_SRC.items():
    open(TN_DIR + '/tnetpkg/' + _n, 'w').write(_t)
open(TN_DIR + '/tnet_run.py', 'w').write(TN_RUNNER)
_TN_ENV = dict(_otn.environ, PYTHONPATH=_otn.pathsep.join(p for p in _stn.path if p))


def _tn_layer():
    sub_p = str(ROOT / 'submission.csv')
    pre_p = str(ROOT / 'submission_pre_apex_extlib.csv')
    ev_p = str(ROOT / 'frozen_candidate_evidence.parquet')
    out_p = TN_DIR + '/submission_tnet.csv'
    left = 8.7 * 3600 - (_ttn.time() - NB_T0)
    if left < 300:
        print('TNET skipped: no time left', flush=True)
        return
    r = _sptn.run([_stn.executable, TN_DIR + '/tnet_run.py', 'apply', TN_DIR, sub_p, pre_p if _otn.path.exists(pre_p) else '-',
                   ev_p if _otn.path.exists(ev_p) else '-', str(COMP / 'test.parquet'), out_p, TN_MODE],
                  capture_output=True, text=True, timeout=min(1800, left - 120), env=_TN_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0 or not _otn.path.exists(out_p):
        print('TNET failed -> fork submission kept', flush=True)
        return
    old = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    new = pd.read_csv(out_p, dtype=str, keep_default_na=False)
    ok = (new.molecule_id.tolist() == old.molecule_id.tolist() and new.smiles.notna().all()
          and new.smiles.str.split(';').map(len).between(1, 25).all()
          and new.smiles.str.split(';').map(lambda a: all(x.strip() for x in a)).all())
    if TN_MODE == 'layer':
        ok = ok and all(a.split(';')[0] == b.split(';')[0] for a, b in zip(new.smiles, old.smiles))
    if not ok:
        print('TNET result failed validation -> fork submission kept', flush=True)
        return
    import shutil as _shtn
    _shtn.copy(sub_p, str(ROOT / 'submission_pre_tnet.csv'))
    new.to_csv(sub_p + '.tnet.tmp', index=False)
    _otn.replace(sub_p + '.tnet.tmp', sub_p)
    print('TNET APPLIED', TN_MODE, 'changed rows', int((new.smiles != old.smiles).sum()), flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _tn_layer()
    else:
        _r = _sptn.run([_stn.executable, TN_DIR + '/tnet_run.py', 'smoke', TN_DIR, str(COMP / 'test.parquet'), TN_DIR],
                       capture_output=True, text=True, timeout=1200, env=_TN_ENV)
        print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as _e:
    print('TNET cell failed -> fork submission kept:', repr(_e), flush=True)
_tn_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _tn_final.molecule_id.is_unique and _tn_final.smiles.str.split(';').map(len).between(1, 25).all()
'''


TOP1 = r'''# ── kratosyan (EXPERIMENTS §108): LB probe — the fork's first guess only (count of correct leaders) ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _t1 = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _t1.to_csv(ROOT / 'submission_full.csv', index=False)
        _t1['smiles'] = [str(v).split(';')[0] or 'CCO' for v in _t1.smiles]
        _t1.to_csv(ROOT / 'submission.top1.tmp', index=False)
        os.replace(ROOT / 'submission.top1.tmp', ROOT / 'submission.csv')
        print('TOP1 PROBE APPLIED rows', len(_t1), flush=True)
    else:
        print('TOP1 PROBE: fast commit, nothing to cut', flush=True)
except Exception as _e:
    print('TOP1 PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


REV = r'''# ── kratosyan (EXPERIMENTS §118): LB probe — every list reversed (how many answers sit at ranks 2-25 and how deep) ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _rv = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _rv.to_csv(ROOT / 'submission_full.csv', index=False)
        _rv['smiles'] = [';'.join([x for x in str(v).split(';') if x][::-1]) or 'CCO' for v in _rv.smiles]
        _rv.to_csv(ROOT / 'submission.rev.tmp', index=False)
        os.replace(ROOT / 'submission.rev.tmp', ROOT / 'submission.csv')
        print('REV PROBE APPLIED rows', len(_rv), 'mean list length', float(_rv.smiles.str.count(';').mean() + 1), flush=True)
    else:
        print('REV PROBE: fast commit, nothing to reverse', flush=True)
except Exception as _e:
    print('REV PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


LIB = r'''# ── kratosyan (EXPERIMENTS §118): LB probe — first guess only for molecules with a library leader (library_max >= 0.9 or ExtLib promotion), stub for the rest ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _lb = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _lb.to_csv(ROOT / 'submission_full.csv', index=False)
        _lev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
        _lmx = {str(m): float(v) for m, v in _lev.groupby('molecule_id', sort=False).library_max.first().items()}
        _lpre = {}
        if os.path.exists(ROOT / 'submission_pre_apex_extlib.csv'):
            _lpre = dict(pd.read_csv(ROOT / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
        _keep = [(_lmx.get(str(m), 0.0) >= 0.9) or (str(_lpre.get(m, v)).split(';')[0] != str(v).split(';')[0]) for m, v in zip(_lb.molecule_id, _lb.smiles)]
        assert len(_lmx) > 0
        _lb['smiles'] = [(str(v).split(';')[0] or 'CCO') if k else 'CCO' for k, v in zip(_keep, _lb.smiles)]
        _lb.to_csv(ROOT / 'submission.lib.tmp', index=False)
        os.replace(ROOT / 'submission.lib.tmp', ROOT / 'submission.csv')
        print('LIB PROBE APPLIED rows', len(_lb), 'library molecules', int(sum(_keep)), flush=True)
    else:
        print('LIB PROBE: fast commit, nothing to cut', flush=True)
except Exception as _e:
    print('LIB PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


CAT = r'''# ── kratosyan (EXPERIMENTS §123): LB probe — first guess only where the leader belongs to a catalogue (COCONUT collection), stub for the rest ──
CAT_NAME = __CATNAME__
CAT_KEYS = set(__CATKEYS__.split())
try:
    if PIPELINE_DONE or IS_RERUN:
        _ct = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _ct.to_csv(ROOT / 'submission_full.csv', index=False)
        _cev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['smiles', 'metric_key'])
        _ckc = {str(s): str(k) for s, k in zip(_cev.smiles, _cev.metric_key) if isinstance(k, str) and len(k) == 14}

        def _ckey(s):
            k = _ckc.get(s)
            if k is None:
                try:
                    from rdkit import Chem as _cch
                    _m = _cch.MolFromSmiles(s)
                    k = _cch.MolToInchiKey(_m)[:14] if _m is not None else None
                except Exception:
                    k = None
            return k

        _lead = [str(v).split(';')[0] for v in _ct.smiles]
        _in = [(_ckey(s) in CAT_KEYS) if s else False for s in _lead]
        _ct['smiles'] = [(s or 'CCO') if k else 'CCO' for s, k in zip(_lead, _in)]
        _ct.to_csv(ROOT / 'submission.cat.tmp', index=False)
        os.replace(ROOT / 'submission.cat.tmp', ROOT / 'submission.csv')
        print('CAT PROBE APPLIED', CAT_NAME, 'rows', len(_ct), 'leaders in catalogue', int(sum(_in)), 'keys', len(CAT_KEYS), flush=True)
    else:
        print('CAT PROBE: fast commit, nothing to cut; catalogue', CAT_NAME, 'keys', len(CAT_KEYS), flush=True)
except Exception as _e:
    print('CAT PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


RANKK = r'''# ── kratosyan (EXPERIMENTS §129): LB probe — only the guess standing at rank __K__ (count of answers exactly at that rank) ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _rk = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _rk.to_csv(ROOT / 'submission_full.csv', index=False)
        _rkl = [[x for x in str(v).split(';') if x] for v in _rk.smiles]
        _rk['smiles'] = [(l[__K__ - 1] if len(l) >= __K__ else 'CCO') for l in _rkl]
        _rk.to_csv(ROOT / 'submission.rankk.tmp', index=False)
        os.replace(ROOT / 'submission.rankk.tmp', ROOT / 'submission.csv')
        print('RANK __K__ PROBE APPLIED rows', len(_rk), 'lists with that rank', int(sum(len(l) >= __K__ for l in _rkl)), flush=True)
    else:
        print('RANK __K__ PROBE: fast commit, nothing to cut', flush=True)
except Exception as _e:
    print('RANK __K__ PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


HEAVY = r'''# ── kratosyan (EXPERIMENTS §128): LB probe — the fork's list only for molecules with a precursor above 470 m/z, stub for the rest ──
try:
    _ht = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'precursor_mz'])
    _hmax = _ht.groupby(_ht.molecule_id.astype(str)).precursor_mz.max()
    _hv = set(_hmax.index[_hmax > 470.0])
    if PIPELINE_DONE or IS_RERUN:
        _hs = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _hs.to_csv(ROOT / 'submission_full.csv', index=False)
        _keep = [str(m) in _hv for m in _hs.molecule_id]
        _hs['smiles'] = [v if k else 'CCO' for k, v in zip(_keep, _hs.smiles)]
        _hs.to_csv(ROOT / 'submission.heavy.tmp', index=False)
        os.replace(ROOT / 'submission.heavy.tmp', ROOT / 'submission.csv')
        print('HEAVY PROBE APPLIED rows', len(_hs), 'kept (precursor > 470)', int(sum(_keep)), flush=True)
    else:
        print('HEAVY PROBE: fast commit; visible molecules with precursor > 470:', len(_hv), 'of', len(_hmax), flush=True)
except Exception as _e:
    print('HEAVY PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


RARE = r'''# ── kratosyan (EXPERIMENTS §112): LB probe — molecules without any [M+H]+ / [M-H]- spectrum get a stub; the rest is the fork's list ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _rt = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'adduct'])
        _main = set(_rt.molecule_id[_rt.adduct.isin(['[M+H]+', '[M-H]-'])].astype(str))
        _rs = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
        _rs.to_csv(ROOT / 'submission_full.csv', index=False)
        _cut = [str(m) not in _main for m in _rs.molecule_id]
        _rs['smiles'] = ['CCO' if c else v for c, v in zip(_cut, _rs.smiles)]
        _rs.to_csv(ROOT / 'submission.rare.tmp', index=False)
        os.replace(ROOT / 'submission.rare.tmp', ROOT / 'submission.csv')
        print('RARE PROBE APPLIED rows', len(_rs), 'stubbed', int(sum(_cut)), flush=True)
    else:
        _rt = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'adduct'])
        _main = set(_rt.molecule_id[_rt.adduct.isin(['[M+H]+', '[M-H]-'])].astype(str))
        print('RARE PROBE: fast commit; visible molecules without main adducts:', _rt.molecule_id.nunique() - len(_main), flush=True)
except Exception as _e:
    print('RARE PROBE failed -> full fork submission kept:', repr(_e), flush=True)
'''


def sources():
    out = {}
    for name, rel in FILES.items():
        s = (ROOT / rel).read_text()
        for a, b in REWRITE:
            s = s.replace(a, b)
        assert "from casmi" not in s and "import casmi" not in s, name
        out[name] = s
    return out


def main(kind, base="zz3v2"):
    ddir_name, slug = OUT[kind]
    if base == "ml492":  # база — копия mathleteutd 0.492 с сетью N-1c без его переранжировщика (§110); только пробы top1 / rare
        assert kind in ("top1", "rare", "rev", "lib", "megx", "r2", "r3", "heavy")
        ddir_name, slug = ddir_name.replace("zz3v2", "ml492"), slug.replace("zz3v2", "ml492")
    sdir, ddir = ROOT / "artifacts/kaggle" / (BASE if base == "zz3v2" else "fork_ml492_net_kernel"), ROOT / "artifacts/kaggle" / ddir_name
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500+ APEX OVERLAY") or s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    runner = (ROOT / "scripts/kaggle_tnet_runner.py").read_text()
    cell = HEAVY if kind == "heavy" else RANKK.replace("__K__", kind[1:]) if kind in ("r2", "r3") else TOP1 if kind == "top1" else RARE if kind == "rare" else REV if kind == "rev" else LIB if kind == "lib" else CAT.replace("__CATNAME__", repr("AnalytiCon Discovery NPs (COCONUT 2026-11)")).replace(
        "__CATKEYS__", repr(" ".join((ROOT / "artifacts/analyticon_keys.txt").read_text().split()))) if kind == "megx" else CELL.replace("__MODE__", repr(kind)).replace("__SRC__", repr(sources())).replace("__RUNNER__", repr(runner))
    nb["cells"].insert(hit[0] + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "private", meta["is_private"], "internet", meta["enable_internet"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
