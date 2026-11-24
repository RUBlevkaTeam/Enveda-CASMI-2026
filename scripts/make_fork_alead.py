"""База 0.492 (casmi26-fork-ml492-net) + слой «замена лидера по атласу ICEBERG» (EXPERIMENTS §120).

  .venv/bin/python scripts/make_fork_alead.py layer       # artifacts/kaggle/fork_ml492_alead_kernel   (kratosyan/casmi26-fork-ml492-alead)
  .venv/bin/python scripts/make_fork_alead.py probe_new   # artifacts/kaggle/fork_ml492_aleadn_kernel  (kratosyan/casmi26-fork-ml492-aleadn)
  .venv/bin/python scripts/make_fork_alead.py layer 0.75 t495   # artifacts/kaggle/fork_ml492_t495a_kernel (kratosyan/casmi26-fork-ml492-t495a): слой на базе 0.495, хранилище 33 тыс.
  .venv/bin/python scripts/make_fork_alead.py probe_old   # artifacts/kaggle/fork_ml492_aleado_kernel  (kratosyan/casmi26-fork-ml492-aleado)

Ячейка сразу после ячейки ExtLib базы: пакет aleadpkg (casmi.isdb + casmi.alead) и раннер scripts/kaggle_alead_runner.py отдельным
процессом; хранилище спектров — приватный датасет kratosyan/casmi-atlas-store (atlas_store.npz, scripts/build_atlas_store.py).
Библиотечные лидеры не трогаются; состав списка не меняется; сбой или непрошедшая проверка оставляют файл базы. В быстром коммите — смоук.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_net_kernel"
OUT = {"layer": ("fork_ml492_alead_kernel", "casmi26-fork-ml492-alead"), "probe_new": ("fork_ml492_aleadn_kernel", "casmi26-fork-ml492-aleadn"),
       "probe_old": ("fork_ml492_aleado_kernel", "casmi26-fork-ml492-aleado")}
STORE = "kratosyan/casmi-atlas-store"
STORE_33K = "kratosyan/casmi-atlas-store-33k"      # версия 2 того же датасета отдельным датасетом: 31 753 ключа [M+H]+, md5 50064bed…

CELL = r'''# ── kratosyan (EXPERIMENTS §120): leader swap by the ICEBERG atlas spectra — only at a large margin, library leaders untouched ──
import os as _oal, sys as _sal, time as _tal, subprocess as _spal, glob as _gal, shutil as _shal
AL_MODE = __MODE__
AL_GAP2 = __GAP2__
AL_SRC = __SRC__
AL_RUNNER = __RUNNER__
AL_DIR = str(ROOT / 'alead')
_oal.makedirs(AL_DIR + '/aleadpkg', exist_ok=True)
open(AL_DIR + '/aleadpkg/__init__.py', 'w').write('')
for _n, _t in AL_SRC.items():
    open(AL_DIR + '/aleadpkg/' + _n, 'w', encoding='utf-8').write(_t)
open(AL_DIR + '/alead_run.py', 'w', encoding='utf-8').write(AL_RUNNER)
_AL_ENV = dict(_oal.environ, PYTHONPATH=_oal.pathsep.join(p for p in _sal.path if p))


def _al_store():
    h = sorted(_gal.glob('/kaggle/input/**/atlas_store.npz', recursive=True), key=len)
    if not h:
        raise FileNotFoundError('atlas_store.npz')
    return h[0]


def _al_layer():
    sub_p = str(ROOT / 'submission.csv')
    pre_p = str(ROOT / 'submission_pre_apex_extlib.csv')
    ev_p = str(ROOT / 'frozen_candidate_evidence.parquet')
    out_p = AL_DIR + '/submission_alead.csv'
    left = 8.7 * 3600 - (_tal.time() - NB_T0)
    if left < 300:
        print('ALEAD skipped: no time left', flush=True)
        return
    r = _spal.run([_sal.executable, AL_DIR + '/alead_run.py', 'apply', AL_DIR, sub_p, pre_p if _oal.path.exists(pre_p) else '-',
                   ev_p if _oal.path.exists(ev_p) else '-', str(COMP / 'test.parquet'), _al_store(), out_p, AL_MODE, str(AL_GAP2)],
                  capture_output=True, text=True, timeout=min(1800, left - 120), env=_AL_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0 or not _oal.path.exists(out_p):
        print('ALEAD failed -> base submission kept', flush=True)
        return
    old = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    new = pd.read_csv(out_p, dtype=str, keep_default_na=False)
    ok = new.molecule_id.tolist() == old.molecule_id.tolist() and new.smiles.str.split(';').map(len).between(1, 25).all()
    if AL_MODE == 'layer':
        ok = ok and all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(new.smiles, old.smiles))
    if not ok:
        print('ALEAD result failed validation -> base submission kept', flush=True)
        return
    _shal.copy(sub_p, str(ROOT / 'submission_pre_alead.csv'))
    new.to_csv(sub_p + '.alead.tmp', index=False)
    _oal.replace(sub_p + '.alead.tmp', sub_p)
    print('ALEAD APPLIED', AL_MODE, 'changed rows', int((new.smiles != old.smiles).sum()), flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _al_layer()
    else:
        _r = _spal.run([_sal.executable, AL_DIR + '/alead_run.py', 'smoke', AL_DIR, str(COMP / 'test.parquet'), _al_store()],
                       capture_output=True, text=True, timeout=900, env=_AL_ENV)
        print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as _e:
    print('ALEAD cell failed -> base submission kept:', repr(_e), flush=True)
_al_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _al_final.molecule_id.is_unique and _al_final.smiles.str.split(';').map(len).between(1, 25).all()
'''


# §197: ярус виртуальных структур (последняя ячейка vt509) относит список к «изменённым ExtLib» по смене лидера между submission_pre_apex_extlib.csv и списком до
# UNIQ. Замена лидера нашим слоем атласа не должна так выглядеть: иначе ярус полезет в эти списки. Ячейка ставится сразу после слоя атласа.
CELL_PRE = r'''# ── kratosyan (EXPERIMENTS §197): a leader swap of the atlas layer is not an ExtLib change for the tier's stratum test ──
try:
    if PIPELINE_DONE or IS_RERUN:
        _pb, _pa = str(ROOT / 'submission_pre_alead.csv'), str(ROOT / 'submission_pre_apex_extlib.csv')
        if _oal.path.exists(_pb) and _oal.path.exists(_pa):
            _b4, _af, _pre = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in (_pb, str(ROOT / 'submission.csv'), _pa))
            assert _b4.molecule_id.tolist() == _af.molecule_id.tolist()
            _ch = {m: n for m, o, n in zip(_b4.molecule_id, _b4.smiles, _af.smiles) if o != n}
            _pre['smiles'] = [_ch.get(m, x) for m, x in zip(_pre.molecule_id, _pre.smiles)]
            _pre.to_csv(_pa + '.tmp', index=False)
            _oal.replace(_pa + '.tmp', _pa)
            print('ALEAD PRE: leader swaps hidden from the stratum test:', len(_ch), flush=True)
except Exception as _e:
    print('ALEAD PRE failed:', repr(_e), flush=True)
'''

# §188: второй проход — большое хранилище природных соединений решает только списки, которые первый проход (33 тыс.) не менял
STORE_NP = "kratosyan/casmi-atlas-store-np"      # atlas_store_np.npz, 138 461 ключ [M+H]+ (build_atlas_store.py --sets np, §175)
CELL2 = r'''# ── kratosyan (EXPERIMENTS §188): second atlas pass with the large natural-product store, only for lists the first pass left unchanged ──
def _al2_store():
    h = sorted(_gal.glob('/kaggle/input/**/atlas_store_np.npz', recursive=True), key=len)
    if not h:
        raise FileNotFoundError('atlas_store_np.npz')
    return h[0]


def _al2_layer():
    sub_p, base_p = str(ROOT / 'submission.csv'), str(ROOT / 'submission_pre_alead.csv')
    if not _oal.path.exists(base_p):
        print('ALEAD2 skipped: the first pass was not applied', flush=True)
        return
    pre_p, ev_p, out_p = str(ROOT / 'submission_pre_apex_extlib.csv'), str(ROOT / 'frozen_candidate_evidence.parquet'), AL_DIR + '/submission_alead2.csv'
    left = 8.7 * 3600 - (_tal.time() - NB_T0)
    if left < 300:
        print('ALEAD2 skipped: no time left', flush=True)
        return
    r = _spal.run([_sal.executable, AL_DIR + '/alead_run.py', 'apply', AL_DIR, sub_p, pre_p if _oal.path.exists(pre_p) else '-',
                   ev_p if _oal.path.exists(ev_p) else '-', str(COMP / 'test.parquet'), _al2_store(), out_p, 'layer', str(AL_GAP2)],
                  capture_output=True, text=True, timeout=min(1800, left - 120), env=_AL_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0 or not _oal.path.exists(out_p):
        print('ALEAD2 failed -> first pass kept', flush=True)
        return
    base, one, two = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in (base_p, sub_p, out_p))
    assert base.molecule_id.tolist() == one.molecule_id.tolist() == two.molecule_id.tolist()
    rows = [b if a != b else c for a, b, c in zip(base.smiles, one.smiles, two.smiles)]      # a list changed by the first pass is never touched again
    if not all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(rows, one.smiles)):
        print('ALEAD2 result failed validation -> first pass kept', flush=True)
        return
    new = one.assign(smiles=rows)
    new.to_csv(sub_p + '.alead2.tmp', index=False)
    _oal.replace(sub_p + '.alead2.tmp', sub_p)
    print('ALEAD2 APPLIED changed rows', int((new.smiles != one.smiles).sum()), 'first pass rows', int((base.smiles != one.smiles).sum()), flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _al2_layer()
    else:
        _r = _spal.run([_sal.executable, AL_DIR + '/alead_run.py', 'smoke', AL_DIR, str(COMP / 'test.parquet'), _al2_store()],
                       capture_output=True, text=True, timeout=900, env=_AL_ENV)
        print('ALEAD2 SMOKE', _r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as _e:
    print('ALEAD2 cell failed -> first pass kept:', repr(_e), flush=True)
'''


def main(kind, gap2="0.75", base="net"):
    ddir_name, slug = OUT[kind]
    sbase, store = BASE, STORE
    if base == "t495":      # вторая база (§140): копия публичного 0.495; хранилище — закреплённые 33 тыс. (версия 2 casmi-atlas-store, §128)
        assert kind == "layer"
        sbase, store, ddir_name, slug = "fork_ml492_t495_kernel", STORE_33K, "fork_ml492_t495a_kernel", "casmi26-fork-ml492-t495a"
    elif base in ("g499", "o500", "k505"):      # §164: новые публичные базы 22.11 (goodpjw2008 0.499; omerfarukmerey 0.500) + слой атласа, хранилище 33 тыс.
        assert kind == "layer"
        sbase, store, ddir_name, slug = f"fork_ml492_{base}_kernel", STORE_33K, f"fork_ml492_{base}a_kernel", f"casmi26-fork-ml492-{base}a"
    elif base == "vt509":      # §197: ярус виртуальных природных соединений + слой атласа 33 тыс.
        assert kind == "layer"
        sbase, store, ddir_name, slug = "fork_ml492_vt509_kernel", STORE_33K, "fork_ml492_vt509a_kernel", "casmi26-fork-ml492-vt509a"
    elif base == "k505two":      # §188: два прохода — 33 тыс., затем большое природное хранилище для нетронутых списков
        assert kind == "layer"
        sbase, store, ddir_name, slug = "fork_ml492_k505_kernel", STORE_33K, "fork_ml492_k505a2_kernel", "casmi26-fork-ml492-k505a2"
    elif base == "t495full":      # та же база, последняя версия растущего хранилища (решение пользователя 19.11: «все, что есть»)
        assert kind == "layer"
        sbase, ddir_name, slug = "fork_ml492_t495_kernel", "fork_ml492_t495x_kernel", "casmi26-fork-ml492-t495x"
    elif base == "t495tau":      # §142: t495a (0.501) с порогом прямого попадания внешней библиотеки 0.75 вместо 0.80 (flexonafft v18)
        assert kind == "layer"
        sbase, store, ddir_name, slug = "fork_ml492_t495_kernel", STORE_33K, "fork_ml492_t495at_kernel", "casmi26-fork-ml492-t495at"
    elif base == "t495uniq":      # §142: t495a (0.501) + ячейка UNIQ goodpjw2008 (одна структура — одна молекула теста) в конце ноутбука
        assert kind == "layer"
        sbase, store, ddir_name, slug = "fork_ml492_t495_kernel", STORE_33K, "fork_ml492_t495au_kernel", "casmi26-fork-ml492-t495au"
    else:
        assert base == "net", base
    sdir, ddir = ROOT / "artifacts/kaggle" / sbase, ROOT / "artifacts/kaggle" / ddir_name
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    if base == "t495tau":
        tau_old = "    TAU = 0.80          # Minimum cosine similarity for direct Rank-1 hit\n"
        assert srcs[hit[0]].count(tau_old) == 1
        apex = srcs[hit[0]].replace(tau_old, "    TAU = 0.75          # kratosyan (EXPERIMENTS §142): was 0.80\n")
        compile(apex, "apex", "exec")
        nb["cells"][hit[0]]["source"] = apex.splitlines(keepends=True)
    src = {"isdb.py": (ROOT / "src/casmi/isdb.py").read_text(), "alead.py": (ROOT / "src/casmi/alead.py").read_text()}
    assert all("casmi" not in s.split('"""', 2)[2].replace("casmi.isdb", "") for s in src.values())
    cell = CELL.replace("__MODE__", repr(kind)).replace("__GAP2__", repr(float(gap2))).replace("__SRC__", repr(src)).replace(
        "__RUNNER__", repr((ROOT / "scripts/kaggle_alead_runner.py").read_text()))
    compile(cell, "cell", "exec")
    nb["cells"].insert(hit[0] + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    extra = []
    if base == "vt509":
        compile(CELL_PRE, "cell_pre", "exec")
        nb["cells"].insert(hit[0] + 2, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL_PRE.splitlines(keepends=True)))
    if base == "k505two":
        compile(CELL2, "cell2", "exec")
        nb["cells"].insert(hit[0] + 2, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL2.splitlines(keepends=True)))
        extra = [STORE_NP]
    if base == "t495uniq":      # источник: goodpjw2008/enveda-casmi-stack-uniq-probes-lb-0-495 (kaggle kernels pull, 20.11), ячейка дословно
        unb = json.loads(next((ROOT / "artifacts/pubnb_1120/enveda-casmi-stack-uniq-probes-lb-0-495").glob("*.ipynb")).read_text())
        ucell = ["".join(c["source"]) for c in unb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("_UNIQ_NOTEBOOK = True")]
        assert len(ucell) == 1
        compile(ucell[0], "uniq", "exec")
        nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=ucell[0].splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    if len(json.dumps(nb, ensure_ascii=False, indent=1).encode()) > 1_040_000:      # предел Kaggle на исходник — 1 МиБ (иначе 400 Bad Request)
        nb["cells"] = [c for c in nb["cells"] if c["cell_type"] == "code"]          # текстовые ячейки на расчёт не влияют
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    assert out.stat().st_size < 1_048_576, out.stat().st_size
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False, dataset_sources=meta["dataset_sources"] + [store] + extra)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "private", meta["is_private"], "gap2", gap2, "base", sbase, "store", store)


if __name__ == "__main__":
    main(*sys.argv[1:4])
