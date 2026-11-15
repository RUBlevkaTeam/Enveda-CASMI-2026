"""Форк zz3t3rn41 v2 + слой «таксономический приор по тесту» (EXPERIMENTS §109).

  .venv/bin/python scripts/make_fork_taxo.py          # artifacts/kaggle/fork_zz3v2_taxo_kernel (kratosyan/casmi26-fork-zz3v2-taxo)
  .venv/bin/python scripts/make_fork_taxo.py ml492    # artifacts/kaggle/fork_ml492_taxo_kernel (kratosyan/casmi26-fork-ml492-taxo):
                                                      # база — копия mathleteutd 0.492 с сетью N-1c без его переранжировщика (§110)

Ячейка сразу после ячейки ExtLib форка. Модуль casmi.taxo кладётся пакетом taxopkg, раннер scripts/kaggle_taxo_runner.py —
отдельным процессом. Таблицы родов LOTUS — из датасета dmitriigluzdov/casmi26-natural-product-knowledge-table, он уже подключён
к форку. Лидер не меняется, состав списка не меняется (только порядок мест 2–25); сбой или непрошедшая проверка оставляют файл
форка. В быстром коммите — `TAXO SMOKE` на искусственных списках из таблицы.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASES = {"zz3v2": ("fork_zz3v2_kernel", "fork_zz3v2_taxo_kernel", "casmi26-fork-zz3v2-taxo"),
         "ml492": ("fork_ml492_net_kernel", "fork_ml492_taxo_kernel", "casmi26-fork-ml492-taxo")}

CELL = r'''# ── kratosyan (EXPERIMENTS §109): taxonomic prior from the test set itself — places 2-25 only, the leader is never moved ──
import os as _otx, sys as _stx, time as _ttx, subprocess as _sptx, glob as _gtx
TX_SRC = __SRC__
TX_RUNNER = __RUNNER__
TX_DIR = str(ROOT / 'taxo')
_otx.makedirs(TX_DIR + '/taxopkg', exist_ok=True)
open(TX_DIR + '/taxopkg/__init__.py', 'w').write('')
open(TX_DIR + '/taxopkg/taxo.py', 'w').write(TX_SRC)
open(TX_DIR + '/taxo_run.py', 'w').write(TX_RUNNER)
_TX_ENV = dict(_otx.environ, PYTHONPATH=_otx.pathsep.join(p for p in _stx.path if p))


def _tx_find(name):
    h = sorted([p for p in _gtx.glob('/kaggle/input/**/' + name, recursive=True) if 'knowledge-table' in p.lower()], key=len)
    if not h:
        raise FileNotFoundError(name)
    return h[0]


def _tx_layer():
    sub_p = str(ROOT / 'submission.csv')
    pre_p = str(ROOT / 'submission_pre_apex_extlib.csv')
    ev_p = str(ROOT / 'frozen_candidate_evidence.parquet')
    out_p = TX_DIR + '/submission_taxo.csv'
    left = 8.7 * 3600 - (_ttx.time() - NB_T0)
    if left < 300:
        print('TAXO skipped: no time left', flush=True)
        return
    r = _sptx.run([_stx.executable, TX_DIR + '/taxo_run.py', 'apply', TX_DIR, sub_p, pre_p if _otx.path.exists(pre_p) else '-',
                   ev_p if _otx.path.exists(ev_p) else '-', _tx_find('natural_products.parquet'), _tx_find('lotus_structure_genus.parquet'), out_p],
                  capture_output=True, text=True, timeout=min(1200, left - 120), env=_TX_ENV)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0 or not _otx.path.exists(out_p):
        print('TAXO failed -> fork submission kept', flush=True)
        return
    old = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    new = pd.read_csv(out_p, dtype=str, keep_default_na=False)
    ok = (new.molecule_id.tolist() == old.molecule_id.tolist() and new.smiles.notna().all()
          and all(sorted(a.split(';')) == sorted(b.split(';')) and a.split(';')[0] == b.split(';')[0] for a, b in zip(new.smiles, old.smiles)))
    if not ok:
        print('TAXO result failed validation -> fork submission kept', flush=True)
        return
    import shutil as _shtx
    _shtx.copy(sub_p, str(ROOT / 'submission_pre_taxo.csv'))
    new.to_csv(sub_p + '.taxo.tmp', index=False)
    _otx.replace(sub_p + '.taxo.tmp', sub_p)
    print('TAXO APPLIED changed rows', int((new.smiles != old.smiles).sum()), flush=True)


try:
    if PIPELINE_DONE or IS_RERUN:
        _tx_layer()
    else:
        _r = _sptx.run([_stx.executable, TX_DIR + '/taxo_run.py', 'smoke', TX_DIR, _tx_find('natural_products.parquet'), _tx_find('lotus_structure_genus.parquet')],
                       capture_output=True, text=True, timeout=900, env=_TX_ENV)
        print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
except Exception as _e:
    print('TAXO cell failed -> fork submission kept:', repr(_e), flush=True)
_tx_final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _tx_final.molecule_id.is_unique and _tx_final.smiles.str.split(';').map(len).between(1, 25).all()
'''


def main(base="zz3v2"):
    BASE, DDIR, SLUG = BASES[base]
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / DDIR
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    assert "dmitriigluzdov/casmi26-natural-product-knowledge-table" in meta["dataset_sources"]
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    hit = [i for i, s in enumerate(srcs) if s.startswith("# ===== 0.500+ APEX OVERLAY") or s.startswith("# ===== 0.500 APEX OVERLAY")]
    assert len(hit) == 1, hit
    src = (ROOT / "src/casmi/taxo.py").read_text()
    assert "casmi" not in src.split('"""', 2)[2]
    cell = CELL.replace("__SRC__", repr(src)).replace("__RUNNER__", repr((ROOT / "scripts/kaggle_taxo_runner.py").read_text()))
    nb["cells"].insert(hit[0] + 1, dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=cell.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{SLUG}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta.update(id=f"kratosyan/{SLUG}", title=SLUG, code_file=out.name, is_private=True)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "private", meta["is_private"], "internet", meta["enable_internet"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
