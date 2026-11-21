"""Проба: ICEBERG, дообученная на timsTOF (публичный датасет hjyact/casmi26-timstof-iceberg, MIT), поверх кернела 0.501 (EXPERIMENTS §154).

  .venv/bin/python scripts/make_fork_hice.py     # → artifacts/kaggle/fork_ml492_t495ah_kernel, кернел casmi26-fork-ml492-t495ah

База — `casmi26-fork-ml492-t495a` (0.501); ячейка в самом конце ноутбука. Слой чужой: модель интенсивностей ICEBERG, дообученная
участником hjyact на спектрах timsTOF из train соревнования (генератор фрагментов — официальный `msg_all`), и его скрипт `run_ice.py`.
Скрипт оценивает первые 20 кандидатов каждого списка двумя чекпойнтами (`tims_ft3`, `tims_ft2`, ранги усредняются) и переставляет их
слиянием обратных рангов 1/(3 + r_списка) + 0.5/(3 + r_ICE); кандидаты не добавляются и не убираются, лидер может смениться (режим
`free`, настройки из карточки датасета). Наша ячейка запускает его на копии файла, проверяет, что id и наборы кандидатов те же, и только
тогда подменяет submission.csv; сбой, тайм-аут или непрошедшая проверка оставляют файл базы (счёт ≈ 0.501).
В быстром коммите — `HICE SMOKE`: тот же путь на 40 строках готового файла (колёса, чекпойнты, GPU, время).
Запускается копия `run_ice.py` с двумя правками (путь к датасету; запасные колёса ставятся по одному, сбой не фатален): колесо RDKit
в датасете собрано под Python 3.13, образ кернела — 3.12 с собственным RDKit (v1 упал на этом, §156).
Чужой код запускается только на Kaggle; локально файлы датасета только читались.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fork_ml492_t495a_kernel"
SUFFIX = "t495ah"
DATASET = "hjyact/casmi26-timstof-iceberg"

CELL = r'''# ── kratosyan (EXPERIMENTS §154): timsTOF fine-tuned ICEBERG re-rank of ranks 1-20 (public dataset hjyact/casmi26-timstof-iceberg, MIT) ──
HICE_ENV = dict(ICE_W='0.5', ICE_TOPN='20', ICE_MODE='free', ICE_CKPT='tims_ft3,tims_ft2')     # the dataset card's own settings
HICE_TIMEOUT = 5400          # seconds for the hidden-test run; on timeout the base file stays


def _hice_apply(src, timeout):
    """Run the dataset's runner on a copy of `src`. Returns (frame, report); raises on any failure, `src` is never touched."""
    import glob, os, shutil, subprocess, sys, time
    import pandas as pd
    t0 = time.time()
    runner = sorted(glob.glob('/kaggle/input/**/casmi26-timstof-iceberg/run_ice.py', recursive=True))
    assert runner, 'run_ice.py not found'
    # The runner installs its "fallback" wheels in one pip call with check=True; the RDKit wheel there is cp313 and our image is
    # Python 3.12 (which has RDKit already), so that call fails. Run a copy that installs them one by one and ignores failures.
    here, code = os.path.dirname(runner[0]), open(runner[0]).read()
    a = 'HERE = os.path.dirname(os.path.abspath(__file__))'
    b = 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", FB] + fb, check=True)'
    assert code.count(a) == 1 and code.count(b) == 1, 'runner text changed'
    code = code.replace(a, 'HERE = ' + repr(here)).replace(
        b, '[subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", FB, w]) for w in fb]; os.makedirs(FB, exist_ok=True)')
    work, patched = str(src) + '.hice_work.csv', '/kaggle/working/_hice_run_ice.py'
    shutil.copy(src, work)
    with open(patched, 'w') as fh:
        fh.write(code)
    try:
        p = subprocess.run([sys.executable, patched, work], env={**os.environ, **HICE_ENV}, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        print('\n'.join(l for l in out.splitlines() if 'ice' in l.lower() or 'Error' in l or 'Traceback' in l)[-2500:], flush=True)
        assert p.returncode == 0 and 'ICE_OVERLAY ok' in p.stdout, f'runner rc {p.returncode}: {out[-600:]}'
        a = pd.read_csv(src, dtype=str, keep_default_na=False)
        b = pd.read_csv(work, dtype=str, keep_default_na=False)
        assert list(b.columns) == ['molecule_id', 'smiles'] and a.molecule_id.tolist() == b.molecule_id.tolist(), 'ids changed'
        assert all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(a.smiles, b.smiles)), 'candidate sets changed'
        assert all(1 <= len(y.split(';')) <= 25 for y in b.smiles)
        rep = dict(rows=len(a), changed=int((a.smiles != b.smiles).sum()),
                   leaders=int(sum(x.split(';')[0] != y.split(';')[0] for x, y in zip(a.smiles, b.smiles))), seconds=round(time.time() - t0))
        return b, rep
    finally:
        for f in (work, patched, '/kaggle/working/submission_before_ice.csv'):
            if os.path.exists(f):
                os.remove(f)


def _hice_run():
    import json, os
    p = ROOT / 'submission.csv'
    new, rep = _hice_apply(p, HICE_TIMEOUT)
    tmp = str(p) + '.hice'
    new.to_csv(tmp, index=False)
    os.replace(tmp, p)
    print('HICE APPLIED', json.dumps(rep), flush=True)


def _hice_smoke():
    import json, os
    import pandas as pd
    sm = ROOT / 'hice_smoke.csv'
    pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False).head(40).to_csv(sm, index=False)
    try:
        new, rep = _hice_apply(sm, 1800)
        assert rep['changed'] > 0, 'no list changed: the model scored nothing'
        print('HICE SMOKE ok', json.dumps(rep), flush=True)
    finally:
        if os.path.exists(sm):
            os.remove(sm)


try:
    if bool(globals().get('PIPELINE_DONE')) or bool(globals().get('IS_RERUN')):
        _hice_run()
    else:
        _hice_smoke()
except Exception as _hice_e:
    import traceback
    traceback.print_exc()
    print('HICE failed -> base submission kept', repr(_hice_e)[:400], flush=True)
'''


def main():
    slug = f"casmi26-fork-ml492-{SUFFIX}"
    sdir, ddir = ROOT / "artifacts/kaggle" / BASE, ROOT / "artifacts/kaggle" / f"fork_ml492_{SUFFIX}_kernel"
    nb = json.loads(next(sdir.glob("*.ipynb")).read_text())
    meta = json.loads((sdir / "kernel-metadata.json").read_text())
    compile(CELL, "hice_cell", "exec")
    nb["cells"].append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL.splitlines(keepends=True)))
    ddir.mkdir(parents=True, exist_ok=True)
    out = ddir / f"{slug}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    assert out.stat().st_size < 1_000_000, out.stat().st_size
    if DATASET not in meta["dataset_sources"]:
        meta["dataset_sources"].append(DATASET)
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=out.name, is_private=True, enable_internet=False)
    (ddir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(out, "cells", len(nb["cells"]), "size", out.stat().st_size, "private", meta["is_private"], "datasets", len(meta["dataset_sources"]))


if __name__ == "__main__":
    main()
