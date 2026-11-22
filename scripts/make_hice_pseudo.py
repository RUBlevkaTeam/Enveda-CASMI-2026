"""Слой hjyact (ICEBERG, дообученная на timsTOF; проба `t495ah`, EXPERIMENTS §154) отдельно на сохранённых списках псевдотестов (§158).

  .venv/bin/python scripts/make_hice_pseudo.py     # → датасет kratosyan/casmi-hice-pseudo-lists и кернел kratosyan/casmi26-hice-pseudo

Конвейер базы не запускается: берутся готовые списки стадии `pre_apex_extlib` (до ExtLib — на этих наборах он утечка) прогонов
`t2` (R1t / R1l / R1n) и `k2` (набор kozykappa) и их тестовые спектры; слой — тот же скрипт `run_ice.py` датасета
hjyact/casmi26-timstof-iceberg с теми же настройками, что в пробе (вес 0.5, первые 20 мест, режим free, два чекпойнта), на копии
с тремя правками: путь к датасету, запасные колёса по одному, путь к тестовому файлу. Выход — `t_lists_hice.csv`, `k_lists_hice.csv`.
Чужой код запускается только на Kaggle; кернел приватный. Оценка локально: scripts/layer_pseudo_eval.py hice.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = {"t": ("artifacts/x1/fork_pseudo_t2/submission_pre_apex_extlib.csv", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet"),
       "k": ("artifacts/pseudo_k/run/submission_pre_apex_extlib.csv", "artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet")}
SLUG = "casmi26-hice-pseudo"

CELL = r'''# kratosyan (EXPERIMENTS §158): hjyact's timsTOF fine-tuned ICEBERG re-rank on saved pseudo-test lists, layer only
import glob, json, os, shutil, subprocess, sys, time
import pandas as pd
ENV = dict(ICE_W='0.5', ICE_TOPN='20', ICE_MODE='free', ICE_CKPT='tims_ft3,tims_ft2')     # the settings of probe t495ah
_whl = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-cp312-*.whl', recursive=True))      # the image has no RDKit; the fork installs this wheel too
assert _whl, 'RDKit wheel not found'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
runner = sorted(glob.glob('/kaggle/input/**/casmi26-timstof-iceberg/run_ice.py', recursive=True))
assert runner, 'run_ice.py not found'
here, code = os.path.dirname(runner[0]), open(runner[0]).read()
A = 'HERE = os.path.dirname(os.path.abspath(__file__))'
B = 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", FB] + fb, check=True)'
C = 'TEST = sorted(f for f in glob.glob("/kaggle/input/**/test.parquet", recursive=True) if "casmi26-molecule" in f.lower())[0]'
assert code.count(A) == 1 and code.count(B) == 1 and code.count(C) == 1, 'runner text changed'
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/k_lists.csv', recursive=True))[0])
report = {}
for tag in ('t', 'k'):
    t0 = time.time()
    test, work, patched = f'{src}/{tag}_test.parquet', f'/kaggle/working/{tag}_lists_hice.csv', f'/kaggle/working/_run_ice_{tag}.py'
    shutil.copy(f'{src}/{tag}_lists.csv', work)
    open(patched, 'w').write(code.replace(A, 'HERE = ' + repr(here)).replace(
        B, '[subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", FB, w]) for w in fb]; os.makedirs(FB, exist_ok=True)'
    ).replace(C, 'TEST = ' + repr(test)))
    try:
        shutil.rmtree('/tmp/ice_out', ignore_errors=True)
        p = subprocess.run([sys.executable, patched, work], env={**os.environ, **ENV}, capture_output=True, text=True, timeout=3 * 3600)
        out = p.stdout + p.stderr
        print('\n'.join(l for l in out.splitlines() if 'ice' in l.lower() or 'Error' in l or 'Traceback' in l)[-3000:], flush=True)
        assert p.returncode == 0 and 'ICE_OVERLAY ok' in p.stdout, f'runner rc {p.returncode}: {out[-800:]}'
        a = pd.read_csv(f'{src}/{tag}_lists.csv', dtype=str, keep_default_na=False)
        b = pd.read_csv(work, dtype=str, keep_default_na=False)
        assert a.molecule_id.tolist() == b.molecule_id.tolist()
        assert all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(a.smiles, b.smiles)), 'candidate sets changed'
        report[tag] = dict(rows=len(a), changed=int((a.smiles != b.smiles).sum()),
                           leaders=int(sum(x.split(';')[0] != y.split(';')[0] for x, y in zip(a.smiles, b.smiles))), seconds=round(time.time() - t0))
    except Exception as e:
        import traceback
        traceback.print_exc()
        report[tag] = dict(error=repr(e)[:400])
        if os.path.exists(work):
            os.remove(work)
    finally:
        for f in (patched, '/kaggle/working/submission_before_ice.csv'):
            if os.path.exists(f):
                os.remove(f)
    print('HICE PSEUDO', tag, json.dumps(report[tag]), flush=True)
json.dump(report, open('/kaggle/working/hice_pseudo_report.json', 'w'))
assert any('rows' in v for v in report.values()), report
'''


def main():
    ds = ROOT / "artifacts/kaggle/casmi_hice_pseudo_lists"
    ds.mkdir(parents=True, exist_ok=True)
    for tag, (lists, test) in SRC.items():
        shutil.copy(ROOT / lists, ds / f"{tag}_lists.csv")
        shutil.copy(ROOT / test, ds / f"{tag}_test.parquet")
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-hice-pseudo-lists", id="kratosyan/casmi-hice-pseudo-lists", licenses=[dict(name="other")])))
    kd = ROOT / "artifacts/kaggle/hice_pseudo_kernel"
    kd.mkdir(parents=True, exist_ok=True)
    compile(CELL, "cell", "exec")
    nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=CELL.splitlines(keepends=True))],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    (kd / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    base = json.loads((ROOT / "artifacts/kaggle/fork_ml492_t495ah_kernel/kernel-metadata.json").read_text())
    meta = dict(id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, dataset_sources=["hjyact/casmi26-timstof-iceberg", "kratosyan/casmi-hice-pseudo-lists", "metric/rdkit-2026-3-3-wheel"],
                kernel_sources=[], competition_sources=base["competition_sources"], model_sources=[], docker_image=base["docker_image"],
                machine_shape=base["machine_shape"])
    (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(ds, [p.name for p in ds.iterdir()], "|", kd)


if __name__ == "__main__":
    main()
