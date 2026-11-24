"""Публичный приор APRIOR (goodpjw2008, на LB 0.495 → 0.498) отдельно на сохранённых списках псевдотестов — калибровка для SPRIOR (EXPERIMENTS §180).

  .venv/bin/python scripts/make_aprior_pseudo.py     # → kratosyan/casmi26-aprior-pseudo (CPU), входы — датасет kratosyan/casmi-c3ins-pseudo

Ячейка APRIOR берётся дословно из нашей копии базы `g499` (определения до строки `if "ROOT" in globals():`), настройки автора
(λ = 0.5, лидер на месте). Для каждого набора (t, h, k) собирается папка с train.parquet соревнования и test.parquet набора, в рабочей
папке — список `pre_apex_extlib` и библиотечные совпадения; вызывается `ap_run`. Выход — <набор>_lists_aprior.csv.
Вопрос: на списках R1t наш SPRIOR сдвигает ответы вниз (−0.4…−4 RR). Если APRIOR на тех же списках тоже в минусе при +0.003 на LB,
то R1t для приоров мест 2–25 не судья; если в плюсе — SPRIOR просто хуже.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "keep1"      # keep1 — настройки автора; free1 — _AP_KEEP1 = False (правка alexchilton, §198)
SLUG = "casmi26-aprior-pseudo" if VARIANT == "keep1" else "casmi26-aprior-pseudo-free1"

HEAD = r'''# kratosyan (EXPERIMENTS §180): the public APRIOR cell on saved pseudo-test lists, layer only (CPU)
import glob, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
W = Path('/kaggle/working')
VARIANT_NAME = '__V__'
_whl = sorted(glob.glob('/kaggle/input/**/rdkit-2026.3.3-cp312-*.whl', recursive=True))
assert _whl, 'RDKit wheel not found'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[0]], check=True)
'''

TAIL = r'''
train = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))[0]
src = Path(sorted(glob.glob('/kaggle/input/**/k_lists.csv', recursive=True))[0]).parent
report = {}
for tag in ('t', 'h', 'k'):
    t0 = time.time()
    work, inp = W / f'work_{tag}', W / f'inp_{tag}'
    work.mkdir(exist_ok=True); inp.mkdir(exist_ok=True)
    shutil.copy(src / f'{tag}_lists.csv', work / 'submission.csv')
    if not (inp / 'train.parquet').exists():
        os.symlink(train, inp / 'train.parquet')
    shutil.copy(src / f'{tag}_test.parquet', inp / 'test.parquet')
    lm = pd.read_csv(src / f'{tag}_libmax.csv', dtype={'molecule_id': str})
    sub0 = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    pd.DataFrame(dict(molecule_id=lm.molecule_id, library_max=lm.library_max)).to_parquet(work / 'frozen_candidate_evidence.parquet')
    try:
        audit = ap_run(str(work), str(inp), True, enabled=True, cap_s=3000.0)
        b = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
        assert sub0.molecule_id.tolist() == b.molecule_id.tolist()
        shutil.copy(work / 'submission.csv', W / f'{tag}_lists_aprior.csv')
        report[tag] = dict(variant=VARIANT_NAME, rows=len(b), changed=int((sub0.smiles != b.smiles).sum()), leaders=int(sum(x.split(';')[0] != y.split(';')[0] for x, y in zip(sub0.smiles, b.smiles))),
                           seconds=round(time.time() - t0), audit={k: v for k, v in audit.items() if not isinstance(v, (list, dict))})
    except Exception as e:
        traceback.print_exc()
        report[tag] = dict(error=repr(e)[:400])
    print('APRIOR PSEUDO', tag, json.dumps(report[tag], default=str), flush=True)
    shutil.rmtree(work, ignore_errors=True); shutil.rmtree(inp, ignore_errors=True)
json.dump(report, open(W / 'aprior_pseudo_report.json', 'w'), default=str)
assert any('rows' in v for v in report.values()), report
'''


def main():
    nb = json.loads(next((ROOT / "artifacts/kaggle/fork_ml492_g499_kernel").glob("*.ipynb")).read_text())
    cell = [s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("# ===== Ours: APRIOR")]
    assert len(cell) == 1
    body = cell[0].split('\nif "ROOT" in globals():')[0]
    assert "_AP_LAM = 0.5 " in body and "_AP_KEEP1 = True" in body, "настройки автора изменились"
    if VARIANT == "free1":
        body = body.replace("_AP_KEEP1 = True ", "_AP_KEEP1 = False ", 1)
        assert "_AP_KEEP1 = False" in body
    code = (HEAD + body + TAIL).replace('__V__', VARIANT)
    compile(code, "cell", "exec")
    kd = ROOT / "artifacts/kaggle" / ("aprior_pseudo_kernel" if VARIANT == "keep1" else "aprior_pseudo_free1_kernel")
    kd.mkdir(parents=True, exist_ok=True)
    out = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))],
               metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=4)
    (kd / f"{SLUG}.ipynb").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    base = json.loads((ROOT / "artifacts/kaggle/fork_ml492_t495_kernel/kernel-metadata.json").read_text())
    (kd / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"kratosyan/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=False,
        enable_tpu=False, enable_internet=False, dataset_sources=["kratosyan/casmi-c3ins-pseudo", "metric/rdkit-2026-3-3-wheel"],
        kernel_sources=[], competition_sources=base["competition_sources"], model_sources=[], docker_image=base["docker_image"]), indent=1))
    print(kd, (kd / f"{SLUG}.ipynb").stat().st_size)


if __name__ == "__main__":
    main()
