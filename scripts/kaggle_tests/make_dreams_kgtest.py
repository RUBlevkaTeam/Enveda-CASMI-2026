import json
src = r'''# DreaMS-MSNet code path on Kaggle (kratosyan, EXPERIMENTS §97): casmi-code-dreams + casmi-msnet-dreams, CPU, 4 visible molecules
import glob, json, os, subprocess, sys, time
_wd = sorted({os.path.dirname(w) for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)})
print('wheels', _wd, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--find-links', _wd[0], 'rdkit'], check=True)
import pandas as pd
def f(p):
    h = sorted(glob.glob('/kaggle/input/**/' + p, recursive=True), key=len); assert h, p; return h[0]
test = [p for p in sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len) if 'mass-spectra' in p.lower()][0]
ids = list(dict.fromkeys(pd.read_parquet(test, columns=['molecule_id']).molecule_id.astype(str)))[:4]
smi = ['c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1CCC[C@H]1c1cccnc1', 'OC(=O)CCc1ccccc1', 'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
       'COc1ccc2[nH]cc(CCN)c2c1', 'OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O', 'NC(Cc1ccccc1)C(=O)O', 'Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1'] * 20
json.dump({m: smi for m in ids}, open('/kaggle/working/c.json', 'w'))
pkg = os.path.dirname(f('msnet_infer.py')); os.makedirs('/kaggle/working/code', exist_ok=True)
if not os.path.lexists('/kaggle/working/code/casmi'): os.symlink(pkg, '/kaggle/working/code/casmi')
print('pkg', pkg, sorted(os.listdir(pkg))[:5], 'dreams_port' in str(os.listdir(pkg)), flush=True)
import torch; print('torch', torch.__version__, flush=True)
t = time.time()
r = subprocess.run([sys.executable, '-m', 'casmi.msnet_infer', '--models', os.path.dirname(f('msnet_f0.pt')), '--test', test,
                    '--cands', '/kaggle/working/c.json', '--out', '/kaggle/working/s.json', '--device', 'cpu', '--jobs', '2'],
                   capture_output=True, text=True, cwd='/tmp', env=dict(os.environ, PYTHONPATH='/kaggle/working/code'))
print(r.stdout[-1500:], r.stderr[-2500:], flush=True)
s = json.load(open('/kaggle/working/s.json'))
print('DREAMS KGTEST', len(s), 'molecules', {k: len(v) for k, v in s.items()}, f'{time.time() - t:.0f}s', flush=True)
print({k: [round(x, 4) for x in list(v.values())[:3]] for k, v in s.items()})
'''
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
K = "artifacts/kaggle/dreams_kgtest_kernel"
json.dump(nb, open(f"{K}/casmi26-dreams-kgtest.ipynb", "w"))
json.dump({"id": "kratosyan/casmi26-dreams-kgtest", "title": "casmi26-dreams-kgtest", "code_file": "casmi26-dreams-kgtest.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["kratosyan/casmi-code-dreams", "kratosyan/casmi-msnet-dreams", "metric/rdkit-2026-3-3-wheel"],
           "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "kernel_sources": []}, open(f"{K}/kernel-metadata.json", "w"), indent=1)
