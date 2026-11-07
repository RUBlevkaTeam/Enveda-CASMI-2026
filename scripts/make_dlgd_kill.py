"""DualLGD kill test kernel (EXPERIMENTS §69). Code and weights run only inside this private Kaggle kernel.

  python scripts/make_dlgd_kill.py --smoke     # 4 + 4 molecules, 8 samples: the environment works, speed on T4
  python scripts/make_dlgd_kill.py             # all of ours + 60 MassSpecGym test molecules (positive control), 100 samples, 500 steps as in the paper
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "6caa282d743fd593b651ea8564388c49b656e886"
PIP = ["torch==2.10.0", "torch-geometric==2.7.0", "pytorch-lightning==2.6.1", "torchmetrics==1.8.2", "rdkit==2024.9.4", "hydra-core==1.3.2",
       "omegaconf==2.3.0", "numpy==1.26.4", "pandas==2.3.3", "scipy==1.15.3", "scikit-learn==1.7.2", "matplotlib==3.10.6", "h5py==3.15.1",
       "joblib==1.5.3", "tqdm==4.67.1", "tqdm-joblib==0.0.5", "wandb==0.24.2", "pathos==0.3.5", "highspy==1.13.1", "pulp==2.8.0",
       "myopic-mces==1.0.1", "requests==2.32.5", "setuptools"]

CELL = r'''import glob, json, os, random, shutil, subprocess, sys, tarfile, time
import pandas as pd
N_OURS, N_MSG, SAMPLES, STEPS, LIMIT_S = {n_ours}, {n_msg}, {samples}, {steps}, {limit}
COMMIT, PIP, DONE, CTRL, ONLY, CTRL_RUN, EXTRA = {commit!r}, {pip!r}, {done!r}, {ctrl!r}, {only!r}, {ctrl_run!r}, {extra!r}
W, T = '/kaggle/working', '/kaggle/temp'
R, V = T + '/repo', T + '/venv'
os.makedirs(T, exist_ok=True)
t0 = time.time()
def sh(*a, check=True, **k):
    r = subprocess.run(a, capture_output=True, text=True, **k)
    print('$', ' '.join(map(str, a))[:150], '->', r.returncode, round(time.time() - t0), flush=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-2500:], flush=True)
        if check:
            raise SystemExit('step failed')
    return r
sh('git', 'clone', 'https://github.com/du-lab-data-science/DualLGD.git', R)
sh('git', '-C', R, 'checkout', COMMIT)
sh(sys.executable, '-m', 'pip', 'install', '-q', 'uv')
sh(sys.executable, '-m', 'uv', 'venv', '--python', '3.10', V)
sh(sys.executable, '-m', 'uv', 'pip', 'install', '-q', '--python', V + '/bin/python', *PIP)
print(sh(V + '/bin/python', '-c', 'import torch, torch_geometric, rdkit; print(torch.__version__, torch.cuda.is_available(), rdkit.__version__)').stdout, flush=True)
tars = glob.glob('/kaggle/input/**/checkpoints_duallgd.tar.gz', recursive=True)
assert len(tars) == 1, tars
with tarfile.open(tars[0]) as t:
    t.extract('checkpoints/duallgd_msg.ckpt', T)
CK = T + '/checkpoints/duallgd_msg.ckpt'
sh('curl', '-sS', '-L', '--retry', '5', '-o', T + '/msg.tgz', 'https://zenodo.org/records/15008938/files/msg_preprocessed.tar.gz')
sh('tar', '-xzf', T + '/msg.tgz', '-C', T, '--exclude=msg/magma_outputs', '--exclude=msg/neuraldecipher')
M = T + '/msg'
lab = pd.read_csv(M + '/labels.tsv', sep='\t').astype(str)
spl = pd.read_csv(M + '/split.tsv', sep='\t').astype(str)
sp = dict(zip(spl.name, spl.split))
lab['fold'] = lab.spec.map(sp)
rng = random.Random(0)
inp = os.path.dirname(glob.glob('/kaggle/input/**/labels_ours.tsv', recursive=True)[0])
ours = pd.read_csv(inp + '/labels_ours.tsv', sep='\t').astype(str).head(N_OURS)
ours = ours[~ours.spec.isin(DONE)]
if ONLY:
    ours = ours[ours.spec.isin(ONLY)]
lab[lab.spec.isin(CTRL)][['spec', 'formula', 'smiles', 'inchikey', 'fold']].to_csv(W + '/ctrl_labels.tsv', sep='\t', index=False)
lab[['inchikey', 'fold']].drop_duplicates().to_csv(W + '/msg_keys_folds.tsv', sep='\t', index=False)
test = lab[(lab.fold == 'test') & (lab.ionization == '[M+H]+')].drop_duplicates('inchikey')
ctrl = lab[lab.spec.isin(CTRL_RUN)] if CTRL_RUN else (test.sample(N_MSG, random_state=0) if N_MSG else test.head(0))
tr = lab[lab.fold == 'train'].sample(64, random_state=0)
va = lab[lab.fold == 'val'].sample(64, random_state=0)
D = R + '/data/msg'
os.makedirs(D + '/spec_files'); os.makedirs(D + '/subformulae/default_subformulae'); os.makedirs(T + '/ours_sub')
for f in ('atom_types.txt', 'edge_types.txt', 'n_counts.txt', 'valencies.txt'):
    shutil.copy(M + '/' + f, D)
for s in pd.concat([ctrl, tr, va]).spec:
    shutil.copy(f'{{M}}/spec_files/{{s}}.ms', D + '/spec_files')
    shutil.copy(f'{{M}}/subformulae/default_subformulae/{{s}}.json', D + '/subformulae/default_subformulae')
ms = {{os.path.basename(p): p for p in glob.glob('/kaggle/input/**/*.ms', recursive=True)}}
for s in ours.spec:
    shutil.copy(ms[s + '.ms'], D + '/spec_files')
ours.to_csv(T + '/ours_labels.tsv', sep='\t', index=False)
env = dict(os.environ, PYTHONPATH=R, WANDB_MODE='disabled', HYDRA_FULL_ERROR='1', MPLBACKEND='Agg', TORCHDYNAMO_DISABLE='1')
sh(V + '/bin/python', R + '/src/mist/subformulae/assign_subformulae.py', '--spec-files', D + '/spec_files', '--labels-file', T + '/ours_labels.tsv',
   '--output-dir', T + '/ours_sub', '--num-workers', '4', cwd=R, env=env)
got = glob.glob(T + '/ours_sub/**/*.json', recursive=True)
print('subformulae', len(got), flush=True)
for p in got:
    shutil.copy(p, D + '/subformulae/default_subformulae')
cols = ['dataset', 'spec', 'ionization', 'formula', 'smiles', 'inchikey', 'instrument']
have = {{os.path.basename(p)[:-5] for p in got}}
ours = ours[ours.spec.isin(have)]
pd.concat([tr, va, ctrl, ours])[cols].to_csv(D + '/labels.tsv', sep='\t', index=False)
fold = [(s, 'train') for s in tr.spec] + [(s, 'val') for s in va.spec] + [(s, 'test') for s in pd.concat([ctrl, ours]).spec]
pd.DataFrame(fold, columns=['name', 'split']).to_csv(D + '/split.tsv', sep='\t', index=False)
json.dump(dict(ours=len(ours), ctrl=len(ctrl)), open(W + '/dlgd_kill_sets.json', 'w'))
args = [*EXTRA, 'dataset=msg', 'model.encoder_hidden_dim=512', 'model.encoder_magma_modulo=2048', 'general.test_only=' + CK, 'general.name=kill', 'general.wandb=disabled', 'general.gpus=1', f'general.test_samples_to_generate={{SAMPLES}}',
        *([] if STEPS is None else ['general.inference_sampling_method=exact_long_range', 'general.inference_sampling_schedule=num_steps', f'general.inference_sampling_num_steps={{STEPS}}']),
        'hydra.job.chdir=False', 'hydra.run.dir=.', 'hydra.output_subdir=null']
p = subprocess.run(['timeout', str(LIMIT_S), V + '/bin/python', R + '/src/spec2mol_main.py', *args], capture_output=True, text=True, cwd=R, env=env)
print('main rc', p.returncode, round(time.time() - t0), flush=True)
open(W + '/main_stdout.txt', 'w').write(p.stdout[-200000:])
open(W + '/main_stderr.txt', 'w').write(p.stderr[-200000:])
print(p.stdout[-1800:], p.stderr[-2500:], flush=True)
POST = """
import collections, glob, json, pickle, re, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
order = [l.split('\\t')[0] for l in open('splits/kill_test_split.txt')]
num = lambda p: int(re.search(r'_(\\d+)\\.pkl$', p).group(1))
preds = []
for p in sorted(glob.glob('preds/kill*_pred_*.pkl'), key=num):
    preds += pickle.load(open(p, 'rb'))
out = {{}}
for spec, mols in zip(order, preds):
    c = collections.Counter()
    for m in mols:
        try:
            if m is not None:
                Chem.SanitizeMol(m)
                c[Chem.MolToSmiles(m)] += 1
        except Exception:
            pass
    out[spec] = c.most_common(50)
json.dump(dict(n_order=len(order), n_preds=len(preds), preds=out), open(sys.argv[1], 'w'))
print('POST', len(order), len(preds))
"""
open(T + '/post.py', 'w').write(POST)
r = sh(V + '/bin/python', T + '/post.py', W + '/dlgd_kill_preds.json', check=False, cwd=R, env=env)
print(r.stdout[-300:], flush=True)
if not os.path.exists(W + '/dlgd_kill_preds.json'):
    json.dump(dict(failed=True, rc=p.returncode), open(W + '/dlgd_kill_preds.json', 'w'))
print('DLGD-KILL DONE', round(time.time() - t0), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch1", type=Path, help="json {ours, ctrl}: these molecules alone at eval batch 1 (MIST padding bug, 2606.19624)")
    ap.add_argument("--input", default="casmi-dlgd-input", help="dataset with labels_ours.tsv and ms/")
    ap.add_argument("--rest-of", type=Path, help="dlgd_kill_preds.json of a run stopped by the limit: only the molecules it did not reach, no new controls")
    a = ap.parse_args()
    v = dict(n_ours=4, n_msg=4, samples=8, steps=None, limit=3000) if a.smoke else dict(n_ours=1000, n_msg=0 if a.input != "casmi-dlgd-input" else 60, samples=100, steps=None, limit=30000)
    done, ctrl = [], []
    if a.rest_of:
        specs = list(json.loads(a.rest_of.read_text())["preds"])
        done, ctrl = [x for x in specs if x.startswith("CASMI")], [x for x in specs if not x.startswith("CASMI")]
        v["n_msg"] = 0
    only, ctrl_run, extra = [], [], []
    if a.batch1:
        b = json.loads(a.batch1.read_text())
        only, ctrl_run, extra = b["ours"], b["ctrl"], ["train.eval_batch_size=1"]
    src = CELL.format(commit=COMMIT, pip=PIP, done=done, ctrl=ctrl, only=only, ctrl_run=ctrl_run, extra=extra, **v)
    slug = "casmi26-dlgd-kill"
    d = ROOT / "artifacts" / "kaggle" / "dlgd_kill_kernel"
    d.mkdir(exist_ok=True)
    nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=5)
    (d / f"{slug}.ipynb").write_text(json.dumps(nb))
    (d / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"kratosyan/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=True, dataset_sources=[f"kratosyan/{a.input}"], competition_sources=[], kernel_sources=["kratosyan/casmi26-dlgd-s0"], model_sources=[],
        machine_shape="NvidiaTeslaT4"), indent=1))
    print(d)


if __name__ == "__main__":
    main()
