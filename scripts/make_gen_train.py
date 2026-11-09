"""Kaggle kernel that trains our MS-GPT-style generator (EXPERIMENTS §79): fingerprint + formula -> SAFE, warm start from safe-gpt.

  python scripts/make_gen_train.py --hours 7                       # first session on the corpus of casmi26-gen-corpus
  python scripts/make_gen_train.py --hours 8 --resume casmi26-gen-train   # next session from the last snapshot of that kernel

Code is the authors' (github.com/VIKI623/MS-GPT, Apache-2.0, pinned commit), run only inside the kernel; 2xT4 with torchrun.
A session stops itself before the limit; the last snapshot and best_mlm.pt stay in the output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "ec032f87dcaa54c6380176c2f959e11335440ae5"

CELL = r'''import glob, json, os, shutil, subprocess, sys, time
W, T = '/kaggle/working', '/kaggle/temp'
HOURS, RESUME, COMMIT = {hours}, {resume!r}, {commit!r}
t0 = time.time()
def sh(*a, check=True, **k):
    r = subprocess.run(a, capture_output=True, text=True, **k)
    print('$', ' '.join(map(str, a))[:140], '->', r.returncode, round(time.time() - t0), r.stderr[-1500:] if r.returncode else '', flush=True)
    if r.returncode and check:
        raise SystemExit('step failed')
    return r
sh('git', 'clone', 'https://github.com/VIKI623/MS-GPT.git', T + '/msgpt')
sh('git', '-C', T + '/msgpt', 'checkout', COMMIT)
sh(sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'safe-mol==0.1.14', 'datamol', 'omegaconf', 'huggingface_hub', 'wandb', 'peft==0.19.1')
from huggingface_hub import snapshot_download
ck = snapshot_download('datamol-io/safe-gpt', local_dir=T + '/safe_gpt')
shards = sorted(glob.glob('/kaggle/input/**/corpus/train/shard_*.parquet', recursive=True))
assert shards, 'no corpus shards'
os.makedirs(T + '/corpus/train', exist_ok=True)
for p in shards:
    shutil.copy(p, T + '/corpus/train/' + os.path.basename(p))
print('corpus shards', len(glob.glob(T + '/corpus/train/shard_*.parquet')), round(time.time() - t0), flush=True)
resume = None
if RESUME:
    snaps = sorted(glob.glob('/kaggle/input/**/ckpt/mlm_training_step_*.pt', recursive=True), key=lambda p: int(p.rsplit('_', 1)[1][:-3]))
    assert snaps, 'no snapshot to resume from'
    resume = snaps[-1]
    print('resume from', resume, flush=True)
cfg = f"""tokenizer_path: {{ck}}
model:
  d_model: 768
  n_layers: 12
  n_heads: 12
  fp_bits: 4096
  fp_encoder_layers: 2
  cross_attn_every_n: 2
  max_seq_len: 256
  dropout: 0.1
data:
  preprocessed_dir: {{T}}/corpus
  format: arrow
  formula_grouped: true
  mix_formula_remainders: false
  validation_split: null
training:
  safe_gpt_path: {{ck}}
  warm_start_safe_gpt: true
  seed: 42
  tf32: false
  batch_size: 64
  gradient_accumulation_steps: 1
  max_epochs: 1
  max_steps: null
  lr: 3.0e-4
  weight_decay: 0.01
  betas: [0.9, 0.95]
  warmup_steps: 2000
  max_grad_norm: 1.0
  num_workers: 2
  log_interval: 200
  save_interval: 3000
  eval_interval: 0
  output_dir: {{W}}/ckpt
  output_name: gen_mlm.pt
  wandb_project: null
  run_name: null
"""
open(T + '/train.yaml', 'w').write(cfg)
env = dict(os.environ, PYTHONPATH=T + '/msgpt/src', WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false')
left = int(HOURS * 3600 - (time.time() - t0) - 900)
cmd = ['timeout', str(left), 'torchrun', '--nproc_per_node=2', T + '/msgpt/scripts/pretrain_mlm.py', '--config', T + '/train.yaml'] + (['--resume', resume] if resume else [])
p = subprocess.run(cmd, capture_output=True, text=True, cwd=T + '/msgpt', env=env)
open(W + '/train_stdout.txt', 'w').write(p.stdout[-300000:])
open(W + '/train_stderr.txt', 'w').write(p.stderr[-300000:])
steps = [l for l in p.stdout.splitlines() if l.startswith('Step ')]
info = dict(rc=p.returncode, seconds=round(time.time() - t0), last=steps[-5:], snapshots=sorted(os.path.basename(x) for x in glob.glob(W + '/ckpt/*.pt')), resume=resume)
json.dump(info, open(W + '/gen_train_info.json', 'w'), indent=1)
print('GEN-TRAIN', json.dumps(info), flush=True)
print(p.stdout[-2500:], p.stderr[-2500:], flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--resume", default=None, help="slug of the previous training kernel; its ckpt/ snapshots are the input")
    ap.add_argument("--slug", default="casmi26-gen-train")
    a = ap.parse_args()
    src = CELL.format(hours=a.hours, resume=a.resume, commit=COMMIT)
    compile(src, "cell", "exec")
    d = ROOT / "artifacts" / "kaggle" / (a.slug.replace("-", "_") + "_kernel")
    d.mkdir(exist_ok=True)
    nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=5)
    (d / f"{a.slug}.ipynb").write_text(json.dumps(nb))
    ks = [f"kratosyan/casmi26-gen-corpus-p{k}" for k in range(4)] + ([f"kratosyan/{a.resume}"] if a.resume else [])
    (d / "kernel-metadata.json").write_text(json.dumps(dict(id=f"kratosyan/{a.slug}", title=a.slug, code_file=f"{a.slug}.ipynb", language="python", kernel_type="notebook",
                                                            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
                                                            kernel_sources=ks, model_sources=[], machine_shape="NvidiaTeslaT4"), indent=1))
    print(d)


if __name__ == "__main__":
    main()
