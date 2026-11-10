"""Local training of our generator on the two RTX 3060 (EXPERIMENTS §79): MS-GPT code at the pinned commit, our corpus, warm start from safe-gpt.

  python3 scripts/gen_train_local.py --smoke              # 300 steps on both GPUs: speed and memory, own output dir
  python3 scripts/gen_train_local.py                      # full run, detached (survives the session), log in $GEN/logs
  python3 scripts/gen_train_local.py --resume             # continue from the last snapshot in $GEN/ckpt/run1

Setup first: bash scripts/gen_local_setup.sh all. bf16 autocast as in the authors' script (Ampere supports it; T4 does not).
Batch 16 per GPU x accumulation 4 x 2 GPUs = 128 molecules per step: batch 32 ran out of memory next to the services already on the cards.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = Path("/mnt/raid/ashot/gen")

CFG = """tokenizer_path: {gen}/safe_gpt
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
  preprocessed_dir: {gen}/data/corpus
  format: arrow
  formula_grouped: true
  mix_formula_remainders: false
  validation_split: null
training:
  safe_gpt_path: {gen}/safe_gpt
  warm_start_safe_gpt: true
  seed: 42
  tf32: true
  batch_size: {batch}
  gradient_accumulation_steps: {accum}
  max_epochs: {epochs}
  max_steps: {max_steps}
  lr: 3.0e-4
  weight_decay: 0.01
  betas: [0.9, 0.95]
  warmup_steps: 2000
  max_grad_norm: 1.0
  num_workers: {workers}
  log_interval: 100
  save_interval: {save}
  eval_interval: 0
  output_dir: {out}
  output_name: gen_mlm.pt
  wandb_project: null
  run_name: null
"""


def env() -> dict:
    out = subprocess.run(["bash", "-c", f". {ROOT}/scripts/gen_local_env.sh && env -0"], capture_output=True, check=True).stdout
    e = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    e.update(PYTHONPATH=str(GEN / "src/msgpt/src"), CUDA_VISIBLE_DEVICES="0,1", NCCL_P2P_DISABLE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run", default="run1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run = "smoke" if a.smoke else a.run
    out = GEN / "ckpt" / run
    out.mkdir(parents=True, exist_ok=True)
    cfg = CFG.format(gen=GEN, batch=a.batch, accum=a.accum, workers=a.workers, epochs=1 if a.smoke else a.epochs,
                     max_steps=300 if a.smoke else "null", save=300 if a.smoke else 4000, out=out)
    (out / "train.yaml").write_text(cfg)
    cmd = [str(GEN / "venv/bin/torchrun"), "--standalone", "--nproc_per_node=2", str(GEN / "src/msgpt/scripts/pretrain_mlm.py"), "--config", str(out / "train.yaml")]
    if a.resume:
        snaps = sorted(glob.glob(str(out / "mlm_training_step_*.pt")), key=lambda p: int(p.rsplit("_", 1)[1][:-3]))
        assert snaps, f"no snapshot in {out}"
        cmd += ["--resume", snaps[-1]]
        print("resume from", snaps[-1])
    log = GEN / "logs" / f"{run}.log"
    with open(log, "a") as fh:
        fh.write(f"\n=== {' '.join(cmd)}\n")
        fh.flush()
        if a.smoke:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=GEN / "src/msgpt", env=env())
            print("smoke rc", r.returncode, "log", log)
        else:
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=GEN / "src/msgpt", env=env(), start_new_session=True)
            (out / "pid").write_text(str(p.pid))
            print("started pid", p.pid, "log", log)


if __name__ == "__main__":
    main()
