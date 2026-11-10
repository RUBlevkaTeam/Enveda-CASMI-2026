#!/usr/bin/env bash
# One-time setup of the local generator training (EXPERIMENTS §79): venv with the authors' pins, MS-GPT code at the pinned
# commit, safe-gpt weights, and the corpus from the four casmi26-gen-corpus-pK kernels. All on /mnt/raid/ashot/gen.
#   bash scripts/gen_local_setup.sh env | code | weights | corpus | all
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/scripts/gen_local_env.sh"
step_env() {
  [ -x $GEN/venv/bin/python ] || python3.12 -m venv $GEN/venv
  $GEN/venv/bin/pip install -q --upgrade pip
  $GEN/venv/bin/pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  $GEN/venv/bin/pip install -q transformers==4.57.6 peft==0.19.1 safe-mol==0.1.14 datamol rdkit "numpy<2.3" pandas pyarrow omegaconf tqdm wandb huggingface_hub
  $GEN/venv/bin/python -c "import torch, transformers, safe; print('env', torch.__version__, torch.cuda.device_count(), transformers.__version__)"
}
step_code() {
  [ -d $GEN/src/msgpt/.git ] || git clone -q https://github.com/VIKI623/MS-GPT.git $GEN/src/msgpt
  git -C $GEN/src/msgpt checkout -q $MSGPT_COMMIT
  git -C $GEN/src/msgpt log --oneline -1
}
step_weights() {
  $GEN/venv/bin/python -I -c "from huggingface_hub import snapshot_download; print(snapshot_download('datamol-io/safe-gpt', local_dir='$GEN/safe_gpt'))"
}
step_corpus() {
  mkdir -p $GEN/data/corpus/train
  for k in 0 1 2 3; do
    [ -f $GEN/data/dl/p$k/corpus_p$k.json ] || "$ROOT/.venv/bin/python" "$ROOT/scripts/kg_wait.py" call -- kernels output kratosyan/casmi26-gen-corpus-p$k -p $GEN/data/dl/p$k 2>&1 | grep -v -i outdated | tail -1
    for f in $GEN/data/dl/p$k/corpus/train/shard_p${k}_*.parquet; do [ -e "$f" ] && mv -n "$f" $GEN/data/corpus/train/; done
  done
  "$ROOT/.venv/bin/python" -I -c "
import glob, pyarrow.parquet as pq
fs = sorted(glob.glob('$GEN/data/corpus/train/shard_*.parquet'))
print('corpus', len(fs), 'shards', sum(pq.read_metadata(f).num_rows for f in fs), 'rows', pq.read_schema(fs[0]).names)"
}
case "${1:-all}" in
  env) step_env ;; code) step_code ;; weights) step_weights ;; corpus) step_corpus ;;
  all) step_code; step_corpus; step_env; step_weights ;;
esac
