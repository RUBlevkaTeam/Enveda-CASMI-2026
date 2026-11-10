# Environment of the local generator training on /mnt/raid/ashot/gen (EXPERIMENTS §79). Source it: . scripts/gen_local_env.sh
# Everything heavy lives on the RAID: the root disk is nearly full, and RAM is not used for data.
export GEN=/mnt/raid/ashot/gen
export PIP_CACHE_DIR=$GEN/cache/pip TMPDIR=$GEN/tmp HF_HOME=$GEN/cache/hf XDG_CACHE_HOME=$GEN/cache \
       TRITON_CACHE_DIR=$GEN/cache/triton TORCHINDUCTOR_CACHE_DIR=$GEN/cache/inductor MPLCONFIGDIR=$GEN/cache/mpl \
       WANDB_MODE=disabled WANDB_DIR=$GEN/tmp TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MSGPT_COMMIT=ec032f87dcaa54c6380176c2f959e11335440ae5
mkdir -p $GEN/tmp $GEN/cache/pip $GEN/cache/hf $GEN/src $GEN/data $GEN/ckpt $GEN/logs
