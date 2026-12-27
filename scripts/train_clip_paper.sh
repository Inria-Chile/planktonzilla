#!/bin/bash
#SBATCH --job-name=pz_train_clip
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --time=15:00:00
#SBATCH --output=logs/%x_%j.out

# One of the four contrastive CLIP fine-tunings of the paper (arXiv:2606.00080, Table 5), on
# the allocation of the authors' launcher: 16 nodes of 4 GPUs, 256 images per GPU, which is the
# global batch of 16,384 the paper gives. From the root of the repository:
#
#   mkdir -p logs   # SLURM does not create it, and a job that cannot open its output dies silently
#   sbatch <options of your site> scripts/train_clip_paper.sh clip_pretrain=paper_vit_b16_openai
#   sbatch <options of your site> scripts/train_clip_paper.sh clip_pretrain=paper_vit_b16_bioclip
#   sbatch <options of your site> scripts/train_clip_paper.sh clip_pretrain=paper_vit_l14_laion2b
#   sbatch <options of your site> scripts/train_clip_paper.sh clip_pretrain=paper_vit_l14_bioclip2
#
# The arguments are Hydra overrides of configs/train_clip.yaml, passed on to pz_train_clip
# (planktonzilla/clip_train/hydra_main.py). Besides the member of configs/clip_pretrain/:
# shards_dir=<directory> when the shards are not where `pz_paper export-clip` writes them by
# default (data/paper/clip, or $PZ_PAPER_ROOT/clip when that variable is set, for the job as
# for the export), and clip_pretrain.resume=latest to continue an interrupted run (without it,
# a run whose directory exists is refused).
#
# Nothing here belongs to a site. The account, the partition, the QOS and the kind of GPU go on
# the sbatch command line, which also overrides the #SBATCH lines above (number of nodes, GPUs
# per node, time limit). The software environment is set up by the file PZ_ENV_SETUP names, if
# any: module loads, activation of the virtual environment.
#
# On another number of GPUs the batch size per GPU follows from the allocation, so that the
# global batch stays 16,384: 512 on 32 GPUs, 2048 on 8. Where that does not fit in memory,
# accumulate instead, e.g. on 8 GPUs
#
#   clip_pretrain.batch_size=512 clip_pretrain.accum_freq=4
#
# pz_train_clip refuses a combination that does not give 16,384 and names one that does.
#
# The compute nodes are taken to have no outbound network. The starting weights must already be
# in the Hugging Face cache (HF_HUB_OFFLINE=0 lets the job download them): pz_train_clip refuses
# to start a model named by a Hub repo (the two BioCLIP members) whose weights it cannot read,
# which open_clip would train from random weights. wandb writes locally (`wandb sync`
# afterwards; WANDB_MODE=online logs live). For TensorBoard instead of wandb:
# tracking.use_wandb=false tracking.use_tensorboard=true, once tensorboard is installed in the
# environment of the job (`uv pip install tensorboard`): it is not a dependency of the project,
# and pz_train_clip refuses the launch without it.

set -euo pipefail

# One job trains one member. Without a member the front-end would train its default one, which
# is none of the paper's; of two it would keep the last and say nothing of the other.
members=0
appended=0
for argument in "$@"; do
  if [[ "$argument" == clip_pretrain=* ]]; then
    members=$(( members + 1 ))
  elif [[ "$argument" == +clip_pretrain=* ]]; then
    # `+clip_pretrain=<member>` beside a plain one is dropped by Hydra without a word, and alone it is refused
    # by Hydra in every process of the job.
    appended=$(( appended + 1 ))
  fi
done
if (( members != 1 || appended != 0 )); then
  echo "usage: sbatch scripts/train_clip_paper.sh clip_pretrain=<member of configs/clip_pretrain> [overrides]" >&2
  echo "       one member a job, written without a plus: $(( members + appended )) were given." >&2
  exit 2
fi

# The global batch of the paper; configs/clip_pretrain/paper.yaml holds it as global_batch_size,
# and pz_train_clip checks the launch against that one.
GLOBAL_BATCH=16384
NODES="${SLURM_JOB_NUM_NODES:?this script is a SLURM batch script: submit it with sbatch}"
GPUS_PER_NODE="${PZ_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}"
GPUS=$(( NODES * GPUS_PER_NODE ))
if (( GLOBAL_BATCH % GPUS != 0 )); then
  echo "error: $GPUS GPUs ($NODES nodes of $GPUS_PER_NODE) do not divide the global batch of $GLOBAL_BATCH." >&2
  exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${PZ_ENV_SETUP:-}" ]]; then
  # Module and activation scripts read variables that are not set.
  set +u
  # shellcheck source=/dev/null
  source "$PZ_ENV_SETUP"
  set -u
fi

# As in the authors' launcher (scripts/train_clip.sh).
export TORCH_DISTRIBUTED_TIMEOUT=7200
export NCCL_TIMEOUT=7200
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# The first node of the allocation. sed reads the whole list: `head -n 1` would close the pipe
# on scontrol, which pipefail then takes for a failure of the script.
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n 1p)

# In SLURM 22.05 and 23.02 srun does not take --cpus-per-task from the batch script: it reads
# SRUN_CPUS_PER_TASK there, and not SLURM_CPUS_PER_TASK as the releases before and since do.
# Without it the step asks for one CPU a task, and where the cluster binds a task to its CPUs,
# the training processes of a node and all their data loaders share that one. A value that is
# set already (by the site, or on purpose) is kept.
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
  export SRUN_CPUS_PER_TASK="${SRUN_CPUS_PER_TASK:-$SLURM_CPUS_PER_TASK}"
fi

# One torchrun per node, each starting one process per GPU. --kill-on-bad-exit ends the step
# as soon as a node fails, e.g. on a launch that pz_train_clip refuses.
srun --kill-on-bad-exit=1 torchrun \
  --nproc_per_node="$GPUS_PER_NODE" \
  --nnodes="$NODES" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:29501" \
  -m planktonzilla.clip_train.hydra_main \
  tracking.use_wandb=true \
  "clip_pretrain.batch_size=$(( GLOBAL_BATCH / GPUS ))" \
  "$@"
