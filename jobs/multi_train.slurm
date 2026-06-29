#!/bin/bash -l
# Generic multi-dataset curriculum-training job.
# Usage:  sbatch multi_train.slurm phaseapt <proj_root> <experiment> <combo_name> <train_datasets> [test_datasets]
#   <train_datasets>  comma-separated dataset keys to train on (curriculum order)
#   <test_datasets>   comma-separated keys for inference-only evaluation (optional)
#SBATCH --job-name=hpc_mtrain
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8
#SBATCH --time=23:59:00
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.err
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail

MODEL="${1:?Usage: sbatch multi_train.slurm <model> <proj_root> <experiment> <combo> <train_datasets> [test_datasets]}"
PROJ="${2:-$WORK/hpc_job}"
EXPERIMENT="${3:?experiment name required}"
COMBO="${4:?combo/run name required}"
TRAIN_DATASETS="${5:?train dataset keys required}"
TEST_DATASETS="${6:-}"

module add python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpc_train

THREADS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUM_WORKERS="$THREADS"

DATA="$PROJ/data/$MODEL"
export APT_DATA_ROOT="$DATA"
export PYTHONPATH="$PROJ/code/phaseapt:${PYTHONPATH:-}"

OUT="$PROJ/results/$MODEL/$EXPERIMENT/$COMBO"
mkdir -p "$OUT"

echo "=============================================================="
echo " Model      : $MODEL"
echo " Node       : $(hostname)"
echo " Job ID     : $SLURM_JOB_ID"
echo " Experiment : $EXPERIMENT / $COMBO"
echo " Train      : $TRAIN_DATASETS"
echo " Test       : ${TEST_DATASETS:-(none)}"
echo " Output     : $OUT"
nvidia-smi -L
echo "=============================================================="

cd "$PROJ/code/phaseapt"

ARGS=(
    --train-datasets "$TRAIN_DATASETS"
    --output-root "$OUT"
    --seed 42
    --pretrain-first 60 --finetune-first 80
    --pretrain-subsequent 5 --finetune-subsequent 20
)
[ -n "$TEST_DATASETS" ] && ARGS+=(--real-datasets "$TEST_DATASETS")

srun python -u -m clustering_runs.entrypoints.run_phaseapt_multi_train "${ARGS[@]}"
echo "Job finished. Results: $OUT"
