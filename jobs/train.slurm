#!/bin/bash -l
# ============================================================================
#  Generic GPU job for the NHR@FAU GPU clusters (TinyGPU by default; Alex by
#  switching config.env). Submitted by the driver as:
#     sbatch train.slurm <diffsim|phaseapt> <project_root>
#  Resource flags (--gres/--cpus-per-task/--time/--constraint) are passed on the
#  sbatch command line by the driver and OVERRIDE the defaults below.
# ============================================================================
#SBATCH --job-name=hpc_train
#SBATCH --gres=gpu:rtx3080:1        # TinyGPU RTX 3080 (driver's --gres overrides this)
#SBATCH --cpus-per-task=8           # data-loading threads (driver's --cpus-per-task overrides)
#SBATCH --time=24:00:00             # wall-clock limit (TinyGPU & Alex cap at 24h)
#SBATCH --output=../logs/%x_%j.out  # %x = job name, %j = job id (cwd = code/)
#SBATCH --error=../logs/%x_%j.err
#SBATCH --export=NONE               # start from a clean environment
unset SLURM_EXPORT_ENV

set -euo pipefail

MODEL="${1:?Usage: sbatch train.slurm <diffsim|phaseapt> [project_root]}"
# Project root is passed by the driver (env vars are dropped by --export=NONE).
PROJ="${2:-$WORK/hpc_job}"

# ---- software environment --------------------------------------------------
module add python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpc_train            # built once via scripts/build_env.sh

# Compute nodes reach the internet ONLY through the proxy. Training usually
# needs no internet, but uncomment if your code downloads weights/datasets.
# export http_proxy=http://proxy.nhr.fau.de:80
# export https_proxy=http://proxy.nhr.fau.de:80

# ---- CPU threads: match what SLURM actually allocated ----------------------
# Without --cpus-per-task, SLURM_CPUS_PER_TASK is unset; fall back to the cores
# SLURM gave us on this node, then to nproc. Avoids over/under-subscription.
THREADS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUM_WORKERS="$THREADS"        # PyTorch: DataLoader(num_workers=int(os.environ["NUM_WORKERS"]))

# ---- paths -----------------------------------------------------------------
DATA="$PROJ/data/$MODEL"
# Output layout:
#   phaseapt -> results/phaseapt/<experiment>/<dataset>/  (manuscript_run writes the exact path).
#     $3 = experiment key (e.g. 01_in_distribution_train), $4 = dataset (e.g. tapsim_1),
#     $5 = extra flags passed through to the benchmark (e.g. --quick for a 2+2-epoch smoke test).
#   diffsim / other -> results/<model>/job_<id>/.
if [ "$MODEL" = "phaseapt" ]; then
  EXPERIMENT="${3:?phaseapt needs an experiment key as arg 3 (e.g. 01_in_distribution_train)}"
  DATASET="${4:-}"
  PA_EXTRA="${5:-}"
  OUT_BASE="$PROJ/results/$MODEL"
  if [ -n "$DATASET" ]; then OUT="$OUT_BASE/$EXPERIMENT/$DATASET"; else OUT="$OUT_BASE/$EXPERIMENT"; fi
else
  OUT="$PROJ/results/$MODEL/job_${SLURM_JOB_ID}"
fi
mkdir -p "$OUT"

# OPTIONAL (opt-in): stage the dataset onto fast node-local NVMe ($TMPDIR) for
# I/O-heavy training. $TMPDIR is wiped when the job ends. Enable by uncommenting
# the next line (or exporting STAGE_TO_TMPDIR=1 before submitting).
# STAGE_TO_TMPDIR=1
if [[ "${STAGE_TO_TMPDIR:-0}" == "1" && -d "$DATA" ]]; then
  need_kb=$(du -sk "$DATA" | awk '{print $1}')
  free_kb=$(df -Pk "$TMPDIR" | awk 'NR==2{print $4}')
  if (( free_kb > need_kb * 11 / 10 )); then          # require ~10% headroom
    echo " Staging dataset -> \$TMPDIR (${need_kb} KB) ..."
    rsync -a --info=progress2 "$DATA/" "$TMPDIR/$MODEL/"
    DATA="$TMPDIR/$MODEL"
  else
    echo " WARNING: not enough \$TMPDIR space (need ${need_kb} KB, free ${free_kb} KB) -- using $DATA"
  fi
fi

echo "=============================================================="
echo " Model      : $MODEL"
echo " Node       : $(hostname)"
echo " Job ID     : $SLURM_JOB_ID"
echo " Data dir   : $DATA"
echo " Output dir : $OUT"
echo " GPU(s)     :"
nvidia-smi -L
echo "=============================================================="

# ---- launch the right model ------------------------------------------------
# Use `srun` so the process is correctly placed in the allocation.
# >>> REPLACE the python lines below with your real entry points. <<<
case "$MODEL" in
  diffsim)
    # diffsim model code is synced to $PROJ/code/diffsim by the driver when
    # DIFFSIM_REPO is set in config.env (mirrors the phaseapt setup). Fail loudly
    # rather than calling a script that does not exist.
    DIFFSIM_DIR="$PROJ/code/diffsim"
    if [[ ! -d "$DIFFSIM_DIR" ]]; then
      echo "ERROR: diffsim code not found at $DIFFSIM_DIR." >&2
      echo "       Set DIFFSIM_REPO in config.env so the driver syncs it, then" >&2
      echo "       edit the entrypoint below to match diffsim's real CLI." >&2
      exit 1
    fi
    export PYTHONPATH="$DIFFSIM_DIR:${PYTHONPATH:-}"
    cd "$DIFFSIM_DIR"
    # >>> EDIT: replace with diffsim's real entrypoint <<<
    srun python -u -m diffsim.train --data "$DATA" --out "$OUT"
    ;;
  phaseapt)
    # phaseapt model code is synced to $PROJ/code/phaseapt by the driver.
    export PYTHONPATH="$PROJ/code/phaseapt:${PYTHONPATH:-}"
    export APT_DATA_ROOT="$DATA"                       # dataset registry root (staged data)
    cd "$PROJ/code/phaseapt"
    # Full default run -- everything inline: visual artifacts (3D HTML, rotation GIFs, confusion,
    # mid-slice), two-class + three-class interface, multi-class chemistry head, model checkpoint,
    # and _resume/ artifacts. One experiment/dataset per job -> results/phaseapt/<experiment>/<dataset>/.
    srun python -u -m runs.manuscript_run \
         --experiment "$EXPERIMENT" ${DATASET:+--dataset "$DATASET"} \
         --data "$DATA" --out-base "$OUT_BASE" $PA_EXTRA
    ;;
  *)
    echo "Unknown model: $MODEL" >&2; exit 1 ;;
esac

echo "Job finished. Results written to $OUT"
