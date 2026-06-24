#!/bin/bash -l
# ============================================================================
#  Generic GPU training/simulation job for the Alex cluster (NHR@FAU).
#  Submitted by the driver as:  sbatch train.slurm <diffsim|phaseapt>
#  Resource flags (--gres/--time/--constraint) are passed on the sbatch
#  command line by the driver and OVERRIDE the defaults below.
# ============================================================================
#SBATCH --job-name=hpc_train
#SBATCH --gres=gpu:rtx3080:1        # TinyGPU RTX 3080 (driver's --gres overrides this)
#SBATCH --time=24:00:00             # max walltime on Alex is 24:00:00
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

# ---- paths -----------------------------------------------------------------
DATA="$PROJ/data/$MODEL"
OUT="$PROJ/results/$MODEL/job_${SLURM_JOB_ID}"
mkdir -p "$OUT"

# OPTIONAL: stage the dataset onto fast node-local NVMe ($TMPDIR) for
# I/O-heavy training. $TMPDIR is wiped when the job ends.
# cp -r "$DATA" "$TMPDIR/$MODEL" && DATA="$TMPDIR/$MODEL"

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
    srun python -u diffsim_train.py  --data "$DATA" --out "$OUT"
    ;;
  phaseapt)
    # phaseapt model code is synced to $PROJ/code/phaseapt by the driver.
    export PYTHONPATH="$PROJ/code/phaseapt:${PYTHONPATH:-}"
    export APT_DATA_ROOT="$DATA"                       # dataset registry root (staged data)
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
    cd "$PROJ/code/phaseapt"
    # $3 = manuscript run name (default sim_benchmark); $4 = extra flags passed
    # through to the run (e.g. "--quick" for a 2+2-epoch smoke). The driver passes
    # neither, so a plain driver run does the FULL sim_benchmark.
    PA_RUN="${3:-sim_benchmark}"
    PA_EXTRA="${4:-}"
    # One entry: TRAIN (compute only: saves results + model) THEN VISUALIZE,
    # everything under $OUT so the driver brings it home.
    srun python -u -m clustering_runs.entrypoints.manuscript_run \
         --data "$DATA" --out "$OUT" --run "$PA_RUN" $PA_EXTRA
    ;;
  *)
    echo "Unknown model: $MODEL" >&2; exit 1 ;;
esac

echo "Job finished. Results written to $OUT"
