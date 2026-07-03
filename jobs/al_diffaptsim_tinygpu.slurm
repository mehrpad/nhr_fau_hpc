#!/bin/bash -l
# ============================================================================
#  TinyGPU variant: 12 pure-Al tips -> DiffAPTsim "= modified TAPSim"
#  (--mode tapsim --deform), full-tip-to-exhaustion, checkpoint + auto-resubmit.
#
#  TinyGPU requires a GPU per job, so we request one and use --precond gpu
#  (faster than CPU amg, and uses the allocation). 24h walltime cap -> the
#  resubmit chain continues a full tip across several jobs from the checkpoint.
#
#  Submit with the TinyGPU wrapper:
#      sbatch.tinygpu jobs/al_diffaptsim_tinygpu.slurm
#  Watch:  squeue.tinygpu -u $USER     |     sacct.tinygpu -X --starttime today -u $USER
# ============================================================================
#SBATCH --job-name=al_diffapt
#SBATCH --array=0-11                 # 12 Al tips
#SBATCH --gres=gpu:rtx3080:1         # TinyGPU requires a GPU (also: rtx2080ti / v100 / a100)
#SBATCH --cpus-per-task=8            # ~cores per GPU on TinyGPU
#SBATCH --time=24:00:00             # TinyGPU cap (resubmit chain covers full tip)
#SBATCH --output=../logs/%x_tip%a_%j.out
#SBATCH --error=../logs/%x_tip%a_%j.err
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail

# ---- which tip (array index -> tip basename) -------------------------------
TIPS=(
  Al_pure_20x20x70_normal  Al_pure_20x20x70_rot08.6_1  Al_pure_20x20x70_rot18.1_2  Al_pure_20x20x70_rot20.7_3
  Al_pure_25x25x50_normal  Al_pure_25x25x50_rot12.2_2  Al_pure_25x25x50_rot17.8_1  Al_pure_25x25x50_rot29.1_3
  Al_pure_30x30x50_normal  Al_pure_30x30x50_rot23.2_1  Al_pure_30x30x50_rot25.2_3  Al_pure_30x30x50_rot28.2_2
)
TIP="${TIPS[$SLURM_ARRAY_TASK_ID]}"
MAX_RESUBMIT=6                       # bounded resume chain (full tip ~17-55h => up to ~3 x 24h jobs)
RESUB="${RESUB:-0}"

# ---- environment -----------------------------------------------------------
module add python 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate al_diffapt            # built by scripts/build_al_env.sh (includes cupy for --precond gpu)
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# ---- paths -----------------------------------------------------------------
PROJ="${WORK}/hpc_job"
CODE="$PROJ/code/diffaptsim"
DATA="$PROJ/data/al"
OUT="$PROJ/results/al/$TIP"
mkdir -p "$OUT" "$PROJ/logs"
NATOMS="$(head -1 "$DATA/$TIP.txt" | awk '{print $2}')"
echo "=== tip $SLURM_ARRAY_TASK_ID : $TIP ($NATOMS atoms) | resubmit $RESUB | $(hostname) ==="
nvidia-smi -L || true

# ---- 1. TAPSim C++ mesh (once per tip) -------------------------------------
if [ ! -f "$OUT/sampleMesh.bin" ]; then
  echo "[mesh] meshgen $TIP ..."
  ( cd "$OUT" && cp "$DATA/meshgen.ini" . \
    && "$CODE/tapsim/bin/meshgen" "$DATA/$TIP.txt" sampleMesh.bin --create-config-template=_auto.cfg )
fi

# ---- 2. DiffAPTsim = modified TAPSim (GPU field solve, resume-capable) ------
cd "$CODE"
set +e
python examples/full_tip_run.py "$OUT" \
  --node "$OUT/sampleMesh.bin" --mesh input \
  --cfg "$DATA/Al.cfg" --mode tapsim --deform --precond gpu \
  --name "$TIP" --chunk 5000 --max-events "$NATOMS"
RC=$?
set -e

# ---- 3. resubmit if not finished (24h walltime hit) ------------------------
DONE_EV="$(tail -1 "$OUT/${TIP}_fulltip.csv" 2>/dev/null | cut -d, -f1 || echo 0)"
if [ "${DONE_EV:-0}" -ge "$((NATOMS - 5000))" ] || [ "$RC" -eq 0 ]; then
  echo "=== $TIP COMPLETE at $DONE_EV / $NATOMS events ==="
elif [ "$RESUB" -lt "$MAX_RESUBMIT" ]; then
  echo "=== $TIP at $DONE_EV ev, walltime hit -> resubmitting (chain $((RESUB+1))) ==="
  sbatch.tinygpu --export=ALL,RESUB=$((RESUB+1)) --array="$SLURM_ARRAY_TASK_ID" "$0"
else
  echo "=== $TIP stopped at $DONE_EV ev after $MAX_RESUBMIT resubmits (raise MAX_RESUBMIT) ==="
fi
