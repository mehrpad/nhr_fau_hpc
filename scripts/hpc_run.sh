#!/usr/bin/env bash
# ============================================================================
#  Drive a GPU training/simulation job on NHR@FAU Alex from your PC.
#
#    1. sync your code to the cluster
#    2. copy the dataset ONLY IF it is not already on the cluster
#    3. submit the SLURM job and wait until it finishes
#    4. copy the results back to your PC
#
#  Usage:
#    scripts/hpc_run.sh <diffsim|phaseapt> [--time HH:MM:SS] \
#                       [--gres gpu:a100:1] [--constraint a100_80]
#
#  Requirements: ssh + rsync on PATH, and ~/.ssh/config configured
#  (see ssh/config.example). Best for large datasets (resumable transfers).
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$REPO_ROOT/config.env"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"; SQUEUE_CMD="${SQUEUE_CMD:-squeue}"; SACCT_CMD="${SACCT_CMD:-sacct}"

MODEL="${1:-}"
case "$MODEL" in
  diffsim|phaseapt) shift ;;
  *) echo "Usage: $0 <diffsim|phaseapt> [--time HH:MM:SS] [--gres SPEC] [--constraint a100_80]"; exit 1 ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --time)       WALLTIME="$2"; shift 2 ;;
    --gres)       GRES="$2"; shift 2 ;;
    --constraint) CONSTRAINT="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

echo ">> Resolving \$WORK on $LOGIN_HOST ..."
REMOTE_WORK="$(ssh "$LOGIN_HOST" 'echo $WORK')"
REMOTE_ROOT="$REMOTE_WORK/$REMOTE_SUBDIR"
echo "   remote project root: $REMOTE_ROOT"

echo ">> Creating remote directory layout ..."
ssh "$LOGIN_HOST" "mkdir -p '$REMOTE_ROOT/code' '$REMOTE_ROOT/data/$MODEL' '$REMOTE_ROOT/results/$MODEL' '$REMOTE_ROOT/logs'"

echo ">> Syncing code -> cluster (via $DATA_HOST) ..."
rsync -a --delete \
  --exclude '.git' --exclude 'data' --exclude 'results' \
  "$REPO_ROOT/" "$DATA_HOST:$REMOTE_ROOT/code/"

# ---- phaseapt model code lives OUTSIDE this repo: sync it to code/phaseapt ----
if [[ "$MODEL" == "phaseapt" && -n "${PHASEAPT_REPO:-}" ]]; then
  PHASEAPT_SRC="$(cd "$REPO_ROOT/$PHASEAPT_REPO" 2>/dev/null && pwd || echo "$PHASEAPT_REPO")"
  [[ -d "$PHASEAPT_SRC" ]] || { echo "ERROR: PHASEAPT_REPO '$PHASEAPT_SRC' not found."; exit 1; }
  echo ">> Syncing phaseapt code ($PHASEAPT_SRC) -> code/phaseapt ..."
  ssh "$LOGIN_HOST" "mkdir -p '$REMOTE_ROOT/code/phaseapt'"
  rsync -a --delete \
    --exclude '.git' --exclude 'data/' --exclude 'results/' --exclude 'tmp/' \
    --exclude '__pycache__' --exclude '*.pyc' --exclude '*.pt' --exclude '*.zip' \
    --exclude 'clustering/external' \
    "$PHASEAPT_SRC/" "$DATA_HOST:$REMOTE_ROOT/code/phaseapt/"
fi

# ---- copy dataset only if it is missing on the cluster ---------------------
echo ">> Checking dataset for '$MODEL' on the cluster ..."
COUNT="$(ssh "$LOGIN_HOST" "ls -A '$REMOTE_ROOT/data/$MODEL' 2>/dev/null | wc -l" | tr -d '[:space:]')"
if [[ "${COUNT:-0}" -gt 0 ]]; then
  echo "   dataset present ($COUNT entries) -> skipping upload."
else
  LOCAL_SRC="$REPO_ROOT/${LOCAL_DATA_DIR#./}/$MODEL"
  echo "   dataset missing -> uploading from $LOCAL_SRC ..."
  [[ -d "$LOCAL_SRC" ]] || { echo "ERROR: local dataset '$LOCAL_SRC' not found."; exit 1; }
  rsync -a --info=progress2 "$LOCAL_SRC/" "$DATA_HOST:$REMOTE_ROOT/data/$MODEL/"
fi

# ---- submit ----------------------------------------------------------------
CONSTRAINT_OPT=""
[[ -n "${CONSTRAINT:-}" ]] && CONSTRAINT_OPT="--constraint=$CONSTRAINT"

echo ">> Submitting SLURM job on $LOGIN_HOST ..."
JOBID="$(ssh "$LOGIN_HOST" "cd '$REMOTE_ROOT/code' && $SBATCH_CMD --parsable \
  --job-name='$MODEL' --gres='$GRES' --time='$WALLTIME' $CONSTRAINT_OPT \
  jobs/train.slurm '$MODEL' '$REMOTE_ROOT'")"
JOBID="${JOBID%%;*}"   # sbatch.tinygpu --parsable returns 'jobid;cluster'
echo "   submitted job $JOBID"

# ---- wait for completion ---------------------------------------------------
echo ">> Waiting for job $JOBID (polling every 60s; Ctrl-C is safe, job keeps running) ..."
while :; do
  STATE="$(ssh "$LOGIN_HOST" "$SQUEUE_CMD -j $JOBID -h -o %T" 2>/dev/null || true)"
  [[ -z "$STATE" ]] && break
  printf '\r   state: %-12s (%s)' "$STATE" "$(date +%H:%M:%S)"
  sleep 60
done
printf '\n'

FINAL="$(ssh "$LOGIN_HOST" "$SACCT_CMD -j $JOBID -n -o State -X" 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
echo "   final state: ${FINAL:-UNKNOWN}"

# ---- pull results + logs back ----------------------------------------------
DEST="$REPO_ROOT/${LOCAL_RESULTS_DIR#./}/$MODEL"
echo ">> Copying results back to $DEST ..."
mkdir -p "$DEST"
rsync -a "$DATA_HOST:$REMOTE_ROOT/results/$MODEL/" "$DEST/"
rsync -a "$DATA_HOST:$REMOTE_ROOT/logs/" "$DEST/logs/" || true

echo ">> Done. Results are in ${LOCAL_RESULTS_DIR}/$MODEL"
[[ "${FINAL:-}" == "COMPLETED" ]] || { echo "WARNING: job state was '${FINAL:-UNKNOWN}' -- inspect $DEST/logs"; exit 1; }
