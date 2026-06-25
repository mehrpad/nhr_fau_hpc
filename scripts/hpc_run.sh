#!/usr/bin/env bash
# ============================================================================
#  Drive a GPU training/simulation job on NHR@FAU (TinyGPU by default, Alex via
#  config.env) from your PC.
#
#    1. sync your code to the cluster
#    2. copy the dataset ONLY IF it is not already on the cluster
#    3. submit the SLURM job and wait until it finishes
#    4. copy the results back to your PC
#
#  Usage:
#    scripts/hpc_run.sh <diffsim|phaseapt> [--time HH:MM:SS] [--gres SPEC] \
#                       [--constraint a100_80] [--cpus-per-task N] [--dry-run]
#
#  Requirements: ssh + rsync on PATH, and ~/.ssh/config configured
#  (see ssh/config.example). Best for large datasets (resumable transfers).
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "$REPO_ROOT/config.env"
SBATCH_CMD="${SBATCH_CMD:-sbatch}"; SQUEUE_CMD="${SQUEUE_CMD:-squeue}"; SACCT_CMD="${SACCT_CMD:-sacct}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"; ENV_NAME="${ENV_NAME:-hpc_train}"
DRY_RUN=0

MODEL="${1:-}"
case "$MODEL" in
  diffsim|phaseapt) shift ;;
  *) echo "Usage: $0 <diffsim|phaseapt> [--time HH:MM:SS] [--gres SPEC] [--constraint a100_80] [--cpus-per-task N] [--dry-run]"; exit 1 ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --time)          WALLTIME="$2"; shift 2 ;;
    --gres)          GRES="$2"; shift 2 ;;
    --constraint)    CONSTRAINT="$2"; shift 2 ;;
    --cpus-per-task) CPUS_PER_TASK="$2"; shift 2 ;;
    --dry-run)       DRY_RUN=1; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

echo ">> Resolving \$WORK on $LOGIN_HOST ..."
REMOTE_WORK="$(ssh "$LOGIN_HOST" 'echo $WORK')"
REMOTE_ROOT="$REMOTE_WORK/$REMOTE_SUBDIR"
echo "   remote project root: $REMOTE_ROOT"

if [[ "$DRY_RUN" == "1" ]]; then
  echo ">> DRY RUN -- preflight checks (no changes will be made):"
  ok=1
  if ssh "$LOGIN_HOST" "command -v $SBATCH_CMD >/dev/null 2>&1"; then
    echo "   [ok]   scheduler '$SBATCH_CMD' available on $LOGIN_HOST"
  else echo "   [FAIL] '$SBATCH_CMD' not found on $LOGIN_HOST"; ok=0; fi
  if ssh "$LOGIN_HOST" "[ -d '$REMOTE_WORK/software/conda/envs/$ENV_NAME' ]"; then
    echo "   [ok]   conda env '$ENV_NAME' present"
  else echo "   [warn] conda env '$ENV_NAME' missing -- run scripts/build_env.sh"; fi
  LOCAL_SRC="$REPO_ROOT/${LOCAL_DATA_DIR#./}/$MODEL"
  R_CNT="$(ssh "$LOGIN_HOST" "find '$REMOTE_ROOT/data/$MODEL' -type f 2>/dev/null | wc -l" | tr -d '[:space:]')"
  if [[ -d "$LOCAL_SRC" ]]; then
    echo "   [ok]   local dataset: $(find "$LOCAL_SRC" -type f | wc -l | tr -d '[:space:]') files (remote has ${R_CNT:-0})"
  elif [[ "${R_CNT:-0}" -gt 0 ]]; then echo "   [ok]   no local dataset, remote has $R_CNT files"
  else echo "   [FAIL] no dataset locally ($LOCAL_SRC) or on the cluster"; ok=0; fi
  case "$MODEL" in
    phaseapt) { [[ -n "${PHASEAPT_REPO:-}" && -d "$REPO_ROOT/$PHASEAPT_REPO" ]] && echo "   [ok]   phaseapt repo: $PHASEAPT_REPO"; } || { echo "   [FAIL] PHASEAPT_REPO not set/found"; ok=0; } ;;
    diffsim)  { [[ -n "${DIFFSIM_REPO:-}"  && -d "$REPO_ROOT/$DIFFSIM_REPO"  ]] && echo "   [ok]   diffsim repo: $DIFFSIM_REPO"; }  || { echo "   [FAIL] DIFFSIM_REPO not set/found -- diffsim cannot run yet"; ok=0; } ;;
  esac
  if [[ "$ok" == "1" ]]; then echo ">> Dry run: READY"; exit 0; else echo ">> Dry run: NOT READY"; exit 1; fi
fi

echo ">> Creating remote directory layout ..."
ssh "$LOGIN_HOST" "mkdir -p '$REMOTE_ROOT/code' '$REMOTE_ROOT/data/$MODEL' '$REMOTE_ROOT/results/$MODEL' '$REMOTE_ROOT/logs'"

echo ">> Syncing code -> cluster (via $DATA_HOST) ..."
rsync -a --delete --exclude-from "$REPO_ROOT/scripts/sync-exclude.txt" \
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

# ---- diffsim model code (optional, set DIFFSIM_REPO): sync to code/diffsim ----
if [[ "$MODEL" == "diffsim" && -n "${DIFFSIM_REPO:-}" ]]; then
  DIFFSIM_SRC="$(cd "$REPO_ROOT/$DIFFSIM_REPO" 2>/dev/null && pwd || echo "$DIFFSIM_REPO")"
  [[ -d "$DIFFSIM_SRC" ]] || { echo "ERROR: DIFFSIM_REPO '$DIFFSIM_SRC' not found."; exit 1; }
  echo ">> Syncing diffsim code ($DIFFSIM_SRC) -> code/diffsim ..."
  ssh "$LOGIN_HOST" "mkdir -p '$REMOTE_ROOT/code/diffsim'"
  rsync -a --delete --exclude-from "$REPO_ROOT/scripts/sync-exclude.txt" \
    "$DIFFSIM_SRC/" "$DATA_HOST:$REMOTE_ROOT/code/diffsim/"
fi

# ---- dataset: make the cluster copy match the local copy -------------------
# rsync only transfers missing/changed files, so this is "copy only if needed"
# while still repairing partial/stale uploads (a bare presence check cannot).
# Set VERIFY_CHECKSUM=1 to compare by content (slower) instead of size+mtime.
echo ">> Reconciling dataset for '$MODEL' on the cluster ..."
LOCAL_SRC="$REPO_ROOT/${LOCAL_DATA_DIR#./}/$MODEL"
R_CNT="$(ssh "$LOGIN_HOST" "find '$REMOTE_ROOT/data/$MODEL' -type f 2>/dev/null | wc -l" | tr -d '[:space:]')"
R_CNT="${R_CNT:-0}"
if [[ -d "$LOCAL_SRC" ]]; then
  RSYNC_OPTS=(-a --info=progress2)
  [[ "${VERIFY_CHECKSUM:-0}" == "1" ]] && RSYNC_OPTS+=(--checksum)
  echo "   syncing local dataset -> cluster (remote had $R_CNT files) ..."
  rsync "${RSYNC_OPTS[@]}" "$LOCAL_SRC/" "$DATA_HOST:$REMOTE_ROOT/data/$MODEL/"
elif [[ "$R_CNT" -gt 0 ]]; then
  echo "   no local dataset, but cluster already has $R_CNT files -> using remote as-is."
else
  echo "ERROR: no local dataset at '$LOCAL_SRC' and none on the cluster."; exit 1
fi

# ---- submit ----------------------------------------------------------------
CONSTRAINT_OPT=""
[[ -n "${CONSTRAINT:-}" ]] && CONSTRAINT_OPT="--constraint=$CONSTRAINT"

echo ">> Submitting SLURM job on $LOGIN_HOST ..."
JOBID="$(ssh "$LOGIN_HOST" "cd '$REMOTE_ROOT/code' && $SBATCH_CMD --parsable \
  --job-name='$MODEL' --gres='$GRES' --cpus-per-task='$CPUS_PER_TASK' \
  --time='$WALLTIME' $CONSTRAINT_OPT \
  jobs/train.slurm '$MODEL' '$REMOTE_ROOT'")"
JOBID="${JOBID%%;*}"   # sbatch.tinygpu --parsable returns 'jobid;cluster'
echo "   submitted job $JOBID"

# ---- wait for completion ---------------------------------------------------
echo ">> Waiting for job $JOBID (polling every 180s, fault-tolerant; csnhr throttles frequent SSH). Ctrl-C is safe -- the job keeps running."
miss=0
while :; do
  sleep 180
  if STATE="$(ssh "$LOGIN_HOST" "$SQUEUE_CMD -j $JOBID -h -o %T" 2>/dev/null)"; then
    miss=0
    STATE="$(printf '%s' "$STATE" | tr -d '[:space:]')"
    [[ -z "$STATE" ]] && break        # success + empty => no longer queued => finished
    printf '   state: %-12s (%s)\n' "$STATE" "$(date +%H:%M:%S)"
  else
    # squeue failed: transient network issue OR the job already left the
    # controller. Disambiguate with sacct before assuming "still running".
    ST="$(ssh "$LOGIN_HOST" "$SACCT_CMD -j $JOBID -n -o State -X" 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    case "$ST" in
      COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL)
        echo "   job reached terminal state: $ST"; break ;;
      *)
        miss=$((miss+1)); echo "   (poll #$miss: cluster unreachable, retry in 180s)"
        if (( miss >= 20 )); then
          echo "   WARNING: lost contact with the cluster; job $JOBID may still be running."
          echo "            Check later:  ssh $LOGIN_HOST $SQUEUE_CMD -j $JOBID"
          break
        fi ;;
    esac
  fi
done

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
