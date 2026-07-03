<#
================================================================================
  Drive a GPU training/simulation job on NHR@FAU (TinyGPU by default, Alex via
  config.env) from Windows. Uses only the native OpenSSH client (ssh + scp)
  that ships with Windows 10/11 -- no extra installs needed.

    1. sync your code to the cluster
    2. copy the dataset ONLY IF it is not already on the cluster
    3. submit the SLURM job and wait until it finishes
    4. copy the results back to your PC

  Usage:
    .\scripts\hpc_run.ps1 -Model diffsim
    .\scripts\hpc_run.ps1 -Model phaseapt -Time 12:00:00 -Gres gpu:a100:1 -Constraint a100_80

  Prereqs: ~/.ssh/config configured (see ssh\config.example) and your key
  loaded into the agent (see README "One-time setup").
  For very large datasets prefer the rsync-based scripts\hpc_run.sh.
================================================================================
#>
param(
  [Parameter(Mandatory = $true)]
  [ValidateSet('diffsim', 'phaseapt')]
  [string]$Model,
  [string]$Time,
  [string]$Gres,
  [string]$Constraint,
  [switch]$Quick,
  [switch]$NoWait,
  [switch]$SyncOnly,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot

# ---- load config.env (simple KEY=value parser) -----------------------------
$cfg = @{}
Get-Content (Join-Path $RepoRoot 'config.env') |
  Where-Object { $_ -match '^\s*[^#].*=' } |
  ForEach-Object {
    $k, $v = $_ -split '=', 2
    $cfg[$k.Trim()] = ($v -replace '#.*$', '').Trim()
  }

$DataHost  = $cfg['DATA_HOST']
$LoginHost = $cfg['LOGIN_HOST']
$Sub       = $cfg['REMOTE_SUBDIR']
$LocalData = ($cfg['LOCAL_DATA_DIR']    -replace '^\./', '')
$LocalRes  = ($cfg['LOCAL_RESULTS_DIR'] -replace '^\./', '')
if (-not $Time)       { $Time = $cfg['WALLTIME'] }
if (-not $Gres)       { $Gres = $cfg['GRES'] }
if (-not $Constraint) { $Constraint = $cfg['CONSTRAINT'] }
$SbatchCmd = if ($cfg['SBATCH_CMD']) { $cfg['SBATCH_CMD'] } else { 'sbatch' }
$SqueueCmd = if ($cfg['SQUEUE_CMD']) { $cfg['SQUEUE_CMD'] } else { 'squeue' }
$SacctCmd  = if ($cfg['SACCT_CMD'])  { $cfg['SACCT_CMD'] }  else { 'sacct' }
$Cpus        = if ($cfg['CPUS_PER_TASK']) { $cfg['CPUS_PER_TASK'] } else { '8' }
$EnvName     = if ($cfg['ENV_NAME'])      { $cfg['ENV_NAME'] }      else { 'hpc_train' }
$DiffsimRepo = $cfg['DIFFSIM_REPO']

Write-Host ">> Resolving `$WORK on $LoginHost ..."
$RemoteWork = (ssh $LoginHost 'echo $WORK').Trim()
$RemoteRoot = "$RemoteWork/$Sub"
Write-Host "   remote project root: $RemoteRoot"

if ($DryRun) {
  Write-Host ">> DRY RUN -- preflight checks (no changes will be made):"
  $ok = $true
  ssh $LoginHost "command -v $SbatchCmd >/dev/null 2>&1"
  if ($LASTEXITCODE -eq 0) { Write-Host "   [ok]   scheduler '$SbatchCmd' available" } else { Write-Host "   [FAIL] '$SbatchCmd' not found on $LoginHost"; $ok = $false }
  ssh $LoginHost "[ -d '$RemoteWork/software/conda/envs/$EnvName' ]"
  if ($LASTEXITCODE -eq 0) { Write-Host "   [ok]   conda env '$EnvName' present" } else { Write-Host "   [warn] conda env '$EnvName' missing -- run scripts/build_env.sh" }
  $src = Join-Path $RepoRoot "$LocalData\$Model"
  $rc  = [int]((ssh $LoginHost "find '$RemoteRoot/data/$Model' -type f 2>/dev/null | wc -l").Trim())
  if (Test-Path $src) { Write-Host ("   [ok]   local dataset: {0} files (remote has {1})" -f (Get-ChildItem -Recurse -File $src).Count, $rc) }
  elseif ($rc -gt 0) { Write-Host "   [ok]   no local dataset, remote has $rc files" }
  else { Write-Host "   [FAIL] no dataset locally ($src) or on the cluster"; $ok = $false }
  if ($Model -eq 'phaseapt') {
    if ($cfg['PHASEAPT_REPO'] -and (Test-Path (Join-Path $RepoRoot $cfg['PHASEAPT_REPO']))) { Write-Host "   [ok]   phaseapt repo present" } else { Write-Host "   [FAIL] PHASEAPT_REPO not set/found"; $ok = $false }
  } elseif ($Model -eq 'diffsim') {
    if ($DiffsimRepo -and (Test-Path (Join-Path $RepoRoot $DiffsimRepo))) { Write-Host "   [ok]   diffsim repo present" } else { Write-Host "   [FAIL] DIFFSIM_REPO not set/found -- diffsim cannot run yet"; $ok = $false }
  }
  if ($ok) { Write-Host ">> Dry run: READY"; exit 0 } else { Write-Host ">> Dry run: NOT READY"; exit 1 }
}

# (csnhr throttles connection bursts, so the sync below uses as FEW SSH connections as
#  possible: the dir layout is created together with code.new in one SSH, and the swap +
#  dataset-manifest read are combined into another. Net: resolve + 1 mkdir-SSH + 1 scp +
#  1 swap/reconcile-SSH = ~4 connections instead of ~6.)

Write-Host ">> Staging code locally, then uploading in ONE scp connection ..."
# NHR's csnhr throttles a burst of many separate scp connections, so we stage
# everything into one local folder and push it in a SINGLE scp -r (one SSH session).
$stage = Join-Path $env:TEMP "hpc_stage_code"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

# hpc_job repo (minus data / results / .git)
Get-ChildItem -Path $RepoRoot -Force |
  Where-Object { $_.Name -notin @('data', 'results', '.git') } |
  ForEach-Object { Copy-Item $_.FullName -Destination $stage -Recurse -Force }

# phaseapt model code (skip the ~42 GB clustering/external + data/results)
if ($Model -eq 'phaseapt' -and $cfg['PHASEAPT_REPO']) {
  $PhaseaptSrc = (Resolve-Path (Join-Path $RepoRoot $cfg['PHASEAPT_REPO'])).Path
  if (-not (Test-Path $PhaseaptSrc)) { throw "PHASEAPT_REPO '$PhaseaptSrc' not found." }
  Write-Host "   including phaseapt code from $PhaseaptSrc (skipping clustering/external) ..."
  $pdst = Join-Path $stage 'phaseapt'
  New-Item -ItemType Directory -Force $pdst, (Join-Path $pdst 'clustering'), (Join-Path $pdst 'manuscript') | Out-Null
  foreach ($it in @('clustering_runs', 'runs', 'apt_core', 'apt_utils', 'pyproject.toml', 'requirements.txt', 'README.md')) {
    $p = Join-Path $PhaseaptSrc $it
    if (Test-Path $p) { Copy-Item $p -Destination $pdst -Recurse -Force }
  }
  foreach ($sub in @('__init__.py', 'backends', 'common', 'deep_fusion')) {  # clustering/ WITHOUT external/
    $p = Join-Path $PhaseaptSrc "clustering\$sub"
    if (Test-Path $p) { Copy-Item $p -Destination (Join-Path $pdst 'clustering') -Recurse -Force }
  }
  $paper = Join-Path $PhaseaptSrc 'manuscript\paper'   # needed for make_figures.py
  if (Test-Path $paper) { Copy-Item $paper -Destination (Join-Path $pdst 'manuscript') -Recurse -Force }
}

# diffsim model code (optional, set DIFFSIM_REPO) -- mirror the phaseapt sync
if ($Model -eq 'diffsim' -and $DiffsimRepo) {
  $DiffsimSrc = (Resolve-Path (Join-Path $RepoRoot $DiffsimRepo) -ErrorAction SilentlyContinue).Path
  if (-not $DiffsimSrc) { throw "DIFFSIM_REPO '$DiffsimRepo' not found." }
  Write-Host "   including diffsim code from $DiffsimSrc ..."
  $ddst = Join-Path $stage 'diffsim'
  New-Item -ItemType Directory -Force $ddst | Out-Null
  Copy-Item (Join-Path $DiffsimSrc '*') -Destination $ddst -Recurse -Force
}

# Prune secrets + caches from the staged copy (mirror scripts/sync-exclude.txt)
Remove-Item (Join-Path $stage 'ssh\config') -Force -ErrorAction SilentlyContinue
Get-ChildItem $stage -Recurse -Force -Include '*.pem', '*.key', 'id_ed25519*', 'id_rsa*', '*.pyc', '*.pyo', '*.log', '*.tmp', '.DS_Store', 'Thumbs.db' -ErrorAction SilentlyContinue |
  Remove-Item -Force -ErrorAction SilentlyContinue
foreach ($d in '.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ipynb_checkpoints', '.venv', 'venv') {
  Get-ChildItem $stage -Recurse -Force -Directory -Filter $d -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

# Upload into a fresh code.new/ and swap it in only AFTER the scp fully succeeds, so
# an interrupted upload (e.g. csnhr connection throttling) can never leave code/ empty
# -- the previous working copy stays in place until the new one has fully landed.
ssh $LoginHost "mkdir -p '$RemoteRoot/code' '$RemoteRoot/data' '$RemoteRoot/results/$Model' '$RemoteRoot/logs'; rm -rf '$RemoteRoot/code.new'; mkdir -p '$RemoteRoot/code.new'"

# ONE scp -r of everything staged -> a single SSH connection
$staged = (Get-ChildItem $stage -Force).FullName
scp -r -q $staged "${DataHost}:$RemoteRoot/code.new/"
if ($LASTEXITCODE -ne 0) {
  ssh $LoginHost "rm -rf '$RemoteRoot/code.new'" 2>$null
  throw "Code upload (scp) failed -- existing code/ left untouched. This is usually csnhr connection-throttling; wait ~20 min and retry (don't hammer it)."
}
Remove-Item $stage -Recurse -Force

# ---- swap in code/ + read the dataset manifest in ONE SSH (atomic-ish swap: replace
# code/ only now code.new/ is complete; then the "<file-count> <total-bytes>" manifest
# used to decide whether the dataset needs re-uploading -- find prints '0 0' if absent).
Write-Host ">> Swapping in new code + reconciling dataset for '$Model' ..."
$src = Join-Path $RepoRoot "$LocalData\$Model"
$rstat = (ssh $LoginHost "rm -rf '$RemoteRoot/code' && mv '$RemoteRoot/code.new' '$RemoteRoot/code'; find '$RemoteRoot/data/$Model' -type f -printf '%s\n' 2>/dev/null | awk '{s+=`$1} END{print NR, s+0}'").Trim()
if (-not $rstat) { $rstat = '0 0' }
$rcnt, $rbytes = $rstat -split '\s+'
$rcnt = [int64]$rcnt; $rbytes = [int64]$rbytes
if (Test-Path $src) {
  $lf = Get-ChildItem -Recurse -File $src
  $lcnt = [int64]$lf.Count
  $lbytes = [int64](($lf | Measure-Object Length -Sum).Sum)
  if ($lcnt -eq $rcnt -and $lbytes -eq $rbytes -and $lcnt -gt 0) {
    Write-Host "   dataset already matches (files=$lcnt, bytes=$lbytes) -> skipping upload."
  }
  else {
    Write-Host "   dataset differs (local=$lcnt files/$lbytes B, remote=$rcnt files/$rbytes B) -> re-uploading ..."
    ssh $LoginHost "rm -rf '$RemoteRoot/data/$Model'"
    scp -r $src "${DataHost}:$RemoteRoot/data/"
  }
}
elseif ($rcnt -gt 0) {
  Write-Host "   no local dataset, but cluster already has $rcnt files -> using remote as-is."
}
else {
  throw "No local dataset at '$src' and none on the cluster."
}

if ($SyncOnly) {
  Write-Host ">> -SyncOnly: code + dataset synced to $RemoteRoot; skipping submit."
  Write-Host "   (Submit jobs via one ssh: jobs/train.slurm phaseapt <proj> <experiment> <dataset> [extra].)"
  exit 0
}

# ---- submit ----------------------------------------------------------------
$constraintOpt = if ($Constraint) { "--constraint=$Constraint" } else { '' }

# phaseapt: forward the run name (+ optional --quick smoke flag) to train.slurm as
# $3/$4 -- they pick the entrypoint args and the results/<model>/runs[/_test]/ path.
# -Quick runs a fast end-to-end smoke test (few epochs, train+visualize) to validate
# the freshly-synced code before committing a full 24h run; output -> runs/_test/.
$runArgs = ''
$JobName = $Model
$JobTime = $Time
if ($Model -eq 'phaseapt') {
  $RunName = if ($cfg['RUN_NAME']) { $cfg['RUN_NAME'] } else { 'sim_benchmark' }
  $runArgs = "'$RunName'"
  if ($Quick) {
    $runArgs += ' --quick'
    $JobName  = "$Model-val"
    if (-not $PSBoundParameters.ContainsKey('Time')) { $JobTime = '01:00:00' }  # smoke test: short walltime
  }
} elseif ($Quick) {
  Write-Warning "-Quick only affects the phaseapt entrypoint; ignored for '$Model'."
}

$mode = if ($Quick) { 'QUICK smoke test' } else { 'full run' }
Write-Host ">> Submitting SLURM job on $LoginHost ($mode) ..."
$JobId = (ssh $LoginHost "cd '$RemoteRoot/code' && $SbatchCmd --parsable --job-name='$JobName' --gres='$Gres' --cpus-per-task='$Cpus' --time='$JobTime' $constraintOpt jobs/train.slurm '$Model' '$RemoteRoot' $runArgs").Trim()
$JobId = ($JobId -split ';')[0]   # sbatch.tinygpu --parsable returns 'jobid;cluster'
Write-Host "   submitted job $JobId"

if ($NoWait) {
  Write-Host ">> -NoWait set: job submitted, not blocking. Monitor + fetch with:"
  Write-Host "     ssh $LoginHost '$SqueueCmd -j $JobId'"
  Write-Host "     ssh $LoginHost '$SacctCmd -j $JobId -o JobID,JobName,State,Elapsed,ExitCode'"
  Write-Host "   Results land under $RemoteRoot/results/$Model/ on the cluster"
  Write-Host "   (re-run without -NoWait to wait for completion + auto-copy them back)."
  exit 0
}

# ---- wait for completion ---------------------------------------------------
Write-Host ">> Waiting for job $JobId (polling every 180s, fault-tolerant; csnhr throttles frequent SSH so this is intentionally slow). Closing this window is safe -- the job keeps running."
$miss = 0
while ($true) {
  Start-Sleep -Seconds 180
  $raw = ssh $LoginHost "$SqueueCmd -j $JobId -h -o %T" 2>$null
  if ($LASTEXITCODE -ne 0) {
    $miss++
    Write-Host ("   (poll #{0}: couldn't reach cluster, retry in 180s)" -f $miss)
    if ($miss -ge 20) { Write-Warning "Lost contact with the cluster, but job $JobId keeps running. Check later:  ssh $LoginHost $SqueueCmd -j $JobId"; break }
    continue
  }
  $miss = 0
  $state = ($raw | Out-String).Trim()
  if (-not $state) { break }   # job no longer in the queue -> finished
  Write-Host ("   state: {0,-12} ({1})" -f $state, (Get-Date -Format HH:mm:ss))
}
$final = "UNKNOWN"
try { $final = ((ssh $LoginHost "$SacctCmd -j $JobId -n -o State -X" 2>$null) -split "`n" | Select-Object -First 1).Trim() } catch {}
Write-Host "   final state: $final"

# ---- pull results + logs back ----------------------------------------------
$destParent = Join-Path $RepoRoot $LocalRes
$destChild  = Join-Path $destParent $Model
New-Item -ItemType Directory -Force -Path $destParent | Out-Null
if (Test-Path $destChild) { Remove-Item -Recurse -Force $destChild }

Write-Host ">> Copying results back to $LocalRes\$Model ..."
try { scp -r "${DataHost}:$RemoteRoot/results/$Model" $destParent } catch { Write-Warning "No results to copy yet." }
try { scp -r "${DataHost}:$RemoteRoot/logs" $destChild }          catch { Write-Warning "No logs to copy." }

Write-Host ">> Done. Results are in $LocalRes\$Model"
if ($final -notmatch 'COMPLETED') { Write-Warning "Job state was '$final' -- inspect the logs." }
