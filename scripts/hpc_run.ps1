<#
================================================================================
  Drive a GPU training/simulation job on NHR@FAU Alex from Windows.
  Uses only the native OpenSSH client (ssh + scp) that ships with Windows
  10/11 -- no extra installs needed.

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
  [string]$Constraint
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

Write-Host ">> Resolving `$WORK on $LoginHost ..."
$RemoteWork = (ssh $LoginHost 'echo $WORK').Trim()
$RemoteRoot = "$RemoteWork/$Sub"
Write-Host "   remote project root: $RemoteRoot"

Write-Host ">> Creating remote directory layout ..."
# NB: do NOT pre-create data/$Model so scp can create it cleanly on upload.
ssh $LoginHost "mkdir -p '$RemoteRoot/code' '$RemoteRoot/data' '$RemoteRoot/results/$Model' '$RemoteRoot/logs'"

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
  foreach ($it in @('clustering_runs', 'apt_core', 'apt_utils', 'pyproject.toml', 'requirements.txt', 'README.md')) {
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

# ONE scp -r of everything staged -> a single SSH connection
$staged = (Get-ChildItem $stage -Force).FullName
scp -r -q $staged "${DataHost}:$RemoteRoot/code/"
Remove-Item $stage -Recurse -Force

# ---- copy dataset only if it is missing on the cluster ---------------------
Write-Host ">> Checking dataset for '$Model' on the cluster ..."
$count = [int]((ssh $LoginHost "ls -A '$RemoteRoot/data/$Model' 2>/dev/null | wc -l").Trim())
if ($count -gt 0) {
  Write-Host "   dataset present ($count entries) -> skipping upload."
}
else {
  $src = Join-Path $RepoRoot "$LocalData\$Model"
  if (-not (Test-Path $src)) { throw "Local dataset '$src' not found." }
  Write-Host "   dataset missing -> uploading $src ..."
  scp -r $src "${DataHost}:$RemoteRoot/data/"
}

# ---- submit ----------------------------------------------------------------
$constraintOpt = if ($Constraint) { "--constraint=$Constraint" } else { '' }

Write-Host ">> Submitting SLURM job on $LoginHost ..."
$JobId = (ssh $LoginHost "cd '$RemoteRoot/code' && $SbatchCmd --parsable --job-name='$Model' --gres='$Gres' --time='$Time' $constraintOpt jobs/train.slurm '$Model' '$RemoteRoot'").Trim()
$JobId = ($JobId -split ';')[0]   # sbatch.tinygpu --parsable returns 'jobid;cluster'
Write-Host "   submitted job $JobId"

# ---- wait for completion ---------------------------------------------------
Write-Host ">> Waiting for job $JobId (polling every 180s, fault-tolerant; csnhr throttles frequent SSH so this is intentionally slow). Closing this window is safe -- the job keeps running."
$miss = 0
while ($true) {
  Start-Sleep -Seconds 180
  $raw = ssh $LoginHost "$SqueueCmd -j $JobId -h -o %T" 2>$null
  if ($LASTEXITCODE -ne 0) {
    $miss++
    Write-Host ("   (poll #{0}: couldn't reach cluster, retry in 180s)" -f $miss)
    if ($miss -ge 20) { Write-Warning "Lost contact with csnhr, but job $JobId keeps running on TinyGPU. Check later:  ssh tinygpu squeue.tinygpu -j $JobId"; break }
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
