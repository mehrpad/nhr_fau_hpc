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

Write-Host ">> Resolving `$WORK on $LoginHost ..."
$RemoteWork = (ssh $LoginHost 'echo $WORK').Trim()
$RemoteRoot = "$RemoteWork/$Sub"
Write-Host "   remote project root: $RemoteRoot"

Write-Host ">> Creating remote directory layout ..."
# NB: do NOT pre-create data/$Model so scp can create it cleanly on upload.
ssh $LoginHost "mkdir -p '$RemoteRoot/code' '$RemoteRoot/data' '$RemoteRoot/results/$Model' '$RemoteRoot/logs'"

Write-Host ">> Syncing code -> cluster (via $DataHost) ..."
Get-ChildItem -Path $RepoRoot -Force |
  Where-Object { $_.Name -notin @('data', 'results', '.git') } |
  ForEach-Object { scp -r -q $_.FullName "${DataHost}:$RemoteRoot/code/" }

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
$JobId = (ssh $LoginHost "cd '$RemoteRoot/code' && sbatch --parsable --job-name='$Model' --gres='$Gres' --time='$Time' $constraintOpt jobs/train.slurm '$Model' '$RemoteRoot'").Trim()
Write-Host "   submitted job $JobId"

# ---- wait for completion ---------------------------------------------------
Write-Host ">> Waiting for job $JobId (polling every 60s; closing this window is safe, the job keeps running) ..."
while ($true) {
  $state = (ssh $LoginHost "squeue -j $JobId -h -o %T").Trim()
  if (-not $state) { break }
  Write-Host ("   state: {0,-12} ({1})" -f $state, (Get-Date -Format HH:mm:ss))
  Start-Sleep -Seconds 60
}
$final = ((ssh $LoginHost "sacct -j $JobId -n -o State -X") -split "`n" | Select-Object -First 1).Trim()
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
