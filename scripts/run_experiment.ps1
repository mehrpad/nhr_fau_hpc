<#
================================================================================
  Run a PhaseAPT manuscript experiment END-TO-END on NHR TinyGPU, hands-off:
     1. sync code (+ dataset) to the cluster        [skip with -SkipSync]
     2. submit ONE job per dataset                  [skipped if pa_ jobs already queued]
     3. wait for ALL jobs to finish                 [single SSH poll on the cluster = csnhr-safe]
     4. copy the results back to .\results\phaseapt\<experiment>\

  Each job runs the FULL default pipeline (visuals + 3-class interface + multi-class +
  model + _resume), writing results/phaseapt/<experiment>/<dataset>/ on the cluster.

  Usage:
    .\scripts\run_experiment.ps1                                 # 01_in_distribution_train, all 7 tapsim
    .\scripts\run_experiment.ps1 -Experiment 01_in_distribution_train -Datasets tapsim_1,tapsim_3
    .\scripts\run_experiment.ps1 -SkipSync                       # code already synced -> submit+wait+pull
    .\scripts\run_experiment.ps1 -PullOnly                       # just wait for running jobs + copy back
    .\scripts\run_experiment.ps1 -Quick                          # 2+2-epoch smoke per dataset

  Prereqs: ~/.ssh/config + key (same as hpc_run.ps1); config.env profile.
  Connection-frugal by design: 1 sync (~6 conns) + 1 submit + 1 held poll + 1 scp.
================================================================================
#>
param(
  [string]$Experiment = "01_in_distribution_train",
  [string[]]$Datasets = @("tapsim_1","tapsim_2","tapsim_3","tapsim_4","tapsim_5","tapsim_6","tapsim_7"),
  [string]$Time,
  [switch]$Quick,
  [switch]$SkipSync,
  [switch]$PullOnly,
  [switch]$NoPull
)
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot

# ---- load config.env ------------------------------------------------------
$cfg = @{}
Get-Content (Join-Path $RepoRoot 'config.env') |
  Where-Object { $_ -match '^\s*[^#].*=' } |
  ForEach-Object { $k, $v = $_ -split '=', 2; $cfg[$k.Trim()] = ($v -replace '#.*$', '').Trim() }

$DataHost  = $cfg['DATA_HOST']
$LoginHost = $cfg['LOGIN_HOST']
$Sub       = $cfg['REMOTE_SUBDIR']
$LocalRes  = ($cfg['LOCAL_RESULTS_DIR'] -replace '^\./', '')
$Sbatch    = if ($cfg['SBATCH_CMD']) { $cfg['SBATCH_CMD'] } else { 'sbatch' }
$Gres      = $cfg['GRES']
$Cpus      = if ($cfg['CPUS_PER_TASK']) { $cfg['CPUS_PER_TASK'] } else { '8' }
if (-not $Time) { $Time = if ($cfg['WALLTIME']) { $cfg['WALLTIME'] } else { '24:00:00' } }
# Cluster selector for the plain query commands (squeue/sacct -M ...). The .tinygpu
# wrappers can be missing in a non-login SSH, so queries use plain slurm + -M.
$Mcluster  = if ($Sbatch -match '\.(\w+)$') { $Matches[1] } else { 'tinygpu' }

Write-Host ">> Resolving `$WORK on $LoginHost ..."
$Work = (ssh $LoginHost 'echo $WORK').Trim()
$Proj = "$Work/$Sub"
Write-Host "   remote project root: $Proj"
$quickArg = if ($Quick) { '--quick' } else { '' }

# ---- 1. sync code -----------------------------------------------------------
if (-not $SkipSync -and -not $PullOnly) {
  Write-Host ">> Syncing code (+ dataset) via hpc_run.ps1 -SyncOnly ..."
  & (Join-Path $PSScriptRoot 'hpc_run.ps1') -Model phaseapt -SyncOnly
}

# ---- 2. submit one job per dataset (skip if already queued) -----------------
if (-not $PullOnly) {
  $nQueued = [int]((ssh $LoginHost ('squeue -M ' + $Mcluster + ' -u $USER -h -o %j 2>/dev/null | grep -c pa_')).Trim())
  if ($nQueued -gt 0) {
    Write-Host ">> $nQueued pa_ job(s) already in the queue -- skipping submit; will wait for them."
  } else {
    Write-Host ">> Submitting $($Datasets.Count) job(s) for $Experiment (time=$Time) ..."
    $dsList = ($Datasets -join ' ')
    $submit = 'cd ' + $Proj + '/code || exit 1; for ds in ' + $dsList + '; do ' +
              $Sbatch + ' --parsable --job-name=pa_$ds --gres=' + $Gres +
              ' --cpus-per-task=' + $Cpus + ' --time=' + $Time +
              ' jobs/train.slurm phaseapt ' + $Proj + ' ' + $Experiment + ' $ds ' + $quickArg + '; done'
    ssh $LoginHost $submit
  }
}

# ---- 3. wait for all pa_ jobs (single held SSH; polls on the cluster) -------
Write-Host ">> Waiting for all pa_ jobs to finish (single SSH poll; safe to leave running) ..."
$wait = 'for i in $(seq 1 1440); do n=$(squeue -M ' + $Mcluster +
        ' -u $USER -h -o %j 2>/dev/null | grep -c pa_); if [ $n -eq 0 ]; then break; fi; sleep 60; done; ' +
        'echo ==FINAL==; sacct -M ' + $Mcluster +
        ' -X --starttime today -u $USER -o JobID,JobName,State,Elapsed,ExitCode | grep pa_'
ssh $LoginHost $wait

# ---- 4. copy results back ---------------------------------------------------
if (-not $NoPull) {
  $dest = Join-Path $RepoRoot "$LocalRes\phaseapt"
  New-Item -ItemType Directory -Force $dest | Out-Null
  Write-Host ">> Copying results back to $LocalRes\phaseapt\$Experiment ..."
  Push-Location $RepoRoot
  try {
    scp -r "${DataHost}:$Proj/results/phaseapt/$Experiment" "$LocalRes/phaseapt/"
  } finally { Pop-Location }
  Write-Host ">> Done. Results in $LocalRes\phaseapt\$Experiment"
} else {
  Write-Host ">> -NoPull: jobs finished; results left on the cluster at $Proj/results/phaseapt/$Experiment"
}
