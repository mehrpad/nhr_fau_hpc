#!/bin/bash -l
# ============================================================================
#  One-time setup for the Al DiffAPTsim campaign (jobs/al_diffaptsim.slurm).
#  Builds (a) the CPU conda env `al_diffapt` and (b) the TAPSim C++ meshgen.
#
#  RUN ON A COMPUTE NODE (so the compiler/CUDA match and you have the proxy),
#  NOT the login node:
#      salloc ... --time=1:00:00          ## CHECK Fritz interactive alloc
#      bash $WORK/hpc_job/scripts/build_al_env.sh
#
#  >>> VERIFY the lines marked  ## CHECK  for your cluster (module names). <<<
# ============================================================================
set -euo pipefail
PROJ="$WORK/hpc_job"
CODE="$PROJ/code/diffaptsim"        # DiffAPTsim repo (synced via DIFFSIM_REPO); contains tapsim/ source

module add python 2>/dev/null || module load python    ## CHECK exposes `conda`
source "$(conda info --base)/etc/profile.d/conda.sh"

# Keep conda envs/packages on $WORK ($HOME is only 50 GB).
mkdir -p "$WORK/conda/envs" "$WORK/conda/pkgs"
conda config --add envs_dirs "$WORK/conda/envs" 2>/dev/null || true
conda config --add pkgs_dirs "$WORK/conda/pkgs" 2>/dev/null || true

# Compute nodes reach the internet ONLY through the proxy.
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

# ---- (a) Python env (CPU; matches requirements.txt + tetgenpy) -------------
ENV="$WORK/conda/envs/al_diffapt"
if [ ! -d "$ENV" ]; then
  conda create -y -p "$ENV" python=3.12
fi
conda activate "$ENV"
pip install --no-input -r "$CODE/requirements.txt"   # jax[cpu], numpy, scipy, pyamg, numba, pandas, tables, matplotlib
pip install --no-input tetgenpy                       # needed for --mesh input (tetrahedralizes the meshgen nodes)
# GPU field solve for the TinyGPU job (--precond gpu) goes through CuPy, NOT jax-gpu.
# Run THIS script inside a TinyGPU allocation (salloc.tinygpu --gres=gpu:rtx3080:1 --time=1:00:00)
# so the CUDA build matches. If cupy install fails / CUDA mismatches, the job still runs with
# --precond amg (CPU) at the same speed (the tapsim-mode hot path is CPU-bound) -- just edit the
# job's --precond gpu -> --precond amg.
pip install --no-input cupy-cuda12x || echo "WARN: cupy not installed -> use --precond amg in the job"   ## CHECK match TinyGPU CUDA (11x/12x)
python -c "import jax,numpy,scipy,pyamg,numba,tetgenpy; print('python env OK  jax', jax.__version__)"

# ---- (b) TAPSim C++ meshgen -------------------------------------------------
module add gcc 2>/dev/null || module load gcc || true   ## CHECK cluster C++ compiler module
if [ ! -x "$CODE/tapsim/bin/meshgen" ]; then
  echo "[build] compiling TAPSim meshgen ..."
  ( cd "$CODE/tapsim" && bash build_tapsim.sh )         # builds bin/meshgen (and bin/tapsim)
fi
test -x "$CODE/tapsim/bin/meshgen" && echo "meshgen OK: $CODE/tapsim/bin/meshgen"
echo "=== build_al_env.sh done. Now: sbatch jobs/al_diffaptsim.slurm ==="
