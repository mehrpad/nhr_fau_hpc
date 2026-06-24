#!/bin/bash -l
# ============================================================================
#  Build the conda environment ONCE, inside an interactive GPU job on Alex,
#  so that CUDA/driver versions match the compute hardware.
#
#  Run it like this (from the Alex frontend, after your code is synced):
#     salloc --gres=gpu:a40:1 --time=1:00:00
#     bash $WORK/hpc_job/code/scripts/build_env.sh
# ============================================================================
set -euo pipefail

ENV_NAME=hpc_train

module add python

# Store conda packages/envs on $WORK so the 50 GB $HOME quota is not consumed.
conda config --add pkgs_dirs "$WORK/software/conda/pkgs"
conda config --add envs_dirs "$WORK/software/conda/envs"

# Compute nodes reach the internet only through the proxy.
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "$ENV_NAME" python=3.11 pip wheel
conda activate "$ENV_NAME"

# --- PyTorch with CUDA. Pick the matching index-url from pytorch.org -------
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# --- diffsim / phaseapt dependencies ---------------------------------------
# TODO: add your packages, e.g.:
# pip install -r "$WORK/hpc_job/code/requirements.txt"

echo "----------------------------------------------------------"
python -c 'import torch; print("Torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())'
echo "Environment '$ENV_NAME' is ready."
