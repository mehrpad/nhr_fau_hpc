#!/bin/bash -l
# ============================================================================
#  Build the conda environment ONCE, inside an interactive GPU job on Alex,
#  so that CUDA/driver versions match the compute hardware.
#
#  Run it like this (from the Alex frontend, after your code is synced):
#     salloc.tinygpu --gres=gpu:rtx3080:1 --time=1:00:00   # TinyGPU (max 4h interactive)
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
conda create -y -n "$ENV_NAME" python=3.11 pip wheel || echo "env '$ENV_NAME' already exists -- reusing it"
conda activate "$ENV_NAME"

# --- PyTorch with CUDA. Pick the matching index-url from pytorch.org -------
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# --- phaseapt dependencies --------------------------------------------------
# The PyTorch-Geometric companion libs (torch_scatter/cluster/sparse) MUST come
# from prebuilt wheels -- building from source fails (the isolated build env has
# no torch). Install the PyG wheels FIRST from the PyG index, THEN the rest of
# requirements with the same index so any PyG reference resolves to a wheel.
PHASEAPT_DIR="$WORK/hpc_job/code/phaseapt"
TORCH_VER="$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
PYG_INDEX="https://data.pyg.org/whl/torch-${TORCH_VER}+cu124.html"
pip install torch_geometric
pip install torch_scatter torch_cluster torch_sparse -f "$PYG_INDEX"
if [[ -f "$PHASEAPT_DIR/requirements.txt" ]]; then
  pip install -r "$PHASEAPT_DIR/requirements.txt" -f "$PYG_INDEX"
fi
# NOTE: do NOT `pip install -e` here. The editable .pth breaks Python startup on
# this setuptools version (corrupts stdlib imports). The job makes phaseapt
# importable via PYTHONPATH=$PROJ/code/phaseapt instead (see jobs/train.slurm).

echo "----------------------------------------------------------"
python -c 'import torch; print("Torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())'
echo "Environment '$ENV_NAME' is ready."
