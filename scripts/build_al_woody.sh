#!/bin/bash -l
# One-time Woody setup: Python venv for DiffAPTsim (CPU). Meshes are pre-built
# locally and uploaded, so NO C++ build is needed on Woody.
#   run on the Woody login node (light setup) or a short `salloc` job:
#     bash $HOME/al_campaign/scripts/build_al_woody.sh
set -euo pipefail
ROOT="$HOME/al_campaign"
CODE="$ROOT/code/diffaptsim"
module load python/3.12-conda
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

if [ ! -d "$ROOT/env" ]; then
  python -m venv "$ROOT/env"
fi
source "$ROOT/env/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$CODE/requirements.txt"   # jax[cpu], numpy, scipy, pyamg, numba, pandas, tables, matplotlib
python -m pip install tetgenpy                        # tetrahedralizes the uploaded meshgen nodes (--mesh input)
python -c "import jax,numpy,scipy,pyamg,numba,tetgenpy; print('venv OK  jax', jax.__version__)"
echo "=== venv ready: $ROOT/env  -> now: sbatch jobs/al_diffaptsim_woody.slurm ==="
