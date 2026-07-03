#!/bin/bash
# Stage the 12 pure-Al tips + Al config + meshgen.ini into data/al/ for upload.
# Run from the hpc_job repo root. Edit DIFF if your DiffAPTsim repo is elsewhere.
set -euo pipefail
DIFF="${DIFF:-../diffaptsim}"          # path to the DiffAPTsim repo
mkdir -p data/al
cp "$DIFF"/data/pure_Al_nodes/*.txt              data/al/
cp "$DIFF"/data/pure_Al_nodes/Al.cfg             data/al/
cp "$DIFF"/data/Ni_pre_30_30_60_tapsim/meshgen.ini data/al/   # generic 4-level mesh params (cluster-agnostic)
echo "staged $(ls data/al/*.txt | wc -l) tips + Al.cfg + meshgen.ini -> data/al/"
