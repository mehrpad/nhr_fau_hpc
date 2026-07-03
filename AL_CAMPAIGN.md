# Al campaign — 12 pure-Al tips → DiffAPTsim "= modified TAPSim" on CPU

Run all 12 `data/pure_Al_nodes/*.txt` tips through **DiffAPTsim `--mode tapsim --deform`**
(the Pu-2025 detector-deformation flag = modified TAPSim), on **CPU**, full-tip-to-exhaustion,
on the NHR@FAU CPU cluster (Fritz). Built from the working local pipeline.

## What each job does (per tip, SLURM array task)
1. `meshgen <tip>.txt → sampleMesh.bin`  — TAPSim C++ mesh (once per tip).
2. `full_tip_run.py --mesh input --mode tapsim --deform --precond amg --max-events <atoms>`
   — DiffAPTsim on the meshgen nodes, checkpoint every 5000 events (auto-resumes).
3. If the walltime cap is hit before exhaustion, the job **resubmits itself** (bounded chain)
   and DiffAPTsim resumes from the checkpoint.

## Validated locally (this exact pipeline, CPU)
- meshgen on a 583k-atom Al tip: **78 s** → 847k-node mesh.
- DiffAPTsim `--mode tapsim --deform --precond amg`: **566 events/min on CPU** (280k free DOF).
- ⇒ full tip ≈ **17 h** (582k-atom 20×20×70), **~22 h** (754k 25×25×50), **~34–55 h** (1.15M 30×30×50).
  All fit in 60 h; the largest 30×30×50 tips may need one resubmit (the chain handles it).
- Mesh path: **`--mesh input`** (DiffAPTsim builds couplings on the TAPSim nodes) — validated to match
  TAPSim: voltage 1370 V vs TAPSim 1434 V (0.99), FDM identical. This is simpler than the `--dump`
  warm-start path (no `tapsim` dump-build step, no ~300 MB dumps) and gives the same result.
  To use the tightest warm-start `--dump` variant instead, see "Switching to --dump" below.

## Setup (one time)
1. **Point the driver at DiffAPTsim** — in `config.env` set `DIFFSIM_REPO=../diffaptsim`
   (or the absolute path to the DiffAPTsim repo; it contains `examples/full_tip_run.py` and `tapsim/`).
   Make sure `scripts/sync-exclude.txt` excludes `data/`, `results/`, `*.dump*`, `*.ckpt.pkl`
   so the multi-GB local artifacts don't upload.
2. **Stage the Al data** — the 12 tips + `Al.cfg` + `meshgen.ini` go to `data/al/` (already staged by
   `scripts/stage_al_data.sh`, or copy `diffaptsim/data/pure_Al_nodes/*.txt`, `Al.cfg`, and
   `diffaptsim/data/Ni_pre_30_30_60_tapsim/meshgen.ini` into `data/al/`).
3. **Sync to cluster + build env** — sync code+data (the driver does this, or `rsync`), then on a
   **compute node**: `bash $WORK/hpc_job/scripts/build_al_env.sh` (conda env `al_diffapt` + meshgen C++).

## Submit — TinyGPU (active path; Fritz CPU not granted)
TinyGPU requires a GPU per job, so `jobs/al_diffaptsim_tinygpu.slurm` requests `gpu:rtx3080:1`,
uses `--precond gpu`, the `.tinygpu` SLURM wrappers, the 24h cap + checkpoint/resubmit chain.
Speed is the same as CPU (~566 ev/min; the tapsim-mode hot path is CPU-bound) — the GPU is the
allocation TinyGPU forces you to take.

```bash
# one-time on a TinyGPU node (so CUDA/cupy match):
salloc.tinygpu --gres=gpu:rtx3080:1 --time=1:00:00
bash $WORK/hpc_job/scripts/build_al_env.sh      # env (jax[cpu]+tetgenpy+cupy) + meshgen C++

# submit the 12-tip array (from $WORK/hpc_job):
sbatch.tinygpu jobs/al_diffaptsim_tinygpu.slurm
squeue.tinygpu -u $USER
```
If cupy/CUDA gives trouble, change `--precond gpu` -> `--precond amg` in the job (same speed).

## Submit — Fritz CPU (if you get a Tier3 Fritz grant)
```bash
sbatch jobs/al_diffaptsim.slurm           # 12-tip array, CPU, --precond amg, resume+resubmit
squeue -M fritz -u $USER
```
Results land in `$WORK/hpc_job/results/al/<tip>/<tip>_fulltip.csv` (rsync them home).

## ⚠️ Verify before submitting (cluster specifics — marked `## CHECK` in the scripts)
- **Cluster / walltime**: scripts default to `--time=24:00:00`. NHR@FAU CPU cluster is **Fritz**
  (`fritz.nhr.fau.de`, ~72 cores/node, plain `sbatch`). Confirm your **max walltime** (you mentioned
  ~60 h — set `--time=60:00:00` if your partition allows; otherwise the resubmit chain covers it).
  Docs: https://doc.nhr.fau.de/clusters/  (and the Fritz page).
- **Module names** (`module add python`/`gcc`) and **partition** (`singlenode`?) — set per Fritz.
- **`--cpus-per-task=16`** — adjust to your per-tip core share (4 tips/node on a 72-core Fritz node).
- **Al material parameters** in `data/al/Al.cfg` — currently Al: mass 26.98, evaporation field
  **19 V/nm (1.9e10 V/m)**, charge state **+1**, T **40 K**. Confirm/adjust the evaporation field and
  charge state for your study (Al is often Al³⁺ at high field).

## Switching to the `--dump` warm-start variant (your literal choice)
The job uses `--mesh input` (simpler, validated equal). For the tightest TAPSim warm-start, replace
step 2's `--node ... --mesh input` with a dump build + `--dump` (needs `tapsim` C++ built too):
```bash
python -m difftapsim.tapsim_dump --node "$OUT/sampleMesh.bin" --cfg "$DATA/Al.cfg" --out-dir "$OUT/_dump"
python examples/full_tip_run.py "$OUT" --dump "$OUT/_dump/mesh.dump" \
   --cfg "$DATA/Al.cfg" --mode tapsim --deform --precond amg --name "$TIP" --chunk 5000 --max-events "$NATOMS"
```
