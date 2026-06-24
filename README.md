# nhr_fau_hpc — Automatic job sending & data copy for NHR@FAU (Alex)

**This repository is for automatic job sending and data copy to the NHR@FAU GPU
cluster (Alex)** — it logs in, copies your data over only if it is missing, runs
single-GPU training, and brings the results back, all from a single command.

This repo automates the full round-trip of running a GPU job on the **NHR@FAU**
HPC system from your own PC:

1. **Log in** to the cluster automatically (SSH keys + `ProxyJump`, no manual typing).
2. **Sync your code** to the cluster.
3. **Copy the dataset only if it is not already there** (from a path on your PC → the HPC data node).
4. **Submit the GPU job** and wait for it to finish.
5. **Copy the results back** to your PC.

It is built for two models — **`diffsim`** and **`phaseapt`** — but the
mechanism is generic: one job template, one config file, one command per run.

> Everything below is derived from the official NHR@FAU manuals at
> <https://doc.nhr.fau.de/>. See **[Sources](#sources)** at the bottom.

---

## TL;DR — is this possible from the manuals? **Yes.**

NHR@FAU provides exactly the pieces needed:

| Need | NHR@FAU mechanism |
|------|-------------------|
| Automated, password-free login | SSH **ED25519 key** + `~/.ssh/config` with **`ProxyJump csnhr`** |
| A "data node" to copy files to | **`csnhr.nhr.fau.de`** — the dialog/data-mover where all filesystems are mounted |
| GPU compute | **Alex** cluster (NVIDIA **A40** / **A100** GPUs) |
| Job scheduling | **SLURM** (`sbatch`, `squeue`, `sacct`, `salloc`) |
| "Copy only if missing" | a remote `ls` check in the driver before uploading |
| Bring results home | `rsync` / `scp` back from `csnhr` |

Run it with one line:

```powershell
# Windows (PowerShell, native ssh/scp)
.\scripts\hpc_run.ps1 -Model diffsim
```
```bash
# Linux / WSL / Git-Bash (rsync, resumable — best for big data)
scripts/hpc_run.sh phaseapt
```

---

## The systems you will use

### GPU cluster: **Alex** (`alex.nhr.fau.de`)

Alex is NHR@FAU's main GPU cluster (AMD Milan "Zen3" CPUs + NVIDIA GPUs).
**This is where `diffsim` and `phaseapt` train.**

| Partition / request | GPU | GPU memory | CPU cores per GPU | Host RAM per GPU | Max walltime |
|---|---|---|---|---|---|
| `--gres=gpu:a40:N`  | NVIDIA A40  | 48 GB | 16 | ~60 GB  | **24:00:00** |
| `--gres=gpu:a100:N` | NVIDIA A100 | 40 GB | 16 | ~120 GB | **24:00:00** |
| `--gres=gpu:a100:N --constraint=a100_80` | NVIDIA A100 | 80 GB | 16 | ~240 GB | **24:00:00** |
| `a100mig` (MIG slices) | A100 fraction | small | few | small | for debugging |

- You **always** request whole GPUs with `--gres=gpu:<type>:<count>`. With each
  GPU you automatically get the matching share of CPU cores and host memory
  (above). Ask for more GPUs only if your code uses them.
- **Login nodes `alex1` / `alex2` are CPU-only and shared** — never run training
  on them. All compute happens inside SLURM jobs on compute nodes.
- **Maximum walltime per job is 24 hours.** The default if you forget `--time`
  is only **10 minutes**, so the scripts always set it.
- *Hardware counts/memory can change — check the live
  [Alex page](https://doc.nhr.fau.de/clusters/alex/) before a big campaign.*

> **Alternative:** **TinyGPU** (`tinyx.nhr.fau.de`) is a smaller/older GPU cluster
> reached the same way. It uses wrapper commands `sbatch.tinygpu` /
> `salloc.tinygpu`. Handy for quick tests; Alex is the workhorse.

### Data / transfer node: **`csnhr.nhr.fau.de`**

This is the **dialog server / data-mover**. **All filesystems
(`$HOME`, `$HPCVAULT`, `$WORK`) are mounted here**, and it is also the SSH
**gateway** (`ProxyJump`) to every cluster. The manuals explicitly recommend
doing `scp` / `rsync` transfers **through `csnhr`**, which is exactly what this
repo's "copy data from my PC to the HPC data node" step does.

### Filesystems — where data, code and results live

| Variable | Path (pattern) | Size | Backup | Shared across clusters | Use it for |
|---|---|---|---|---|---|
| `$HOME` | `/home/hpc/<group>/<user>` | **50 GB** | ✅ + snapshots | ✅ | source code, scripts, small important results |
| `$HPCVAULT` | `/home/vault/<group>/<user>` | **500 GB** | ✅ + snapshots | ✅ | mid/long-term archive of datasets & results |
| `$WORK` | `/home/{saturn,titan,janus,atuin,...}/...` | **~1 TB+** (project-based) | ❌ **no backup** | ✅ | **datasets, job I/O, checkpoints, logs** (the working area) |
| `$TMPDIR` | node-local NVMe SSD | large | ❌ | ❌ node-local | **fastest scratch**; stage hot data here during a job (wiped at job end) |
| workspace | `ws_allocate` on `anvme` (NVMe Lustre) | large | ❌ | ✅ | big temporary datasets with a managed lifetime (1–90 days) |

**This repo puts everything under `$WORK/hpc_job/`:**

```
$WORK/hpc_job/
├── code/              # your repo, synced from the PC each run
│   ├── jobs/train.slurm
│   └── scripts/...
├── data/              # datasets (uploaded only if missing)
│   ├── diffsim/
│   └── phaseapt/
├── results/           # outputs/checkpoints (copied back to your PC)
│   ├── diffsim/
│   └── phaseapt/
└── logs/              # SLURM stdout/stderr (<jobname>_<jobid>.out/.err)
```

`$WORK` is chosen because it is large, shared on the frontends and compute
nodes, and fast. **It is *not* backed up**, so the automation copies results
back to your PC; archive anything precious to `$HPCVAULT` as well.

For **I/O-bound training**, stage the dataset onto node-local **`$TMPDIR`** at the
start of the job (one commented line in `jobs/train.slurm` does this), or
allocate a **workspace** (`ws_allocate <name> <days>`, up to 90 days) on the
fast `anvme` Lustre storage.

---

## How the automation works

```
   YOUR PC                         csnhr (data node)            Alex compute node
   ───────                         ─────────────────            ─────────────────
   hpc_run.ps1/.sh
      │  ssh alex  (via ProxyJump csnhr)
      │ ─────────────────────────────────────────────►  resolve $WORK, mkdir dirs
      │
      │  rsync/scp code  ──────────►  $WORK/hpc_job/code/
      │
      │  ssh: "ls data/<model>" ?
      │     └─ missing → rsync/scp data ─► $WORK/hpc_job/data/<model>/
      │     └─ present → skip (no re-upload)
      │
      │  ssh alex: sbatch train.slurm <model> ───────────►  GPU job runs
      │  poll squeue every 60s …                            writes results/<model>/
      │
      │  ◄──────── rsync/scp results back ── $WORK/hpc_job/results/<model>/
   results/<model>/ on your PC
```

The **"copy only if missing"** logic is a single remote check: the driver runs
`ls -A $WORK/hpc_job/data/<model>` over SSH; if it is empty/absent it uploads
from your local `data/<model>/`, otherwise it skips straight to submitting the
job. So the dataset travels once and is reused on every later run.

---

## Repo layout

```
nhr_fau_hpc/
├── README.md              # this file
├── config.env             # edit this: host aliases, paths, default resources
├── .gitignore
├── ssh/
│   └── config.example     # SSH config to copy into ~/.ssh/config
├── jobs/
│   └── train.slurm        # the SLURM job (picks diffsim / phaseapt)
├── scripts/
│   ├── hpc_run.ps1        # Windows driver (native ssh/scp)
│   ├── hpc_run.sh         # Linux/WSL/Git-Bash driver (rsync, resumable)
│   └── build_env.sh       # one-time conda env builder (run inside a GPU job)
├── data/                  # your local datasets: data/diffsim/, data/phaseapt/
└── results/               # results land here, per model
```

---

## One-time setup

### 1. Get an account & access to Alex
Register in the HPC portal and request **Alex** access
(<https://hpc.fau.de/tier3-access-to-alex/>). Upload your SSH **public** key.

### 2. Create an SSH key (passphrase is mandatory at NHR@FAU)
```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_nhr_fau
```
Upload `~/.ssh/id_ed25519_nhr_fau.pub` in the portal.

### 3. Configure SSH
Copy the entries from [`ssh/config.example`](ssh/config.example) into your
personal config (`C:\Users\<you>\.ssh\config` on Windows) and replace
`<HPC_ACCOUNT>` with your portal login. Test it:
```bash
ssh alex hostname      # should land on alex1/alex2 without a password prompt
```

### 4. Load your key into the agent (so the scripts never stop to ask)
The key has a passphrase; the agent caches it so repeated `ssh` calls in the
driver run unattended.
```powershell
# Windows: enable & start the built-in agent, then add the key once per login
Get-Service ssh-agent | Set-Service -StartupType Automatic
Start-Service ssh-agent
ssh-add $HOME\.ssh\id_ed25519_nhr_fau
```
```bash
# Linux / macOS / WSL
eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519_nhr_fau
```

### 5. Build the Python/conda environment once (on a GPU node)
Sync the code up once and build the env **inside an interactive GPU job** so the
CUDA build matches the hardware:
```bash
# from the Alex frontend
salloc --gres=gpu:a40:1 --time=1:00:00
bash $WORK/hpc_job/code/scripts/build_env.sh   # creates the "hpc_train" env
```
`build_env.sh` puts conda packages/envs on `$WORK` (keeps `$HOME` under its
50 GB quota), installs PyTorch with CUDA, and verifies `torch.cuda.is_available()`.
Add your `diffsim` / `phaseapt` dependencies to it (or a `requirements.txt`).

> Compute nodes reach the internet **only via the proxy**
> (`http_proxy=http://proxy.nhr.fau.de:80`). That is why packages are installed
> ahead of time, not during the training job.

---

## Daily usage

Put your datasets under `data/diffsim/` and `data/phaseapt/` on your PC, then:

```powershell
# Windows
.\scripts\hpc_run.ps1 -Model diffsim
.\scripts\hpc_run.ps1 -Model phaseapt -Time 12:00:00 -Gres gpu:a100:1 -Constraint a100_80
```
```bash
# Linux / WSL / Git-Bash
scripts/hpc_run.sh diffsim
scripts/hpc_run.sh phaseapt --time 12:00:00 --gres gpu:a100:1 --constraint a100_80
```

The driver syncs code, uploads the dataset *only if it is missing*, submits the
job, waits, and pulls `results/<model>/` (plus SLURM logs) back to your PC.

**Plugging in your models:** edit the two `srun python ...` lines in
[`jobs/train.slurm`](jobs/train.slurm) to call your real entry points, e.g.
`diffsim_train.py` and `phaseapt_train.py`. They receive `--data <dir>` and
`--out <dir>`; write all checkpoints/outputs under `--out` so they come home.

### Useful manual commands (on the cluster)
```bash
squeue -u $USER                       # your queued/running jobs
sacct -j <jobid> -o State,Elapsed     # how a job ended / how long it ran
scancel <jobid>                       # cancel a job
salloc --gres=gpu:a40:1 --time=1:00:00  # interactive GPU shell (debugging)
shownicerquota.pl                     # check your filesystem quotas
```

---

## Important points, limits & pitfalls

- **24 h max walltime on Alex.** For longer training, **checkpoint** and chain
  jobs (resubmit, or `sbatch --dependency=afterok:<jobid>`). Don't design a run
  that must complete in one >24 h shot.
- **Always set `--time` and `--gres`.** Default walltime is just 10 minutes.
- **`$WORK` is not backed up.** Pull results to your PC (the driver does) and
  archive important ones to `$HPCVAULT`.
- **`$HOME` is only 50 GB.** Keep conda envs/packages on `$WORK`
  (`build_env.sh` already configures this).
- **No internet on compute nodes** except via `proxy.nhr.fau.de:80`. Install all
  dependencies beforehand in an interactive job.
- **Never compute on login/dialog nodes** (`alex1`, `alex2`, `csnhr`). They are
  shared frontends — use SLURM jobs.
- **SSH key passphrase is mandatory** — use `ssh-agent` for unattended runs;
  never store an unencrypted private key.
- **Transfers go through `csnhr`.** Prefer `rsync` for large datasets (it
  resumes interrupted transfers). Do **not** use `-z` compression between
  NHR@FAU systems — it can slow transfers down.
- **Match CPU threads to your allocation:** set `OMP_NUM_THREADS` /
  PyTorch `num_workers` to the cores you got (16 per GPU on Alex).
- **Build the env on a GPU node** so the CUDA/driver versions line up with the
  compute hardware.

---

## Sources

- [NHR@FAU documentation home](https://doc.nhr.fau.de/)
- [Alex GPU cluster](https://doc.nhr.fau.de/clusters/alex/)
- [TinyGPU cluster](https://doc.nhr.fau.de/clusters/tinygpu/)
- [SSH access (command line)](https://doc.nhr.fau.de/access/ssh-command-line/)
- [Copying data](https://doc.nhr.fau.de/data/copying/)
- [File systems](https://doc.nhr.fau.de/data/filesystems/)
- [Workspaces](https://doc.nhr.fau.de/data/workspaces/)
- [SLURM batch system](https://doc.nhr.fau.de/batch-processing/batch_system_slurm/)
- [SLURM job-script examples](https://doc.nhr.fau.de/batch-processing/job-script-examples-slurm/)
- [Python environments](https://doc.nhr.fau.de/environment/python-env/)
- [PyTorch on NHR@FAU](https://doc.nhr.fau.de/apps/pytorch/)
- [Getting started / Quick start](https://doc.nhr.fau.de/getting_started/)
