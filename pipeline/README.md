# Running the experiments

Every experiment run is a **spec file**, `experiments/<part>/specs/<name>.json`. A spec names a `run_id`, a `stage`, a `purpose`, an `image` (`base` or `kernels`), optional `inputs` (files from earlier runs, copied in before the run starts) and `steps` (a list of command lines). This folder holds what is needed to run a spec on any machine with an NVIDIA GPU:

| File | What it is |
|---|---|
| [`run.py`](run.py) | The step runner. Runs a run folder's steps in order (or in parallel, one per GPU, when the spec's `after` field allows), marks each finished step, and resumes at the first unfinished one when restarted. |
| [`local.py`](local.py) | Stages a spec under `runs/local/<run_id>/` on this machine and starts `run.py`. |
| [`environment/Dockerfile`](environment/Dockerfile) | The `base` image: Python 3.12, PyTorch 2.7.1 (CUDA 11.8 build), Transformers 5.22.2, Accelerate 1.15.0. |
| [`environment/Dockerfile.kernels`](environment/Dockerfile.kernels) | The `kernels` image (the default): `base` plus flash-linear-attention 0.6.0 and gcc, which speeds up Qwen3.5's linear-attention layers. |
| [`environment/requirements-base.txt`](environment/requirements-base.txt), [`requirements-kernels.txt`](environment/requirements-kernels.txt) | The exact packages of each image (`pip freeze`). |

## 1. Environment

Use one of these. Both give the exact package versions every result in `docs/REPORT.md` since Part 2 was produced with.

**Docker** (as the runs on the A6000 server):

```sh
docker build -t slm-decomposition:torch2.7.1-tf5.22.2 -f pipeline/environment/Dockerfile .
docker build -t slm-decomposition:torch2.7.1-tf5.22.2-kernels -f pipeline/environment/Dockerfile.kernels .
docker run --gpus all -it -v "$PWD":/work -w /work slm-decomposition:torch2.7.1-tf5.22.2-kernels bash
pip install --no-deps -e .
```

Containers must set `USER` and `LOGNAME` (e.g. `-e USER=$USER -e LOGNAME=$USER`); otherwise flash-linear-attention fails to import and generation silently falls back to slower kernels.

**A virtual environment** (as the runs on the V100 cluster): Python 3.12, then

```sh
python -m venv .venv && . .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install --no-deps -r pipeline/environment/requirements-kernels.txt   # or requirements-base.txt without the kernels
pip install --no-deps -e .
```

The CUDA 11.8 build runs on drivers from 520 on. With a newer driver, a newer CUDA build of the same PyTorch version also works; record it if you use one.

**GPU precision.** Models load in bfloat16 by default (`configs/*.yaml`, `model.dtype: auto`). On GPUs without native bfloat16 (e.g. V100), set `SLM_DTYPE=float32`, as every V100 run did (its spec has `"env": {"SLM_DTYPE": "float32"}`). float32 doubles memory: a 4B model needs about 32 GB for training. Outputs differ slightly between bfloat16 and float32 (98% of translations identical in our check), so compare results only within one GPU type.

**Models** are downloaded from Hugging Face on first use at the revisions pinned in `configs/*.yaml` (Qwen3.5-0.8B `2fc06364`, 2B `15852e8c`, 4B `851bf6e8`; about 2, 5 and 9 GB). Set `HF_HOME` to choose where they go, and `HF_HUB_OFFLINE=1` once they are there.

**Public datasets** used to build `data/` (CLUTRR, ProofWriter, MedCalc-Bench, the NLI sets) are read from `$SLM_EXTERNAL` (default `~/SLMsDecomposition-runs/external`). The built panels are already in `data/`, so this is needed only to rebuild them; each data folder's README and its builder module's docstring say where the source comes from and how it is checked. Read downloaded files with `python -I`.

**Check the setup:** `python -m pytest -q` (98 tests, CPU only, about 30 s).

## 2. Run a spec

```sh
python pipeline/local.py experiments/4-step-solving/specs/sbd-anchor.json --gpus 0
python pipeline/local.py experiments/3-translation/specs/p1-translate.json --gpus 0,1   # independent steps run in parallel
```

Outputs go to `runs/local/<run_id>/out/` (`--root` changes the folder). Restarting the same command resumes at the first unfinished step; the inference and scoring CLIs also resume their own partial work.

**Inputs from earlier runs.** Many specs start from an earlier run's weights or outputs, listed in `inputs` with the path where that run was stored here (`runs/a6000/<run>/...` or `runs/v100/<run>/...`). Run the earlier spec first, then point each input at your copy:

```sh
python pipeline/local.py experiments/4-step-solving/specs/sbd-anchor.json --gpus 0 \
    --input out/weights/0.8b-T.pt=runs/local/sb-b0-0.8b-T-2/out/0.8b-T/checkpoint-800.pt
```

`local.py` lists every missing input before it starts. A spec's steps can also read another run under the same root as `{runs}/<run_id>/...`.

**Order of runs.** Each part's README lists its runs with the plan section they belong to; the plan section says which runs feed which. Scoring runs (`*-score`) need their generation runs (`*-g1`, `*-g2`, ...). Each part's `make_*.py` regenerates its specs.

**Analysis.** Each part's `analysis/` scripts read the fetched run folders and write `results/`. Their docstrings give the command lines; pass your run folders with `--dir`, `--run` or `--runs` as each script documents (the defaults point at `runs/a6000/...` and `runs/v100/...`).

## 3. Compute

The 0.8B and 2B fit any 24 GB GPU for inference; training the 4B needs 48 GB in bfloat16 (A6000) or 32 GB in float32 with gradient checkpointing (V100). Typical times on one A6000: training a 0.8B LoRA step solver 26 minutes; scoring one D16 dev panel at k = 1, 2, 4 about 10 minutes; one CLUTRR test set (1,800 stories) translated greedily by both translators about 1 hour. The specs' `purpose` fields and the plan give each study's measured times.
