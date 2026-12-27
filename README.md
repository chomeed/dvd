# DVD: Online Robot Policy Refinement via Dynamics–Value Decomposition

Code for the ICLR 2027 paper. Models: [huggingface.co/SRL-shared/dvd](https://huggingface.co/SRL-shared/dvd).

DVD refines a frozen imitation policy with online RL. Instead of a Q-function, it predicts the next latent state
with a **dynamics model** `f` and scores that state with a **value model** `V`. The policy ascends `γ⁸ V(f(s, a))`.
This repository runs **DVD** and the **Direct-Q** baseline inside two refinement methods, **DICE-RL** and **DSRL**,
on four MimicGen tasks and ManiSkill3 LiftPegUpright.

## 🧭 Quick path

Follow the steps in order. Steps 1 to 4 check a new machine in about an hour, with one task (Square-D0).

| Step | What | Takes | You are done when |
|---|---|---|---|
| [1](#-1-install) | 🔧 Install | | the tests end with `0 fail` |
| [2](#-2-download-models-and-data) | 📦 Download one task | 20 min, 50 GB | the pixel cache file exists |
| [3](#-3-evaluate-a-released-policy) | ✅ Evaluate a released policy | 7 to 19 min each | the success rate is near the table |
| [4](#-4-smoke-train) | 🔥 Smoke-train, 2000 steps | 10 to 19 min each | you see `[smoke] PASS` |
| [5](#-5-train) | 🚀 Train | 8 to 34 h per run | checkpoints appear in `assets/runs/` |
| [6](#-6-evaluate-and-compare) | 📊 Evaluate and compare | | your table sits next to the paper's |

Also here: [🦾 ManiSkill3](#-maniskill3-liftpegupright) · [🧪 Ablations and optional stages](#-ablations-and-optional-stages) ·
[📁 Files](#-files) · [🔬 What has been verified](#-what-has-been-verified)

## 🔧 1. Install

Needs Linux and one NVIDIA GPU with EGL rendering.

```bash
git clone https://github.com/chomeed/dvd.git && cd dvd
conda create -n dvd -c conda-forge python=3.12.14 "ffmpeg=6" -y && conda activate dvd
pip install --no-deps -r requirements.txt      # keep --no-deps
bash scripts/setup_third_party.sh              # MimicGen, DSRL and RoboMeter at pinned commits, into third_party/
bash tests/run_all.sh                          # CPU only, about 4 min
```

✅ The last line reads `TOTAL 11 scripts: 53 pass, 29 skip, 0 fail`.

`requirements.txt` pins everything: torch 2.11.0 (CUDA 13.0), LeRobot 0.6.2, robosuite 1.4.1, MuJoCo 3.2.7.

## 📦 2. Download models and data

```bash
hf auth login                                                              # three demo datasets are still private
bash scripts/fetch_assets.sh --task square_d0 --dry-run                    # lists every item and its size
bash scripts/fetch_assets.sh --task square_d0                              # 2.4 GB, about 10 min
bash scripts/fetch_assets.sh --task square_d0 --tier eval --with refined   # the paper's refined policies, for step 3
bash scripts/build_pixel_cache.sh square_d0                                # 46 GB, CPU only, about 11 min
```

✅ `assets/cache/pixel_cache/pixel_cache_mimicgen_square_d0_224x224_224.npy` exists and is 46 GB.

Everything lands under `assets/`. Leave out `--task` to fetch all five tasks.

| Task | `TASK` | Pixel cache | Demo dataset |
|---|---|---|---|
| Square-D0 | `square_d0` | 46.2 GB | private |
| Square-D1 | `square_d1` | 45.9 GB | private |
| HammerCleanup-D1 | `hammer_cleanup_d1` | 86.4 GB | public |
| Threading-D0 | `threading_d0` | 67.6 GB | private |
| LiftPegUpright (ManiSkill3) | `lift_peg` | 61.7 GB | public |

⚠️ The private datasets sit under the Hub account `chomeed`, so your login needs read access to them.

💡 GPU node without internet: download on a node that has it, then `export HF_OFFLINE=1` before steps 3 to 6.

## ✅ 3. Evaluate a released policy

The fastest end-to-end test: no training, about 3 GiB of GPU memory. `G` is the GPU index.

```bash
R=assets/checkpoints/refined_policies/mimicgen/square_d0
G=0 bash scripts/eval.sh $R/dicerl_dvd/seed43/600000.pt     # DICE-RL + DVD
G=0 bash scripts/eval.sh $R/dsrl_dvd/seed43/0600003.zip     # DSRL + DVD
G=0 bash scripts/eval.sh --base-policy square_d0            # the frozen base policy alone
```

Each runs 100 episodes, prints the running success rate, and writes `<checkpoint folder>/evals/<step>.json`
(base policy: `assets/runs/base_policy/square_d0.json`).

✅ Your number is within a few points of this table (success rate in percent, Square-D0):

| Checkpoint | Training machine | Second machine |
|---|---|---|
| Base policy | 74 | 70 |
| `dicerl_dvd/seed43/600000.pt` | 94 | 92 |
| `dicerl_q/seed43/600000.pt` | 81 | 82 |
| `dsrl_dvd/seed43/0600003.zip` | 94 | 90 |
| `dsrl_q/seed43/0600000.zip` | 76 | 77 |
| `dsrl_dvd/seed44/0600007.zip` | 92 | 96 |
| `dsrl_q/seed44/0600004.zip` | 67 | 76 |

One 100-episode evaluation has a standard error of 3 to 5 points. Seeds 43 and 44 are released at 600k steps and
seed 45 at 1M steps.

💡 An `EGLError` traceback from `__del__` when a script exits, and robosuite's "No private macro file found"
warnings, are harmless.

## 🔥 4. Smoke-train

A 2000-step version of a real run: it loads everything, collects, updates, saves a checkpoint and evaluates it.

```bash
TRAIN_ONLINE_DRYRUN=1 bash scripts/train.sh dsrl dvd square_d0 43   # prints the configuration, starts nothing
G=0 bash scripts/smoke_train.sh dsrl   dvd square_d0                # 19 min, 22 GiB of GPU memory
G=0 bash scripts/smoke_train.sh dicerl dvd square_d0                # 10 min, 37 GiB of GPU memory
```

✅ The output ends with four `[smoke] reached` lines and `[smoke] PASS: assets/runs/smoke/<run name>`.

- The first DSRL run of a task builds its demonstration store, which later runs reuse.
- The success rates a smoke run prints mean nothing.
- To repeat a smoke run, delete its folder under `assets/runs/smoke/` first.

## 🚀 5. Train

One run is one command: `bash scripts/train.sh METHOD EVALUATOR TASK SEED`.

| Argument | Values |
|---|---|
| `METHOD` | `dicerl`, `dsrl` |
| `EVALUATOR` | `dvd` (ours), `q` (Direct-Q) |
| `TASK` | `square_d0`, `square_d1`, `hammer_cleanup_d1`, `threading_d0`, `lift_peg` |
| `SEED` | the paper uses 43, 44, 45 |

```bash
G=0 bash scripts/train.sh dicerl dvd square_d0 43      # DICE-RL + DVD (ours)
G=0 bash scripts/train.sh dicerl q   square_d0 43      # DICE-RL + Direct-Q
G=0 bash scripts/train.sh dsrl   dvd square_d0 43      # DSRL + DVD (ours)
G=0 bash scripts/train.sh dsrl   q   square_d0 43      # DSRL + Direct-Q

bash scripts/train_all.sh configs/runs/mimicgen.txt 0 --list   # the paper's 48 MimicGen runs: what would run
bash scripts/train_all.sh configs/runs/mimicgen.txt 0          # run them one after another on GPU 0
```

A run trains for 600k environment steps and writes to `assets/runs/<method>_<evaluator>_<task>_600k_s<seed>/`.

| Run | GPU memory | Host RAM by the end | Time for 600k steps |
|---|---|---|---|
| DICE-RL + DVD | 37 GiB | 95 to 110 GiB | 8 to 15 h (HammerCleanup-D1: 17 to 30 h) |
| DICE-RL + Direct-Q | 13 GiB | 66 to 80 GiB | 11 to 18 h |
| DSRL + DVD | 22 GiB in the smoke run | 74 to 76 GiB | 8.5 to 17 h |
| DSRL + Direct-Q | not measured | 65 GiB | 22 to 34 h |

⚠️ Nothing is resumed or overwritten. To redo a run, move its folder away first.

## 📊 6. Evaluate and compare

```bash
bash scripts/eval_all.sh 0 --watch 600      # DICE-RL: scores every 50k checkpoint on GPU 0, until the runs end
python scripts/results_table.py             # your success rates next to the paper's
```

DSRL runs score their own checkpoints every 25k steps while they train, so they need no extra command.

✅ Expected, the paper's Table 6: final success rate in percent at 600k steps. Per seed it is the mean of the last
three checkpoint evaluations, then mean ± standard deviation over seeds 43, 44, 45.

| Method | Evaluator | Square-D0 | Square-D1 | HammerCleanup-D1 | Threading-D0 |
|---|---|---|---|---|---|
| DICE-RL | DVD (ours) | 92.3 ± 1.3 | 58.8 ± 2.3 | 53.7 ± 0.6 | 83.3 ± 1.8 |
| DICE-RL | Direct-Q | 81.0 ± 0.0 | 43.0 ± 4.2 | 42.4 ± 2.9 | 94.0 ± 1.5 |
| DSRL | DVD (ours) | 90.1 ± 3.3 | 56.2 ± 1.4 | 61.3 ± 4.4 | 86.2 ± 5.4 |
| DSRL | Direct-Q | 72.1 ± 1.3 | 39.7 ± 3.8 | 43.2 ± 0.5 | 85.8 ± 1.0 |
| Base policy | | 74 | 38 | 40 | 64 |

Training is not bitwise reproducible across GPUs, so expect a seed to land within a few points, not on the number.

**Evaluation protocol.** Every evaluation is 100 episodes on environment seeds 10000 to 10099.

| | DICE-RL | DSRL | Base policy |
|---|---|---|---|
| Action choice | best of 16 base-policy samples, ranked by the run's own evaluator | one noise draw per chunk | one sample per chunk |
| Checkpoints | every 50k steps | every 25k steps | |
| Result file | `<run>/evals/<step>.json` | `<run>/evals/<step>.json` | `assets/runs/base_policy/<task>.json` |

⚠️ The two methods are scored differently. Compare DVD with Direct-Q inside one method, never DICE-RL with DSRL.

## 🦾 ManiSkill3: LiftPegUpright

Same commands with `TASK=lift_peg`, in a second environment with ManiSkill3 and Vulkan rendering.

```bash
conda create -n dvd_maniskill3 -c conda-forge python=3.12.14 "ffmpeg=6" -y && conda activate dvd_maniskill3
pip install --no-deps -r requirements.txt -r requirements-maniskill3.txt
cp envs/maniskill3/env.sh.example envs/maniskill3/env.sh     # edit its two paths
source envs/maniskill3/env.sh

bash scripts/fetch_assets.sh --task lift_peg
bash scripts/build_pixel_cache.sh lift_peg                   # 61.7 GB
G=0 bash scripts/smoke_train.sh dsrl dvd lift_peg            # first: a 2000-step run
G=0 bash scripts/train.sh dicerl dvd lift_peg 43             # likewise: dicerl q, dsrl dvd, dsrl q
bash scripts/train_all.sh configs/runs/maniskill3.txt 0      # all 12 runs
bash scripts/eval_all.sh 0 --watch 600
python scripts/results_table.py
```

✅ Expected, success rate in percent from in-distribution initial states:

| | DSRL + Direct-Q | DSRL + DVD (ours) | DICE-RL + Direct-Q | DICE-RL + DVD (ours) |
|---|---|---|---|---|
| This repository's protocol | 75.6 ± 1.9 | 84.3 ± 0.9 | 93.3 | 97.3 |
| Paper, Table 1 | 80.4 | 88.7 | 94.7 | 95.3 |

- The first row is what `scripts/results_table.py` prints for the original runs: four seeds for DSRL, seed 43 for
  DICE-RL. The paper's Table 1 used a separate, larger evaluation with in-distribution and out-of-distribution
  initial states, which is not in this repository yet.
- `scripts/eval.sh --base-policy` covers the MimicGen tasks only.
- Container notes: `envs/maniskill3/README.md`.

## 🧪 Ablations and optional stages

```bash
VALUE_INIT=mc     bash scripts/train.sh dicerl dvd square_d0 43     # value model initialised from Monte Carlo returns
VALUE_INIT=random bash scripts/train.sh dsrl   dvd square_d0 43     # randomly initialised value model
bash scripts/train_all.sh configs/runs/ablation_value_init.txt 0    # all 48 runs of that ablation
```

Every run loads the released base policy, dynamics model and value model. Remaking them is optional and covers
the MimicGen tasks:

| Stage | Entry point |
|---|---|
| Base policy | `prior/train_prior.sh` |
| Dynamics model (DINO-WM) | `dinowm/train_wm.sh` |
| RoboMeter fine-tuning and scoring | `robometer/finetune/`, `robometer/score_rollouts.py` |
| Value model | `value/fit_v.sh` |

Each has a `--print` switch, and `AGENTS.md` section 5.5 is the guide. The real-robot experiments are not in this
repository.

## 📁 Files

```
dvd/
├── configs/        # dicerl/{dvd,q}.sh, dsrl/{dvd,q}.sh, tasks.sh, runs/*.txt (the paper's runs)
├── scripts/        # env.sh, setup_third_party.sh, fetch_assets.sh, build_pixel_cache.sh,
│                   # train.sh, train_all.sh, smoke_train.sh, eval.sh, eval_all.sh, results_table.py
├── rl/             # the RL package online_rl_mimicgen: both trainers, the DVD term, dynamics and value models
├── envs/           # MimicGen wrapper, ManiSkill3 set-up
├── eval/           # evaluators: best of 16, base policy
├── prior/ dinowm/ robometer/ value/    # optional stages
├── tests/          # CPU tests that tie this code to the code behind the paper's runs
├── reference/      # the paper's original launchers, kept for provenance
└── assets/         # models, datasets, caches and runs, created by the scripts
```

In the code, the base policy is called `prior` and the dynamics model `wm` or `dino_wm`. Longer guides:
`AGENTS.md` (every file and known traps) and `environment.md` (installation details and resources).

## 🔬 What has been verified

| | Training machine | Second machine, Square-D0 |
|---|---|---|
| `scripts/train.sh` builds the paper's launch arguments for every run | ✅ | |
| `results_table.py` reproduces the paper's Table 6 from the original runs | ✅ | |
| CPU tests | ✅ | ✅ |
| Download and pixel cache | | ✅ |
| Evaluation of the released policies | | ✅ |
| Smoke runs, DVD with both methods | | ✅ |
| Fresh install from `requirements.txt` | ❌ | ❌ |
| A full 600k-step run | ❌ | ❌ |
| ManiSkill3 with this code | ❌ | ❌ |

The second machine used an existing environment with the same pinned versions. Run `scripts/smoke_train.sh` first
on any new machine.

## Citation

```bibtex
@inproceedings{cho2027dvd,
  title     = {Online Robot Policy Refinement via Dynamics--Value Decomposition},
  author    = {Cho, Meedeum and Lee, Youngwoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved by the authors. The
third-party checkouts and the fetched models and datasets carry their own licenses.

## Acknowledgements

This code builds on [LeRobot](https://github.com/huggingface/lerobot), [MimicGen](https://github.com/NVlabs/mimicgen),
[robosuite](https://github.com/ARISE-Initiative/robosuite), [ManiSkill3](https://github.com/haosulab/ManiSkill),
[DSRL](https://github.com/ajwagen/dsrl) and its stable-baselines3 fork, DICE-RL, DINO-WM, DINOv2 and
[RoboMeter](https://github.com/robometer/robometer).
