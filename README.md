# DVD: Online Robot Policy Refinement via Dynamics–Value Decomposition

Code for the ICLR 2027 paper *Online Robot Policy Refinement via Dynamics–Value Decomposition* (DVD).
Models: [huggingface.co/SRL-shared/dvd](https://huggingface.co/SRL-shared/dvd).

DVD refines a frozen imitation policy with online reinforcement learning. In place of a Q-function, it scores an
action chunk by predicting the next latent state with a **dynamics model** `f` (DINO-WM on frozen DINOv2 features)
and scoring that state with a **value model** `V` (initialised from RoboMeter task progress): the policy ascends
`γ⁸ V(f(s, a))`. This repository runs DVD inside two refinement methods, **DICE-RL** (residual refinement) and
**DSRL** (latent steering), next to the **Direct-Q** baseline of each, on four MimicGen settings and on ManiSkill3
LiftPegUpright.

## Index

- [File structure](#file-structure)
- [Environment setup](#environment-setup)
- [Models and data](#models-and-data)
- [Reproduce: MimicGen](#reproduce-mimicgen)
- [Reproduce: ManiSkill3](#reproduce-maniskill3)
- [Evaluation protocol](#evaluation-protocol)
- [Evaluate the released refined policies](#evaluate-the-released-refined-policies)
- [Ablations and extras](#ablations-and-extras)
- [What was verified](#what-was-verified)
- [Citation](#citation), [License](#license), [Acknowledgements](#acknowledgements)

## File structure

```
dvd/
├── configs/
│   ├── dicerl/{dvd,q}.sh         # DICE-RL + DVD (ours), DICE-RL + Direct-Q
│   ├── dsrl/{dvd,q}.sh           # DSRL + DVD (ours), DSRL + Direct-Q
│   ├── tasks.sh                  # per task: base policy, dynamics model, value model, demo dataset
│   ├── runs/*.txt                # the paper's runs, one per line (scripts/train_all.sh)
│   └── extras/                   # variants the paper does not use (online RoboMeter distillation)
├── scripts/
│   ├── env.sh                    # every path and switch; sourced by all scripts
│   ├── setup_third_party.sh      # MimicGen, DSRL's stable-baselines3 fork, RoboMeter at pinned commits
│   ├── fetch_assets.sh           # models from SRL-shared/dvd and the demo datasets
│   ├── build_pixel_cache.sh      # decoded demonstration frames of a task
│   ├── train.sh                  # ONE run:   train.sh METHOD EVALUATOR TASK SEED [STEPS]
│   ├── train_all.sh              # a list of runs on one GPU
│   ├── smoke_train.sh            # a 2000-step version of one run
│   ├── eval.sh                   # ONE checkpoint, or the base policy
│   ├── eval_all.sh               # every DICE-RL checkpoint of a set of runs
│   └── results_table.py          # success rates per method, evaluator, task and seed, next to the paper's
├── rl/online_rl_mimicgen/        # the RL package: both trainers, the DVD term, dynamics model, value model
├── envs/                         # MimicGen wrapper; ManiSkill3 set-up notes (its wrapper is rl/.../maniskill.py)
├── eval/                         # evaluators: best of 16 (DICE-RL), base policy, paired comparison
├── prior/ dinowm/ robometer/ value/   # optional: how the released base policies, dynamics models and value models were made
├── tests/                        # CPU tests that tie this code to the code that produced the paper's runs
├── reference/                    # verbatim launchers of the paper's runs (provenance; never executed)
├── assets/                       # models, datasets, caches, runs (created by the scripts; git-ignored)
└── AGENTS.md, environment.md     # the full guide; installation details and resources
```

Names: the paper's *base policy* is called `prior` in the code, its *dynamics model* `wm` / `dino_wm`, and the
package keeps its historical name `online_rl_mimicgen` (it also runs the ManiSkill3 task).

## Environment setup

Reference: Ubuntu 24.04, Python 3.12.14, torch 2.11.0 (CUDA 13.0 build), LeRobot 0.6.2, robosuite 1.4.1, MuJoCo 3.2.7,
one NVIDIA GPU with EGL rendering. `requirements.txt` is the complete pinned package set of that environment.

```bash
git clone <this repository> dvd && cd dvd
conda create -n dvd -c conda-forge python=3.12.14 -y && conda activate dvd
pip install --no-deps -r requirements.txt       # --no-deps is required (lerobot 0.6.2 declares numpy<2.3; the pins use 2.3.5)
sudo apt-get install -y ffmpeg                  # ffmpeg 6.x, for torchcodec
bash scripts/setup_third_party.sh               # four source checkouts at pinned commits, into third_party/
bash tests/run_all.sh                           # CPU, no assets needed; must end in "0 fail"
```

One run needs 65 to 131 GiB of host RAM by its end (the replay holds images) and 13 to 37 GiB of GPU memory; a
600k-step run takes 8 to 34 hours on the reference GPU. Details, versions and the EGL note for containers:
`environment.md`. The ManiSkill3 task needs a second environment, described [below](#reproduce-maniskill3).

## Models and data

All models of the paper are in one public repository, [`SRL-shared/dvd`](https://huggingface.co/SRL-shared/dvd), with
one folder per task. One command puts them, and the demonstration dataset, where the code looks:

```bash
hf auth login                                           # see the note on the demo datasets below
bash scripts/fetch_assets.sh --task square_d0 --dry-run # lists every item, its target and size; downloads nothing
bash scripts/fetch_assets.sh --task square_d0           # one task (about 2.5 GB); without --task: all five
bash scripts/build_pixel_cache.sh square_d0             # decoded demo frames, CPU only, 46 GB (see the table)
python tests/configs/test_configs.py                    # test_installed_assets: what a run still misses
```

| On the Hub, `SRL-shared/dvd/<sim>/<task>/` | Goes to (under `assets/checkpoints/`) | Used by |
|---|---|---|
| `base_policy/` | `priors/<name>/checkpoints/<step>/pretrained_model/` | every run |
| `dino_wm/wm_dinov2s14_<tag>.pt` | `wm/<sim>_<task>_224x224_dinowm_<tag>/` | DVD runs |
| `value_model/robometer_progress[_failure_cut]/` | `value/v_dino_robometer_pred_progress_<task>_<tag>_mqattn_pv4[_seg]/` | DVD runs |
| `value_model/mc_return/` | `value/v_dino_mc_return_<task>_<tag>_mqattn_pv4/` | value-initialisation ablation |
| `refined_policies/<method>_<evaluator>/seed<N>/` (`--with refined`) | `refined_policies/<sim>/<task>/<method>_<evaluator>/seed<N>/` | evaluating the paper's policies |
| `robometer/<variant>/` (`--with robometer`, 9.4 GB each) | `robometer/<name>/` | `configs/extras/`, offline labelling |

| Task (paper name) | `TASK` | Demo dataset (`assets/datasets/`) | Pixel cache |
|---|---|---|---|
| Square-D0 | `square_d0` | `mimicgen_square_d0_224x224` (1000 demos) | 46.2 GB |
| Square-D1 | `square_d1` | `mimicgen_square_d1_224x224` | 45.9 GB |
| HammerCleanup-D1 | `hammer_cleanup_d1` | `mimicgen_hammer_cleanup_d1_224x224` | 86.4 GB |
| Threading-D0 | `threading_d0` | `mimicgen_threading_d0_224x224` | 67.6 GB |
| LiftPegUpright (ManiSkill3) | `lift_peg` | `maniskill3_lift_peg_upright_224x224_robotstate9` (1200 demos) | 61.7 GB |

`configs/tasks.sh` says which dynamics model and which value model each method loads on each task; the model card
of the Hub repository has the same table. The frozen DINOv2-S/14 and CLIP ViT-B/16 encoders are fetched into the
Hugging Face cache from their original repositories.

**Demo datasets.** They are separate dataset repositories under the account `HF_NAMESPACE` (default `chomeed`, set
in `scripts/env.sh`). The LiftPegUpright and HammerCleanup-D1 datasets are public; the Square-D0, Square-D1 and
Threading-D0 datasets were still private on 2026-12-24, so fetching them needs a login with read access until they
are made public.

## Reproduce: MimicGen

One run is one command. `METHOD` is `dicerl` or `dsrl`, `EVALUATOR` is `dvd` (ours) or `q` (Direct-Q), `TASK` one of
`square_d0 square_d1 hammer_cleanup_d1 threading_d0`; the paper uses seeds 43, 44, 45 and 600k environment steps.

```bash
# train (G = GPU index). The run directory is assets/runs/<method>_<evaluator>_<task>_600k_s<seed>/
G=0 bash scripts/train.sh dicerl dvd square_d0 43       # DICE-RL + DVD (ours)
G=0 bash scripts/train.sh dicerl q   square_d0 43       # DICE-RL + Direct-Q
G=0 bash scripts/train.sh dsrl   dvd square_d0 43       # DSRL + DVD (ours)
G=0 bash scripts/train.sh dsrl   q   square_d0 43       # DSRL + Direct-Q

# before the first real run on a machine: see the resolved configuration, then a 2000-step run
TRAIN_ONLINE_DRYRUN=1 bash scripts/train.sh dsrl dvd square_d0 43
G=0 bash scripts/smoke_train.sh dsrl dvd square_d0

# all 48 runs of the paper (4 tasks x 2 methods x 2 evaluators x 3 seeds), one after another on one GPU
bash scripts/train_all.sh configs/runs/mimicgen.txt 0 --list     # what would run
bash scripts/train_all.sh configs/runs/mimicgen.txt 0

# evaluate
bash scripts/eval_all.sh 0 --watch 600                  # DICE-RL: best of 16, every 50k checkpoint, GPU 0
                                                        # DSRL runs score their own checkpoints every 25k steps
bash scripts/eval.sh assets/runs/dicerl_dvd_square_d0_600k_s43/checkpoints/600000.pt    # one checkpoint by hand
bash scripts/eval.sh --base-policy square_d0            # the frozen base policy alone

# the table of the paper
python scripts/results_table.py                         # reads assets/runs/; --runs adds one line per run
```

Expected (paper, Table 6): final success rate in percent at 600k steps. For each seed, the mean of its last three
checkpoint evaluations; then mean ± standard deviation over seeds 43, 44, 45. `scripts/results_table.py` prints
exactly this number next to the paper's.

| Method | Evaluator | Square-D0 | Square-D1 | HammerCleanup-D1 | Threading-D0 |
|---|---|---|---|---|---|
| DICE-RL | DVD (ours) | 92.3 ± 1.3 | 58.8 ± 2.3 | 53.7 ± 0.6 | 83.3 ± 1.8 |
| DICE-RL | Direct-Q | 81.0 ± 0.0 | 43.0 ± 4.2 | 42.4 ± 2.9 | 94.0 ± 1.5 |
| DSRL | DVD (ours) | 90.1 ± 3.3 | 56.2 ± 1.4 | 61.3 ± 4.4 | 86.2 ± 5.4 |
| DSRL | Direct-Q | 72.1 ± 1.3 | 39.7 ± 3.8 | 43.2 ± 0.5 | 85.8 ± 1.0 |

Frozen base policy alone (one sample per chunk, 100 episodes): 74 / 38 / 40 / 64 in the column order above.
DICE-RL and DSRL are scored with different protocols ([below](#evaluation-protocol)): compare DVD with Direct-Q
inside one method. One 100-episode evaluation has a standard error of 3 to 5 points, and training is not bitwise
reproducible across GPUs, so expect a seed to land within a few points of the reference, not on it.

## Reproduce: ManiSkill3

LiftPegUpright (`TASK=lift_peg`) uses the same four commands. It needs its own Python environment, the main one plus
ManiSkill3, and GPU rendering through Vulkan:

```bash
conda create -n dvd_maniskill3 -c conda-forge python=3.12.14 -y && conda activate dvd_maniskill3
pip install --no-deps -r requirements.txt -r requirements-maniskill3.txt    # mani_skill 3.0.0b15, sapien 3.0.0b1
cp envs/maniskill3/env.sh.example envs/maniskill3/env.sh                    # edit its two paths; containers: envs/maniskill3/README.md
source envs/maniskill3/env.sh

bash scripts/fetch_assets.sh --task lift_peg            # base policy, dynamics model, value models, demo dataset (public)
bash scripts/build_pixel_cache.sh lift_peg              # 61.7 GB

G=0 bash scripts/smoke_train.sh dsrl dvd lift_peg       # first: a 2000-step run
G=0 bash scripts/train.sh dicerl dvd lift_peg 43        # DICE-RL + DVD (ours)
G=0 bash scripts/train.sh dicerl q   lift_peg 43        # DICE-RL + Direct-Q
G=0 bash scripts/train.sh dsrl   dvd lift_peg 43        # DSRL + DVD (ours)
G=0 bash scripts/train.sh dsrl   q   lift_peg 43        # DSRL + Direct-Q
bash scripts/train_all.sh configs/runs/maniskill3.txt 0 # all 12 runs (seeds 43, 44, 45)

bash scripts/eval_all.sh 0 --watch 600                  # DICE-RL checkpoints, best of 16 (DSRL scores its own)
python scripts/results_table.py
```

Expected. The paper's Table 1 reports LiftPegUpright from in-distribution (ID) initial states:

| | DSRL + Direct-Q | DSRL + DVD (ours) | DICE-RL + Direct-Q | DICE-RL + DVD (ours) |
|---|---|---|---|---|
| Paper, Table 1 (ID) | 80.4 | 88.7 | 94.7 | 95.3 |
| Reference runs, protocol of this repository | 75.6 ± 1.9 (4 seeds) | 84.3 ± 0.9 (4 seeds) | 93.3 (seed 43) | 97.3 (seed 43) |

The second row is what `scripts/results_table.py` computes (mean of the last three evaluations up to 600k, 100
episodes on env seeds 10000-10099) on the reference runs that have evaluations on file. Table 1 was evaluated
separately on the training cluster (DSRL on 300 ID and 200 OOD initial states, DICE-RL on 100 ID and the same 200
OOD); that evaluation, including the out-of-distribution initial states, is not part of this repository yet.
The base policy of this task is an early (10k-step) snapshot. The paper's base-policy numbers (78.0 / 71.0) execute
24 actions per plan, as the policy was trained; the RL methods re-plan every 8 actions, under which the same policy
alone reaches 8%. `scripts/eval.sh --base-policy` covers the MimicGen tasks only.

## Evaluation protocol

Both methods: 100 episodes on environment seeds 10000 to 10099, success = the task succeeds at any step, every
episode reseeds torch, numpy and the simulator with its own seed.

| | DICE-RL | DSRL | base policy |
|---|---|---|---|
| Decision rule | **best of 16** base-policy samples, each corrected by the deterministic residual, ranked by the run's own evaluator (`γ⁸V(f)` for DVD, min-Q for Direct-Q) | **one noise draw** per chunk, no best-of-N | one sample per chunk |
| Checkpoints | every 50k steps | every 25k steps | – |
| When | after the fact: `scripts/eval_all.sh` / `scripts/eval.sh` | during the run, by a background process | `scripts/eval.sh --base-policy TASK` |
| Result | `<run>/evals/<step>.json` | `<run>/evals/<step>.json` and `metrics.jsonl` | `assets/runs/base_policy/<task>.json` |

Always name the protocol next to a number, and never put DICE-RL and DSRL numbers in one comparison.

## Evaluate the released refined policies

The paper's policies after online refinement (seeds 43 and 44 at 600k steps, seed 45 at 1M) are on the Hub:

```bash
bash scripts/fetch_assets.sh --task square_d0 --tier eval --with refined
bash scripts/eval.sh assets/checkpoints/refined_policies/mimicgen/square_d0/dicerl_dvd/seed43/600000.pt    # best of 16
bash scripts/eval.sh assets/checkpoints/refined_policies/mimicgen/square_d0/dsrl_dvd/seed43/0600003.zip    # single draw
```

These files were written by the research code (older names inside, absolute paths of the training machine); the
evaluators read them as they are and look their base policy, dynamics model and value model up under
`assets/checkpoints/`. For LiftPegUpright the DICE-RL seed-43 pair is released.

## Ablations and extras

```bash
VALUE_INIT=mc     bash scripts/train.sh dicerl dvd square_d0 43    # Table 6: value model initialised from Monte Carlo returns
VALUE_INIT=random bash scripts/train.sh dsrl   dvd square_d0 43    # Table 6: randomly initialised value model
bash scripts/train_all.sh configs/runs/ablation_value_init.txt 0   # all 48 runs of that table's ablation rows
bash scripts/train.sh --config configs/extras/dsrl_dvd_distill.sh square_d0 43   # not in the paper: online RoboMeter distillation
```

Retraining the base policies, dynamics models and value models is optional (every run loads the released ones) and
covers the MimicGen tasks: `prior/train_prior.sh`, `dinowm/train_wm.sh`, `robometer/`, `value/fit_v.sh`; each has
`--print`, and `AGENTS.md` section 5.5 is the guide. The real-world experiments of the paper are not in this
repository.

## What was verified

On the machine that produced the MimicGen results, on CPU:

- **Configuration.** For every run above, `scripts/train.sh` produces the argument list of the launcher the paper's
  run was started with, token for token except the run name, and the trainers resolve it to that run's
  configuration key by key: 32 MimicGen cells at two budgets against the reference launchers, the `config.json` of
  114 reference runs (including the paper's 48 and the value-initialisation runs), and the four LiftPegUpright runs
  against the configurations their 14 reference runs logged.
- **Source.** `rl/` differs from the research code that ran only by enumerated, explained edits
  (`tests/rl/source_parity_allowlist.json`); value model, readout and dynamics model give bit-identical outputs under
  both code trees.
- **Results table.** `scripts/results_table.py`, run on the reference runs, reproduces all 32 MimicGen entries of
  the paper's Table 6.
- **Models.** Installed from a copy of the Hub repository, every base policy, dynamics model and value model a run
  names is found, and the best-of-16 scorers of released checkpoints (MimicGen and LiftPegUpright) build.

Not verified: **no training step of this repository has been executed** (the commands above were run only with
their dry-run switches), nothing was run on a GPU, the two environments were not installed from the requirement
files, and nothing was downloaded from the Hub through `scripts/fetch_assets.sh` (the machine is offline). The
ManiSkill3 task was a hook module on top of this package in the reference runs and is ordinary code here
(`rl/online_rl_mimicgen/maniskill.py`); its simulator path has not been executed in this form. Run
`scripts/smoke_train.sh` first on a new machine. `bash tests/run_all.sh` is the gate for any change.

`AGENTS.md` and `environment.md` are the long-form guides (method, every file, pipeline, behaviours kept on
purpose, known traps, resources). Where they still name `scripts/run.sh`, `configs/dice_rl/`, `configs/dsrl/ours.sh`
or the per-asset Hub repositories, the table at the top of `AGENTS.md` gives today's name.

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

No license has been chosen yet; until a `LICENSE` file is added, all rights are reserved by the authors. The
third-party checkouts and the fetched models and datasets carry their own licenses.

## Acknowledgements

This code builds on [LeRobot](https://github.com/huggingface/lerobot), [MimicGen](https://github.com/NVlabs/mimicgen)
and [robosuite](https://github.com/ARISE-Initiative/robosuite), [ManiSkill3](https://github.com/haosulab/ManiSkill),
[DSRL](https://github.com/ajwagen/dsrl) and its stable-baselines3 fork, DICE-RL, DINO-WM,
DINOv2 and [RoboMeter](https://github.com/robometer/robometer).
