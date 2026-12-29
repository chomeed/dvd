# DVD: Online Robot Policy Refinement via Dynamics–Value Decomposition

Code for the ICLR 2027 paper. Models and data: the [DVD collection](https://huggingface.co/collections/chomeed/dvd-6acf4093c7708d288bf0c223) on Hugging Face, one repository per task.

DVD refines a frozen base policy with online RL. In place of a Q-function it uses a **dynamics model** $f$ and a
**value model** $V$, and the policy ascends $\gamma^{H} V(f(s, \mathbf{a}))$ for an action chunk $\mathbf{a}$ of $H$ actions.

## 🧭 Overview

Every stage has a released result on Hugging Face, so there are two ways to run it:

- ⚡ **[With the released models](#-with-the-released-models)**: download stages 1 to 4, then evaluate or refine.
- 🧱 **[From scratch](#-from-scratch)**: make every stage yourself.

| | Stage | In the paper | Command |
|---|---|---|---|
| 1 | 🤖 Base policy | Problem Setup | `pretrain/prior/train_prior.sh` |
| 2 | 🎬 Offline rollouts | Initialization data | `record_rollouts` |
| 3 | 🌍 Dynamics model `f` | One-Step Latent Dynamics Model | `pretrain/dinowm/train_wm.sh` |
| 4 | 📈 Value model `V` | State-Value Model | `pretrain/robometer/`, `pretrain/value/fit_v.sh` |
| 5 | 🚀 Online refinement | Online Policy Refinement | `scripts/train.sh` |
| 6 | 📊 Evaluation | Tasks and Evaluation Protocol | `scripts/eval.sh` |

Tasks (`TASK`): `square_d0`, `square_d1`, `hammer_cleanup_d1`, `threading_d0`, and `lift_peg`
([ManiSkill3](#-maniskill3)). The examples use `square_d0`.

## 🔧 Install

```bash
git clone https://github.com/chomeed/dvd.git && cd dvd
bash scripts/install.sh && conda activate dvd     # about 10 min
```

✅ It prints `TOTAL 11 scripts: 53 pass, 29 skip, 0 fail` and then `Installed.`

## ⚡ With the released models

**Download** the base policy, `f`, `V`, the demonstrations and the paper's refined policies. They come from the task's
repository, here [chomeed/dvd_mimicgen_square_d0](https://huggingface.co/chomeed/dvd_mimicgen_square_d0):

```bash
bash scripts/fetch_assets.sh --task square_d0 --with refined    # 5 GB
bash scripts/build_pixel_cache.sh square_d0                     # decoded demo frames: 46 GB, about 11 min, CPU only
```

**Evaluate a released policy.** No training, 7 to 19 min each, 3 GiB of GPU memory. `G` is the GPU index.

```bash
R=assets/checkpoints/refined_policies/mimicgen/square_d0
G=0 bash scripts/eval.sh $R/dicerl_dvd/seed43/600000.pt     # DICE-RL + DVD        ✅ about 93%
G=0 bash scripts/eval.sh $R/dicerl_q/seed43/600000.pt       # DICE-RL + Direct-Q   ✅ about 81%
G=0 bash scripts/eval.sh $R/dsrl_dvd/seed43/0600003.zip     # DSRL + DVD           ✅ about 92%
G=0 bash scripts/eval.sh $R/dsrl_q/seed43/0600000.zip       # DSRL + Direct-Q      ✅ about 76%
G=0 bash scripts/eval.sh --base-policy square_d0            # base policy alone    ✅ about 72%
```

Each prints its success rate over 100 episodes. Expect a few points either way.

**Refine the base policy yourself** (stage 5):

```bash
G=0 bash scripts/smoke_train.sh dicerl dvd square_d0    # 2000-step check, 10 to 19 min   ✅ ends with "[smoke] PASS"
G=0 bash scripts/train.sh dicerl dvd square_d0 43       # the real run: 600k steps, 8 to 34 h
bash scripts/eval_all.sh 0                              # score its checkpoints on GPU 0
python scripts/results_table.py                         # your success rates next to the paper's
```

`train.sh METHOD EVALUATOR TASK SEED` takes `dicerl` or `dsrl`, then `dvd` (ours) or `q` (Direct-Q).

- A run needs up to 37 GiB of GPU memory and 110 GiB of RAM: `docs/environment.md` has the numbers per run.
- DSRL runs score their own checkpoints while they train, so they skip `eval_all.sh`.
- The paper's runs: `bash scripts/train_all.sh configs/runs/mimicgen.txt 0` (48 runs, seeds 43, 44, 45).
- DICE-RL and DSRL are scored differently. Compare DVD with Direct-Q inside one method.
- Nothing is resumed or overwritten. To redo a run, move its folder in `assets/runs/` away first.

## 🧱 From scratch

Each stage writes where the next one reads. Start every shell with `source scripts/env.sh`, which sets
`$DATA_ROOT`, `$CKPT_ROOT` and `$SPOOL_ROOT`. Every wrapper takes `--print` to show its exact command.

⚠️ Stages 1 to 4 have not been run end to end from this repository yet. If you downloaded the released models,
move them away first: stages 3 and 4 write to the same paths.

### 1. 🤖 Base policy

```bash
bash scripts/fetch_assets.sh --task square_d0 --only base,dataset     # demonstrations and the frozen encoders
TASK=square_d0 STAGE=data    bash pretrain/prior/train_prior.sh       # 9-D state copy of the demonstrations
TASK=square_d0 STAGE=train   bash pretrain/prior/train_prior.sh       # one GPU, 40 GiB, about 4 h
TASK=square_d0 STAGE=install bash pretrain/prior/train_prior.sh       # into $CKPT_ROOT/priors/
G=0 bash scripts/eval.sh --base-policy square_d0                      # ✅ the released one scores about 72%
```

### 2. 🎬 Offline rollouts

100 successful and 100 failed rollouts of the base policy:

```bash
python -m online_rl_mimicgen.record_rollouts --task square_d0 \
  --base-checkpoint $CKPT_ROOT/priors/square_d0_40k_rs9/checkpoints/040000/pretrained_model \
  --reference-root $DATA_ROOT/mimicgen_square_d0_224x224 \
  --output-root $DATA_ROOT --repo-prefix $HF_NAMESPACE/mimicgen_square_d0_224x224_mtdit_flow_40k
```

Or download the released ones: `bash scripts/fetch_assets.sh --task square_d0 --tier offline --only rollouts,scores`.

### 3. 🌍 Dynamics model

```bash
WS_TASK=square_d0 python pretrain/dinowm/build_cache.py         # decoded rollout frames, 17 GB
TASK=square_d0 STAGE=base bash pretrain/dinowm/train_wm.sh      # 5 to 10 h on one GPU
TASK=square_d0 STAGE=cont bash pretrain/dinowm/train_wm.sh      # continues the base model for as many steps again
```

### 4. 📈 Value model

RoboMeter scores the task progress of every rollout frame, and `V` is fitted to those scores.

```bash
cp pretrain/robometer/env/uv.lock third_party/robometer/ && (cd third_party/robometer && uv sync --frozen)   # once
bash scripts/fetch_assets.sh --task square_d0 --with robometer    # the fine-tuned RoboMeter, 9.4 GB
SPOOL=square_d0 bash pretrain/robometer/serve.sh &                # 11 GiB of GPU memory; ready when $SPOOL_ROOT/square_d0/READY exists
WS_TASK=square_d0 python pretrain/robometer/score_rollouts.py \
  --spool $SPOOL_ROOT/square_d0 --out $CKPT_ROOT/rm_scores/square_d0/predictions.parquet
TASK=square_d0 RECIPE=pv4 bash pretrain/value/fit_v.sh            # about 8 min
```

The paper fine-tunes RoboMeter on each task's rollouts. To do that yourself instead of downloading it, follow
`pretrain/robometer/finetune/NOTES.md`.

### 5. 🚀 Online refinement and 6. 📊 Evaluation

The same commands as [above](#-with-the-released-models): `scripts/build_pixel_cache.sh`, `scripts/smoke_train.sh`,
`scripts/train.sh`, `scripts/eval_all.sh`, `scripts/results_table.py`.

## 🦾 ManiSkill3

`lift_peg` (LiftPegUpright) uses the same commands in a second environment with ManiSkill3:

```bash
conda create -n dvd_maniskill3 -c conda-forge python=3.12.14 "ffmpeg=6" -y && conda activate dvd_maniskill3
pip install --no-deps -r requirements.txt -r requirements-maniskill3.txt
cp experiments/maniskill3/env.sh.example experiments/maniskill3/env.sh && source experiments/maniskill3/env.sh    # edit its two paths first

bash scripts/fetch_assets.sh --task lift_peg
bash scripts/build_pixel_cache.sh lift_peg                # 62 GB
G=0 bash scripts/smoke_train.sh dsrl dvd lift_peg
G=0 bash scripts/train.sh dsrl dvd lift_peg 43
```

⚠️ Not run with this code yet. The from-scratch stages cover the MimicGen tasks only.

## 📁 Files

```
dvd/
├── scripts/        # install, fetch_assets, build_pixel_cache, train, smoke_train, eval, eval_all, results_table
├── configs/        # dicerl/{dvd,q}.sh, dsrl/{dvd,q}.sh, tasks.sh, runs/*.txt (the paper's runs)
├── src/            # the RL package: both trainers, the DVD term, dynamics and value models
├── pretrain/       # stages 1 to 4: prior/, dinowm/, robometer/, value/
├── experiments/    # evaluators, the MimicGen wrapper, ManiSkill3 set-up
├── docs/           # environment.md (resources, versions), AGENTS.md (every file, known traps)
├── dev/            # CPU tests, the paper's original launchers
└── assets/         # everything downloaded or produced
```

In the code the base policy is `prior` and the dynamics model is `wm`. The real-robot experiments are not in this
repository.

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

Built on [LeRobot](https://github.com/huggingface/lerobot), [MimicGen](https://github.com/NVlabs/mimicgen),
[robosuite](https://github.com/ARISE-Initiative/robosuite), [ManiSkill3](https://github.com/haosulab/ManiSkill),
[DSRL](https://github.com/ajwagen/dsrl), DICE-RL, DINO-WM, DINOv2 and [RoboMeter](https://github.com/robometer/robometer).
