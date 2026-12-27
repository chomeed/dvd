# configs/

One file per refinement method and action evaluator, parametrised by task, seed and budget:

```bash
bash scripts/train.sh METHOD EVALUATOR TASK SEED [STEPS]        # = configs/METHOD/EVALUATOR.sh; STEPS defaults to 600000
bash scripts/train.sh --config FILE TASK SEED [STEPS]           # any other config file
TRAIN_ONLINE_DRYRUN=1 bash scripts/train.sh ...                 # print the resolved configuration, start nothing
bash scripts/train_all.sh configs/runs/<list>.txt GPU [--list]  # a list of runs, one after another
```

| file | run | loads |
|---|---|---|
| `dicerl/dvd.sh` | DICE-RL + DVD (ours) | base policy; continued dynamics model (hammer_cleanup_d1: base model); RoboMeter-progress value model |
| `dicerl/q.sh` | DICE-RL + Direct-Q | base policy |
| `dsrl/dvd.sh` | DSRL + DVD (ours) | base policy; continued dynamics model; RoboMeter-progress value model (square_d1, threading_d0: the fit on failure-cut labels) |
| `dsrl/q.sh` | DSRL + Direct-Q | base policy |
| `dsrl/_common.sh` | what the two DSRL configs share | |
| `tasks.sh` | the per-task table of those files; `TASK` is `square_d0`, `square_d1`, `threading_d0`, `hammer_cleanup_d1` (MimicGen) or `lift_peg` (ManiSkill3 LiftPegUpright) | |

In the DVD configs the value model is trained online by TD only, and the dynamics model is fine-tuned on the replay.
`VALUE_INIT=mc` starts the value model from the Monte Carlo return fit, `VALUE_INIT=random` from random weights
(the paper's value-initialisation ablation, Table 6); the default is `robometer`.

Run lists (`runs/`), one run per line, all at 600k steps with seeds 43, 44, 45:

| list | runs |
|---|---|
| `mimicgen.txt` | the paper's 48 MimicGen runs: 2 methods x 2 evaluators x 4 tasks x 3 seeds |
| `maniskill3.txt` | the paper's 12 LiftPegUpright runs (they need the ManiSkill3 environment) |
| `ablation_value_init.txt` | 48 runs: `VALUE_INIT=mc` and `random`, both methods, 4 MimicGen tasks |
| `extras_distill.txt` | 18 runs with online RoboMeter distillation; not in the paper |

The reference seed-45 runs were launched with a budget of 1,000,000 steps and are scored at 600k like the others;
the budget enters no schedule.

## extras/: not used in the paper

`extras/dicerl_dvd_distill.sh` and `extras/dsrl_dvd_distill.sh` are the DVD configs with online RoboMeter
distillation: the value model is also regressed on fresh RoboMeter progress scores of the policy's own episodes.
They need the task's RoboMeter model (`bash scripts/fetch_assets.sh --task TASK --with robometer`) served for the
whole run (`bash scripts/robometer_teacher.sh start TASK`, in RoboMeter's own Python 3.10 environment;
`docs/environment.md`, section 4). Reference runs exist for DICE-RL on the four MimicGen tasks and for DSRL on square_d0
and hammer_cleanup_d1; final success (the metric of `scripts/results_table.py`, 3 seeds): DICE-RL 91.9 / 57.1 /
56.2 / 89.3 on Square-D0 / Square-D1 / HammerCleanup-D1 / Threading-D0, DSRL 90.7 on Square-D0 and 56.3 on
HammerCleanup-D1.

## How the configs are tied to the paper's runs

The argument list of each config is the one of the launcher the paper's runs were started with
(`dev/reference/launchers/`, `dev/reference/maniskill3/`), token for token, with the method's flags spelled `dvd` (the
research code said `svg`) and the paths taken from the roots of `scripts/env.sh`. Only the run name differs: a run is
named `<method>_<evaluator>[_mcinit|_randinit|_distill]_<task>_<steps/1000>k_s<seed>`, and that name is also its
wandb group stem. `dev/tests/configs/test_configs.py` checks every config against golden files generated from those
launchers and against the `config.json` of the reference runs; `dev/tests/configs/_cells.py` maps each golden file
(named after the launcher's arm: `ours`, `oursmc`, `randv`, `oursdist`, ...) to the command above.

Two behaviours of the base policy are part of every MimicGen number and are not configurable: it is conditioned on
the task id string (not the instruction sentence) and on a duplicated current frame (`docs/AGENTS.md`, section 8). On
LiftPegUpright the base policy is conditioned on its training sentence.
