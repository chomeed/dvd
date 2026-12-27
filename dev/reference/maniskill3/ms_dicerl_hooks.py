"""DICE-RL (dvd's train_online --method dice_rl and eval/eval_bon16.py, unmodified) on the ManiSkill3 tasks.

Imported on top of ms_dsrl_patch (MS_DSRL=1 applies that at interpreter start: TASKS, make_env, the language config).
It adds the one thing DICE-RL needs beyond DSRL: train_online passes a 4th positional argument (the insertion config)
to make_env, in train() and in eval_bon16, which the DSRL hook does not take. ManiSkill tasks have no insertion config,
so a truthy one is refused.

Launch the trainer through the patched module object, never with `python -m online_rl_mimicgen.train_online`
(-m executes the file again as a fresh __main__ whose make_env is the unpatched one):
    python -c 'import ms_dicerl_hooks; from online_rl_mimicgen.train_online import main; main()' <argv>
maniskill_dsrl/run_dicerl.sbatch does this; maniskill_dsrl/eval_dicerl_bon16.py is the evaluator's entry point.
"""
import online_rl_mimicgen.common as common

if not getattr(common, "MS_DSRL_PATCHED", False):
    raise RuntimeError("ms_dsrl_patch is not applied: run with MS_DSRL=1 and the mtdit_eval/venv_ms python")

import online_rl_mimicgen.train_online as T  # noqa: E402
from ms_dsrl_patch import MS_TASKS  # noqa: E402

_make_env = T.make_env      # ms_dsrl_patch's hook: (task, horizon=None, reward_shaping=False, **kw)


def make_env(task, horizon=None, reward_shaping=False, insertion=None, **kw):
    if task in MS_TASKS:
        if insertion:
            raise ValueError(f"{task}: ManiSkill tasks take no insertion config (got {insertion!r})")
        return _make_env(task, horizon, reward_shaping, **kw)
    return _make_env(task, horizon, reward_shaping, insertion, **kw)


T.make_env = make_env
print("[ms-dicerl] train_online.make_env wrapped for ManiSkill tasks", flush=True)
