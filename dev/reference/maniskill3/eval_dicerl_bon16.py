"""dvd's eval/eval_bon16.py (the DICE-RL protocol: best of 16 prior draws ranked by the run's own critic, 100 episodes)
for a ManiSkill3 DICE-RL checkpoint: applies ms_dicerl_hooks, then runs the evaluator unchanged.
    MS_DSRL=1 <venv_ms python> maniskill_dsrl/eval_dicerl_bon16.py --ckpt <run>/checkpoints/<step>.pt --out <json>
Run from dvd/rl (maniskill_dsrl/eval_dicerl.sbatch does)."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.getcwd())
import ms_dicerl_hooks  # noqa: E402,F401

sys.argv[0] = os.path.join(HERE, "..", "dvd", "eval", "eval_bon16.py")
runpy.run_path(sys.argv[0], run_name="__main__")
