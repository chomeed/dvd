# DICE-RL + Direct-Q (baseline): the same residual actor and best-of-16 selection, but the action evaluator is an
# ensemble of 10 pixel Q networks (IMPALA encoder): the actor ascends min-Q and the 16 base-policy samples are ranked
# by min-Q. No dynamics model and no value model are loaded. One update per chunk, batch 256, no torch.compile.
#
#   bash scripts/train.sh dicerl q TASK SEED [STEPS]
#
# Checkpoints every 50k env steps. The in-loop evaluation is off: scripts/eval_all.sh scores every checkpoint.
#
# The argv below is the one the paper's runs were launched with (dev/reference/launchers/launch_dicerl_ab.sh, ARM=q),
# flag for flag; dev/tests/configs/test_configs.py checks it.

MODULE=online_rl_mimicgen.train_online
source "$(dirname "${BASH_SOURCE[0]}")/../tasks.sh"
if [ -n "${VALUE_INIT:-}" ]; then
  echo "VALUE_INIT belongs to the DVD configs; Direct-Q has no value model" >&2; return 2
fi

K=$((STEPS / 1000))k
GROUP=dicerl_q_$TASK
NAME=${GROUP}_${K}_s$SEED

ARGS=(--task "$TASK" --method dice_rl --total-env-steps "$STEPS" --residual-scale 1.0 --pixel-obs --pixel-feature-dim 128
  --expert-ratio 0.3 --adaptive-expert-ratio --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000
  --bon-axis prior --eval-freq 999999999 --save-freq 50000 --eval-samples 16 --multi-sample-k 4)
ARGS+=(--output-dir "$RUNS_ROOT/$NAME" --wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --step-penalty 0.0 --eval-strategy greedy
  --eval-episodes 0 --no-save-replay --base-output "$PRIOR_DIR" --seed "$SEED")
