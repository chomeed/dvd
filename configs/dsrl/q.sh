# DSRL + Direct-Q (baseline): DSRL-NA as published, with 10 action-space critics Q^A and 10 noise-space critics Q^W;
# the actor ascends min Q^W. Batch 256, one update per chunk, policy delay 2, replay of 100k chunks. No dynamics
# model and no value model are loaded.
#
#   bash scripts/train.sh dsrl q TASK SEED [STEPS]
#
# The argv is the one the paper's runs were launched with (dev/reference/launchers/launch_hammer_dsrl.sh, ARM=q).

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
if [ -n "${VALUE_INIT:-}" ]; then
  echo "VALUE_INIT belongs to the DVD configs; Direct-Q has no value model" >&2; return 2
fi

GROUP=dsrl_q_$TASK
NAME=${GROUP}_${K}_s$SEED

ARGS=("${COMMON[@]}" --q-critic --n-critics 10 --tau 0.01 --critic-grad-clip 10 --noise-critic-steps 1 --policy-delay 2 --buffer-size 100000
  --batch-size 256 --train-freq 1 --utd 1 --dvd-actor-steps 1)
ARGS+=(--wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --output-dir "$RUNS_ROOT/$NAME")
