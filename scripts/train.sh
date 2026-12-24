#!/usr/bin/env bash
# Train ONE run in the foreground:
#
#   bash scripts/train.sh METHOD EVALUATOR TASK SEED [STEPS]
#   bash scripts/train.sh --config FILE TASK SEED [STEPS]
#
#   METHOD     dicerl (DICE-RL, residual refinement) | dsrl (DSRL, latent steering)
#   EVALUATOR  dvd (ours: dynamics-value decomposition) | q (Direct-Q baseline)       = configs/METHOD/EVALUATOR.sh
#   TASK       square_d0 | square_d1 | threading_d0 | hammer_cleanup_d1 (MimicGen) | lift_peg (ManiSkill3 LiftPegUpright)
#   SEED       the paper uses 43, 44 and 45
#   STEPS      environment steps [600000, the paper's budget]
#   --config   any other config file, e.g. configs/extras/dsrl_dvd_distill.sh
#
# Environment (besides everything scripts/env.sh honours):
#   G=<gpu>                  pin the run to one GPU (CUDA device and render device)
#   VALUE_INIT=mc|random     DVD configs only: the value-initialisation ablation [robometer]
#   TRAIN_ONLINE_DRYRUN=1    print "DRYRUN_CONFIG <json>", the configuration the trainer resolves, and start nothing
#   RUN_PRINT_ARGV=1         print @MODULE= @NAME= @GROUP= @ENV= lines and then the argv, one token per line, and exit
#
# The run directory is $RUNS_ROOT/<METHOD>_<EVALUATOR>_<TASK>_<STEPS/1000>k_s<SEED>; both trainers refuse to start in
# a populated one. The code that runs is always this checkout's (scripts/_tree_guard.sh). A first, short run on a new
# machine: scripts/smoke_train.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$CODE_ROOT/scripts/_tree_guard.sh"
usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 1 ] || usage
if [ "$1" = --config ]; then
  [ $# -ge 4 ] && [ $# -le 5 ] || usage
  CFG=$2; shift 2
  [ -f "$CFG" ] || { echo "no such config: $CFG" >&2; exit 2; }
  CFG=$(realpath "$CFG")
else
  [ $# -ge 4 ] && [ $# -le 5 ] || usage
  case $1 in dicerl|dsrl) ;; *) echo "METHOD must be dicerl or dsrl (got '$1')" >&2; exit 2;; esac
  case $2 in dvd|q) ;; *) echo "EVALUATOR must be dvd or q (got '$2')" >&2; exit 2;; esac
  CFG=$CODE_ROOT/configs/$1/$2.sh; shift 2
fi
TASK=$1; SEED=$2; STEPS=${3:-600000}
case $SEED$STEPS in *[!0-9]*) echo "SEED and STEPS must be integers (got '$SEED' '$STEPS')" >&2; exit 2;; esac

source "$CFG"          # sets MODULE NAME GROUP ARGS (and exports what the run needs in its environment)
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-$GROUP}

if [ -n "${RUN_PRINT_ARGV:-}" ]; then
  printf '%s\n' "@MODULE=$MODULE" "@NAME=$NAME" "@GROUP=$WANDB_RUN_GROUP" \
    "@ENV=PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}" "${ARGS[@]}"
  exit 0
fi
cd "$CODE_ROOT"
require_this_tree
if [ -n "${TRAIN_ONLINE_DRYRUN:-}" ]; then
  # train_online prints its own DRYRUN_CONFIG and returns; dsrl_dino has no dry run, so its parser is called for it
  if [ "$MODULE" = online_rl_mimicgen.train_online ]; then exec python -m "$MODULE" "${ARGS[@]}"; fi
  exec python scripts/resolve_config.py "$MODULE" "${ARGS[@]}"
fi
if [ "$SIM" = maniskill3 ]; then require_maniskill3; fi
mkdir -p "$RUNS_ROOT"
echo "[train] $MODULE -> $RUNS_ROOT/$NAME (wandb $WANDB_MODE: $WANDB_PROJECT / $WANDB_RUN_GROUP)"
exec python -m "$MODULE" "${ARGS[@]}"
