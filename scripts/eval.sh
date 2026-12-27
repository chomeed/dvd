#!/usr/bin/env bash
# Evaluate ONE policy with the paper's protocol (100 episodes, env seeds 10000-10099):
#
#   bash scripts/eval.sh CHECKPOINT [--out JSON] [--episodes 100] [--seed-start 10000] [evaluator options]
#   bash scripts/eval.sh --base-policy TASK [--out JSON] [--episodes 100] [--seed-start 10000] [evaluator options]
#
#   CHECKPOINT           a DICE-RL checkpoint <run>/checkpoints/<step>.pt   -> best of 16 base-policy samples, ranked by
#                                                                             the run's own evaluator (experiments/eval_bon16.py)
#                        a DSRL checkpoint   <run>/checkpoints/<step>.zip  -> ONE noise draw per chunk, no best-of-N
#                                                                             (online_rl_mimicgen.baselines.eval_dsrl_ckpt)
#                        or a released one: $CKPT_ROOT/refined_policies/<sim>/<task>/<method>_<evaluator>/seed<N>/<step>.pt|.zip
#   --base-policy TASK   the frozen base policy alone, one sample per chunk (experiments/eval_prior.py; MimicGen tasks)
#   --out JSON           result file [<run>/evals/<step>.json; for --base-policy: $RUNS_ROOT/base_policy/<task>.json]
#
# The two refinement methods are scored with different protocols; name the protocol whenever a number is quoted.
# G=<gpu> pins the GPU. Relative paths are taken relative to the directory you call this from. Everything after the
# first argument is handed to the evaluator (its --help lists the options). A checkpoint of the research code (old
# names, the reference machine's paths inside) is accepted as it is: its assets are looked up under $CKPT_ROOT.
# Every DICE-RL checkpoint of a set of runs: scripts/eval_all.sh. DSRL runs score their own checkpoints while training.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$CODE_ROOT/scripts/_tree_guard.sh"
usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 1 ] || usage
case $1 in -h|--help) usage;; esac

BASE=; CKPT=
if [ "$1" = --base-policy ]; then
  [ $# -ge 2 ] || usage
  BASE=$2; shift 2
else
  CKPT=$(realpath -m -s -- "$1"); shift
  [ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT" >&2; exit 2; }
fi
OUT=; ARGS=()
while [ $# -gt 0 ]; do                  # paths become absolute before the cd
  case $1 in
    --out) [ $# -ge 2 ] || usage; OUT=$(realpath -m -s -- "$2"); shift 2 ;;
    --out=*) OUT=$(realpath -m -s -- "${1#*=}"); shift ;;
    --base-output|--base-checkpoint|--value-model|--dino-wm-ckpt|--dataset-root|--config|--prior|--dump)
      [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
      ARGS+=("$1" "$(realpath -m -s -- "$2")"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
export WANDB_MODE=disabled
cd "$CODE_ROOT"
require_this_tree

if [ -n "$BASE" ]; then
  OUT=${OUT:-$RUNS_ROOT/base_policy/$BASE.json}
  mkdir -p "$(dirname "$OUT")"
  exec python experiments/eval_prior.py --task "$BASE" --out "$OUT" ${ARGS[@]+"${ARGS[@]}"}
fi

DIR=$(dirname "$CKPT"); STEM=$(basename "${CKPT%.*}")
if [ "$(basename "$DIR")" = checkpoints ]; then RUN=$(dirname "$DIR"); else RUN=$DIR; fi   # a run directory, or a released folder
OUT=${OUT:-$RUN/evals/$STEM.json}
mkdir -p "$(dirname "$OUT")"
if [ -f "$RUN/config.json" ] && grep -q '"task": *"lift_peg"' "$RUN/config.json"; then require_maniskill3; fi
case $CKPT in
  *.pt)
    exec python experiments/eval_bon16.py --ckpt "$CKPT" --out "$OUT" ${ARGS[@]+"${ARGS[@]}"} ;;
  *.zip)
    CONFIG=()
    case " ${ARGS[*]-} " in *" --config "*) ;; *) CONFIG=(--config "$RUN/config.json") ;; esac
    exec python -m online_rl_mimicgen.baselines.eval_dsrl_ckpt --ckpt "$CKPT" --out "$OUT" ${CONFIG[@]+"${CONFIG[@]}"} ${ARGS[@]+"${ARGS[@]}"} ;;
  *)
    echo "$CKPT: expected a DICE-RL checkpoint (.pt) or a DSRL checkpoint (.zip)" >&2; exit 2 ;;
esac
