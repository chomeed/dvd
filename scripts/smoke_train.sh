#!/usr/bin/env bash
# Smoke test of ONE run on a new machine: a 2000-env-step run that goes through everything a real run goes through
# (assets load, collection, updates, a checkpoint, an evaluation of that checkpoint), then says which stage was reached.
#
#   bash scripts/smoke_train.sh METHOD EVALUATOR TASK
#   bash scripts/smoke_train.sh --config FILE TASK
#
#   METHOD, EVALUATOR, TASK, --config   as for scripts/train.sh
#
# NOT EXECUTED ON THE REFERENCE MACHINE (its memory was committed to the paper's runs); verified there by dry run only
# (TRAIN_ONLINE_DRYRUN=1, RUN_PRINT_ARGV=1). The first real run of this script is itself a test of the script.
#
# The run is the paper's run, argv token for token, with only the budget changed:
#   both      STEPS = SMOKE_STEPS [2000], SEED = 7 unless SEED is set, run directory $RUNS_ROOT/smoke/<run name>,
#             WANDB_MODE=disabled (nothing is logged anywhere), --save-freq SMOKE_SAVE [1000]
#   DICE-RL   nothing else. The in-loop evaluation stays off; afterwards the last checkpoint is scored the paper's way:
#             python experiments/eval_bon16.py --ckpt <last> --episodes SMOKE_EVAL_EPISODES [3]
#   DSRL      --init-rollout-chunks SMOKE_WARMUP_CHUNKS [32]  (base-policy warm-up: 256 env steps instead of 8000, so
#             that updates start inside the budget), --async-eval-episodes SMOKE_EVAL_EPISODES [3] and
#             --async-eval-workers 1 (the run scores its own checkpoints, on 3 episodes instead of 100)
# Everything else is the run's own: the same base policy, dynamics model, value model, demo share, exploration ramp,
# torch.compile where the run compiles. The numbers a smoke run prints mean nothing; only "did every stage happen"
# does.
#
# What it needs: the task's assets, including its pixel cache (python dev/tests/configs/test_configs.py lists what is
# missing); for DSRL the demo store, which the first DSRL run of a task builds in about 20 min and later runs reuse;
# for configs/extras/*_distill.sh the task's RoboMeter server. Memory at start-up is the run's own, not smaller (an
# estimated 31-46 GiB of RAM for DICE-RL + DVD and 23-37 GiB for DICE-RL + Direct-Q; GPU memory as in docs/environment.md).
# About 1 GB of disk.
#
# Environment: G=<gpu>; VALUE_INIT; SEED; SMOKE_STEPS, SMOKE_SAVE, SMOKE_EVAL_EPISODES, SMOKE_WARMUP_CHUNKS;
# TRAIN_ONLINE_DRYRUN=1 prints "DRYRUN_CONFIG <json>" for the smoke argv and starts nothing; RUN_PRINT_ARGV=1 prints the
# argv. Exit status: 0 only if collection, updates, a checkpoint and an evaluation all happened.
# Nothing is overwritten: an existing $RUNS_ROOT/smoke/<run name> must be removed by hand before a second try.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$CODE_ROOT/scripts/_tree_guard.sh"
usage() { sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
if [ "${1:-}" = --config ]; then
  [ $# -eq 3 ] || usage
  [ -f "$2" ] || { echo "no such config: $2" >&2; exit 2; }
  CFG=$(realpath "$2"); TASK=$3
else
  [ $# -eq 3 ] || usage
  case $1 in dicerl|dsrl) ;; *) echo "METHOD must be dicerl or dsrl (got '$1')" >&2; exit 2;; esac
  case $2 in dvd|q) ;; *) echo "EVALUATOR must be dvd or q (got '$2')" >&2; exit 2;; esac
  CFG=$CODE_ROOT/configs/$1/$2.sh; TASK=$3
fi
SEED=${SEED:-7}; STEPS=${SMOKE_STEPS:-2000}; SAVE=${SMOKE_SAVE:-1000}
EPISODES=${SMOKE_EVAL_EPISODES:-3}; WARMUP=${SMOKE_WARMUP_CHUNKS:-32}
case $SEED$STEPS$SAVE$EPISODES$WARMUP in *[!0-9]*) echo "SEED and the SMOKE_* values must be integers" >&2; exit 2;; esac
if [ "$STEPS" -lt 1000 ] || [ "$SAVE" -gt "$STEPS" ] || [ "$EPISODES" -lt 1 ]; then
  echo "need SMOKE_STEPS >= 1000 (the run name counts in thousands), SMOKE_SAVE <= SMOKE_STEPS, SMOKE_EVAL_EPISODES >= 1" >&2; exit 2
fi

export RUNS_ROOT=$RUNS_ROOT/smoke WANDB_MODE=disabled
source "$CFG"          # sets MODULE NAME GROUP ARGS, exactly as for scripts/train.sh
METHOD=dicerl
if [ "$MODULE" = online_rl_mimicgen.baselines.dsrl_dino ]; then METHOD=dsrl; fi
if [ "$METHOD" = dsrl ] && [ $(( WARMUP * 8 )) -ge "$STEPS" ]; then
  echo "SMOKE_WARMUP_CHUNKS x 8 env steps must be below SMOKE_STEPS, or no update happens" >&2; exit 2
fi
export WANDB_RUN_GROUP=smoke
ARGS+=(--save-freq "$SAVE")
if [ "$METHOD" = dsrl ]; then
  ARGS+=(--init-rollout-chunks "$WARMUP" --async-eval-episodes "$EPISODES" --async-eval-workers 1)
fi
RUN=$RUNS_ROOT/$NAME
DISTILS=no
if printf '%s\n' "${ARGS[@]}" | grep -qx -- '--value-distill-robometer' && ! printf '%s\n' "${ARGS[@]}" | grep -qx -- '--no-value-distill'; then
  DISTILS=yes
fi

if [ -n "${RUN_PRINT_ARGV:-}" ]; then
  printf '%s\n' "@MODULE=$MODULE" "@NAME=$NAME" "@RUN=$RUN" "@DISTILS=$DISTILS" \
    "@ENV=PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}" "${ARGS[@]}"
  exit 0
fi
cd "$CODE_ROOT"
require_this_tree
if [ -n "${TRAIN_ONLINE_DRYRUN:-}" ]; then
  if [ "$MODULE" = online_rl_mimicgen.train_online ]; then exec python -m "$MODULE" "${ARGS[@]}"; fi
  exec python scripts/resolve_config.py "$MODULE" "${ARGS[@]}"
fi
if [ -e "$RUN" ]; then echo "$RUN exists (an earlier smoke run): look at it, then remove it yourself to run again" >&2; exit 1; fi
if [ $DISTILS = yes ] && ! bash "$CODE_ROOT/scripts/robometer_teacher.sh" check "$TASK"; then
  echo "this config distils from the $TASK RoboMeter server and none answers: bash scripts/robometer_teacher.sh start $TASK" >&2
  exit 1
fi

if [ "$SIM" = maniskill3 ]; then require_maniskill3; fi
mkdir -p "$RUNS_ROOT"
echo "[smoke] $NAME: $STEPS env steps, checkpoint every $SAVE, eval on $EPISODES episodes -> $RUN"
rc=0
python -m "$MODULE" "${ARGS[@]}" || rc=$?
echo "[smoke] trainer exit status $rc"

LAST=
if [ "$METHOD" = dicerl ]; then
  for f in "$RUN"/checkpoints/*.pt; do
    s=$(basename "$f" .pt)
    if [[ $s =~ ^[0-9]+$ ]] && [ $((10#$s)) -gt 0 ]; then LAST=$f; fi          # the glob is sorted: the highest step wins
  done
  if [ $rc -eq 0 ] && [ -n "$LAST" ]; then
    mkdir -p "$RUN/evals"
    OUT=$RUN/evals/$(basename "$LAST" .pt)
    echo "[smoke] best-of-16 eval of $(basename "$LAST") on $EPISODES episodes (log $OUT.log)"
    python experiments/eval_bon16.py --ckpt "$LAST" --episodes "$EPISODES" --out "$OUT.json" > "$OUT.log" 2>&1 \
      || echo "[smoke] the evaluator failed: $(tail -n 1 "$OUT.log")"
  fi
fi

# What happened, read from what the run wrote. The four stages must all be there.
RC=$rc python - "$RUN" "$METHOD" <<'PY'
import glob, json, os, sys
run, method = sys.argv[1], sys.argv[2]
rows = []
try:
    with open(os.path.join(run, "metrics.jsonl")) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
except OSError:
    pass
train = [r for r in rows if r.get("kind") == "train"]
episodes = [r for r in rows if r.get("kind") == "episode"]
steps = max([int(r.get("env_steps", 0)) for r in rows] or [0])
updates = max([int(r.get("updates", 0)) for r in train] or [0])
pattern = "*.pt" if method == "dicerl" else "*.zip"
checkpoints = sorted(os.path.basename(p) for p in glob.glob(os.path.join(run, "checkpoints", pattern))
                     if os.path.basename(p).split(".")[0].isdigit() and int(os.path.basename(p).split(".")[0]) > 0)
evals = {}
for path in sorted(glob.glob(os.path.join(run, "evals", "*.json"))):
    if path.endswith(".partial.json"):
        continue
    try:
        result = json.load(open(path))
        evals[os.path.basename(path)] = f"{result['success_rate']:.0f}% of {result.get('episodes', '?')} episodes"
    except (OSError, ValueError, KeyError):
        pass
stages = [("collection", bool(episodes) or steps > 0, f"{steps} env steps, {len(episodes)} finished episodes"),
          ("updates", updates > 0, f"{updates} gradient updates in {len(train)} logged windows"),
          ("checkpoint", bool(checkpoints), ", ".join(checkpoints) or "none"),
          ("evaluation", bool(evals), "; ".join(f"{k}: {v}" for k, v in evals.items()) or "no result file")]
for name, reached, detail in stages:
    print(f"[smoke] {'reached' if reached else 'MISSING'}  {name:<11} {detail}")
ok = all(reached for _, reached, _ in stages) and os.environ["RC"] == "0"
print(f"[smoke] {'PASS' if ok else 'FAIL'}: {run}" + ("" if ok else "   (the trainer's own messages are above; evals/*.log for the evaluation)"))
sys.exit(0 if ok else 1)
PY
