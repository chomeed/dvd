#!/usr/bin/env bash
# Evaluate every checkpoint of a RoboTwin MT-DiT run as it is saved (every --save_freq), log each result to the
# run's wandb companion, and after the final step upload that checkpoint to the Hub collection.
#
#   RUN_DIR=<outputs>/<run> TASK=open_laptop [EPISODES=100] [WORKERS=2] [FINAL=040000] [UPLOAD=1] [ONCE=1] \
#     bash robotwin/eval_loop.sh
#
# A checkpoint is evaluated once its training_state/ exists and nothing in it changed for MIN_AGE s [120]; its result
# is <run>/evals/<step>.json (robotwin/eval_ckpt.py), videos in <run>/evals/videos/<step>/. The expert-check cache
# is shared by every run of the task: $(dirname RUN_DIR)/robotwin_eval/<task>_demo_clean_expert_check.json.
# Concurrent with training on the same GPU: the policy copy takes ~1.3 GB, each simulator its renderer + cuRobo.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHONPATH= source "$ROOT/scripts/env.sh"
RUN_DIR=${RUN_DIR:?set RUN_DIR}; TASK=${TASK:?set TASK}
EPISODES=${EPISODES:-100} WORKERS=${WORKERS:-2} FINAL=${FINAL:-040000} UPLOAD=${UPLOAD:-1} MIN_AGE=${MIN_AGE:-120}
CACHE=$(dirname "$RUN_DIR")/robotwin_eval/${TASK}_demo_clean_expert_check.json
mkdir -p "$RUN_DIR/evals" "$(dirname "$CACHE")"
export PYTHONNOUSERSITE=1 WANDB_SILENT=true PATH=${DVD_ENV:-$HOME/miniconda/envs/dvd}/bin:$PATH
cd "$CODE_ROOT"
log() { echo "[eval_loop $(date +%F' '%T)] $*"; }

while true; do
  for ck in $(ls -d "$RUN_DIR"/checkpoints/[0-9]* 2>/dev/null | sort); do
    step=$(basename "$ck"); out=$RUN_DIR/evals/$step.json
    [ -f "$out" ] && continue
    [ -d "$ck/training_state" ] && [ -f "$ck/pretrained_model/model.safetensors" ] || continue
    newest=$(find "$ck" -type f -printf '%T@\n' | sort -n | tail -1)
    [ $(( $(date +%s) - ${newest%.*} )) -ge "$MIN_AGE" ] || continue
    log "evaluating $step ($EPISODES episodes, $WORKERS simulators)"
    if python robotwin/eval_ckpt.py --ckpt "$ck/pretrained_model" --task "$TASK" --out "$out" \
         --episodes "$EPISODES" --workers "$WORKERS" --seed-cache "$CACHE" > "$RUN_DIR/evals/eval_$step.log" 2>&1; then
      log "$(tail -1 "$RUN_DIR/evals/eval_$step.log")"
      python robotwin/wandb_log_eval.py --run-dir "$RUN_DIR" 2>&1 | grep -v -i warn | tail -3
    else
      log "eval of $step FAILED (see $RUN_DIR/evals/eval_$step.log); retrying next pass"; sleep 600
    fi
  done
  if [ -f "$RUN_DIR/evals/$FINAL.json" ]; then
    if [ "$UPLOAD" = 1 ] && [ ! -f "$RUN_DIR/evals/UPLOADED_$FINAL" ]; then
      python robotwin/upload_hf.py --run-dir "$RUN_DIR" --step "$FINAL" 2>&1 | tail -2 && touch "$RUN_DIR/evals/UPLOADED_$FINAL"
    fi
    log "final step $FINAL evaluated; done"; exit 0
  fi
  [ "${ONCE:-}" = 1 ] && exit 0
  sleep 300
done
