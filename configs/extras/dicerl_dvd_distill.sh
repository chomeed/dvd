# NOT USED IN THE PAPER. DICE-RL + DVD with online RoboMeter distillation: configs/dicerl/dvd.sh, except that the
# value model is also regressed on fresh RoboMeter progress scores of the policy's own episodes every 20 updates
# (the seven --value-distill-* flags and --value-distill-pred below are the only difference).
#
#   bash scripts/train.sh --config configs/extras/dicerl_dvd_distill.sh TASK SEED [STEPS]
#
# Needs the task's RoboMeter server answering on $SPOOL_ROOT/<task> for the whole run
# (bash scripts/robometer_teacher.sh start TASK); a run whose log shows "[rm-distill] DISABLED" lost it and trained
# on with TD only. --value-distill-every counts updates: hammer_cleanup_d1 updates once per chunk and so distils about
# four times more often per env step than the other tasks. Reference runs exist for the four MimicGen tasks
# (configs/README.md).

MODULE=online_rl_mimicgen.train_online
source "$(dirname "${BASH_SOURCE[0]}")/../tasks.sh"
if [ -n "${VALUE_INIT:-}" ]; then echo "VALUE_INIT is not supported by this config" >&2; return 2; fi

K=$((STEPS / 1000))k
GROUP=dicerl_dvd_distill_$TASK
NAME=${GROUP}_${K}_s$SEED

WM=$WM_CONT; ROWS=0
if [ "$TASK" = hammer_cleanup_d1 ]; then WM=$WM_BASE; ROWS=256; fi

ARGS=(--task "$TASK" --method dice_rl --total-env-steps "$STEPS" --residual-scale 1.0 --expert-ratio 0.3 --adaptive-expert-ratio
  --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000 --bon-axis prior --eval-freq 999999999
  --save-freq 50000 --eval-samples 16 --multi-sample-k 4 --value-finetune)
ARGS+=(--value-distill-robometer "$SPOOL" --value-distill-every 20
  --value-distill-batch 256 --value-distill-frames 64 --value-distill-capacity 20000 --value-distill-mix succ=0.6,fail=0.4
  --value-distill-target progress)
ARGS+=(--dino-wm-state-head --dvd-proprio-source predicted --value-distill-pred)
ARGS+=(--value-target-tau 0.005 --batch-size 64
  --dvd-fit-rows 64)
if [ "$TASK" != hammer_cleanup_d1 ]; then ARGS+=(--update-every 4 --compile-parts all); fi
ARGS+=(--bon-source dvd --pixel-obs --pixel-feature-dim 128
  --value-model "$V_PV4" --value-variant v_td --value-intervention none --dvd-weight 1.0 --actor-gradient-source-normal dvd1
  --dvd-finetune-dynamics --dvd-dynamics dino_wm --dvd-rows "$ROWS" --dino-pool mqattn --no-train-critic --actor-train-encoder
  --dino-wm-ckpt "$WM")
ARGS+=(--output-dir "$RUNS_ROOT/$NAME" --wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --step-penalty 0.0 --eval-strategy greedy
  --eval-episodes 0 --no-save-replay --base-output "$PRIOR_DIR" --seed "$SEED")

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
