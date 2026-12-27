# DICE-RL + DVD (ours): a residual actor on the frozen base policy, trained by ascending gamma^8 V(f(s, a)) through
# the dynamics model f; exploration and evaluation execute the best of 16 base-policy samples, ranked by the same
# V(f). The value model V starts from the RoboMeter-progress fit and is trained online by TD only; f is fine-tuned
# online on the replay.
#
#   bash scripts/train.sh dicerl dvd TASK SEED [STEPS]
#   VALUE_INIT=mc|random bash scripts/train.sh dicerl dvd TASK SEED [STEPS]     # value-initialisation ablation
#
# hammer_cleanup_d1 differs from the other tasks, as in the paper's runs: the base dynamics model (not the continued
# one), the DVD term on 256 rows per update, one update per chunk and no torch.compile.
# Checkpoints every 50k env steps. The in-loop evaluation is off: scripts/eval_all.sh scores every checkpoint.
#
# The argv below is the one the paper's runs were launched with (dev/reference/launchers/launch_dicerl_ab.sh; VALUE_INIT:
# launch_dicerl_vinit.sh), flag for flag; dev/tests/configs/test_configs.py checks it.

MODULE=online_rl_mimicgen.train_online
source "$(dirname "${BASH_SOURCE[0]}")/../tasks.sh"
value_init

K=$((STEPS / 1000))k
GROUP=dicerl_dvd${INIT_TAG}_$TASK
NAME=${GROUP}_${K}_s$SEED

WM=$WM_CONT; ROWS=0
if [ "$TASK" = hammer_cleanup_d1 ]; then WM=$WM_BASE; ROWS=256; fi
VALUE=("$V_PV4")
if [ "$VALUE_INIT" = mc ]; then VALUE=("$V_MC"); fi
if [ "$VALUE_INIT" = random ]; then VALUE+=(--value-scratch --attn-pool-scratch); fi

ARGS=(--task "$TASK" --method dice_rl --total-env-steps "$STEPS" --residual-scale 1.0 --expert-ratio 0.3 --adaptive-expert-ratio
  --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000 --bon-axis prior --eval-freq 999999999
  --save-freq 50000 --eval-samples 16 --multi-sample-k 4 --value-finetune)
ARGS+=(--dino-wm-state-head --dvd-proprio-source predicted)
ARGS+=(--value-target-tau 0.005 --batch-size 64
  --dvd-fit-rows 64)
if [ "$TASK" != hammer_cleanup_d1 ]; then ARGS+=(--update-every 4 --compile-parts all); fi
ARGS+=(--bon-source dvd --pixel-obs --pixel-feature-dim 128
  --value-model "${VALUE[@]}" --value-variant v_td --value-intervention none --dvd-weight 1.0 --actor-gradient-source-normal dvd1
  --dvd-finetune-dynamics --dvd-dynamics dino_wm --dvd-rows "$ROWS" --dino-pool mqattn --no-train-critic --actor-train-encoder
  --dino-wm-ckpt "$WM")
ARGS+=(--output-dir "$RUNS_ROOT/$NAME" --wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --step-penalty 0.0 --eval-strategy greedy
  --eval-episodes 0 --no-save-replay --base-output "$PRIOR_DIR" --seed "$SEED")

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True      # DVD runs only, as in the paper's runs
