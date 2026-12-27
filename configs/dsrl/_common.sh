# What the DSRL configs share (sourced by dvd.sh and q.sh; not a config itself).
#
# DSRL-NA: a SAC actor in the noise space of the frozen base policy (the 56-D noise of the 8 executed actions; the
# rest of the 32-step plan is resampled), an image actor (IMPALA encoder), demonstrations mixed into every batch
# (share annealed 1.0 -> 0.1 over the first 40k env steps), exploration ramped in over 75k steps. Every 25k env steps
# a checkpoint is saved and scored in the background: 100 episodes, env seeds 10000-10099, ONE noise draw per chunk
# (no best-of-N), written to <run>/evals/<step>.json and to metrics.jsonl.
#
# COMMON and dsrl_dvd_args are the argv of the paper's runs (dev/reference/launchers/launch_hammer_dsrl.sh), flag for flag.

MODULE=online_rl_mimicgen.baselines.dsrl_dino
source "$(dirname "${BASH_SOURCE[0]}")/../tasks.sh"

K=$((STEPS / 1000))k
COMMON=(--task "$TASK" --variant na --seed "$SEED" --base-output "$PRIOR_DIR"
  --total-env-steps "$STEPS" --save-freq 25000 --image-actor --pixel-feature-dim 128 --pixel-shift-pad 4
  --target-entropy 0.0 --init-rollout-chunks 1000 --action-magnitude 1.0 --lr 1e-4 --layer-size 256 --num-layers 3
  --actor-grad-clip 10 --ent-coef-lr 1.5e-3 --activation mish --log-std-min -5 --executed-noise-only resample
  --progressive-exploration-steps 75000 --expert-ratio 0.3 --adaptive-expert-ratio
  --async-eval-episodes 100 --async-eval-workers 2 --async-eval-seed-start 10000)

# ARGS of a DSRL + DVD run.   dsrl_dvd_args VALUE_DIR ONLINE_DISTILL(0|1) SCRATCH(0|1)
# The eight --value-distill-* flags are always passed, as in the paper's runs; --no-value-distill switches them off
# (TD only), so the spool path is inert unless ONLINE_DISTILL is 1.
dsrl_dvd_args() {
  ARGS=("${COMMON[@]}" --dvd-weight 1.0 --value-model "$1" --dino-pool mqattn
    --dino-wm-ckpt "$WM_CONT"
    --dino-wm-arch 6,6,2048 --dvd-proprio-source predicted --dvd-rows 0 --dvd-fit-rows 64 --value-target-tau 0.005
    --value-distill-robometer "$SPOOL" --value-distill-every 20 --value-distill-batch 256 --value-distill-frames 64
    --value-distill-capacity 20000 --value-distill-mix succ=0.6,fail=0.4 --value-distill-target progress --value-distill-pred)
  if [ "$2" != 1 ]; then ARGS+=(--no-value-distill); fi
  if [ "$3" = 1 ]; then ARGS+=(--value-scratch --value-pool-scratch); fi
  ARGS+=(--batch-size 64 --train-freq 4 --utd 2 --dvd-actor-steps 2 --dvd-fit-utd 0.25 --value-lr 1e-4 --dvd-dynamics-lr 1e-4)
  ARGS+=(--wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --output-dir "$RUNS_ROOT/$NAME")
}
