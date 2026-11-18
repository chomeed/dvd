#!/usr/bin/env bash
# Train a multi_task_dit flow-matching policy on a RoboTwin 2.0 LeRobot dataset with the recipe of the released
# square_d0 prior (chomeed/mimicgen_square_d0_224x224_mtdit_flow_40k_robotstate9, prior/released_runs.json):
# stock LeRobot (pinned 0.6.2 @ 4aaff99b), --policy.objective=flow_matching, every other policy field at its default
# (CLIP ViT-B/16 image + text encoders, 2 obs frames, horizon 32, 24 action steps, DiT 512 x 6 x 8), batch 64,
# seed 1000, 8 workers, Adam 2e-5 (vision x0.1), cosine over all 40k steps, grad clip 10, fp32, no augmentation,
# save every 10k, log every 200.
#
#   TASK=open_laptop [G=0] [MICRO_BATCH=8] [OUT_ROOT=...] bash robotwin/train_mtdit.sh [--print]
#
# Differences from the square_d0 run, all forced by the data or the host:
#   - inputs: the dataset's observation.state (14-D joints: 6 + gripper per arm; already robot proprio only, so no
#     "robotstate9"-style cut) and its FOUR cameras cam_high, cam_left_wrist, cam_right_wrist, cam_front (224x224).
#   - MICRO_BATCH: batch 64 with 4 cameras does not fit the shared 32 GB card; robotwin/lerobot_train_chunked.py
#     splits each batch of 64 into equal slices and takes ONE optimizer step on the summed gradient (same steps,
#     schedule and train_config.json as an unsplit run).
#   - wandb on (project $WANDB_PROJECT [iclr_rebuttal], mode online), --wandb.disable_artifact=true (no checkpoints
#     uploaded to wandb). No in-loop env: success rate is measured per checkpoint by robotwin/eval_loop.sh, which
#     logs to a companion wandb run (the training run never takes a second writer).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHONPATH= source "$ROOT/scripts/env.sh"   # ROS or other PYTHONPATH entries are dropped
TASK=${TASK:?set TASK=<robotwin task>, e.g. open_laptop}
DS_NAME=robotwin2_${TASK}_224x224
DS=$DATA_ROOT/$DS_NAME
RUN=${DS_NAME}_mtdit_flow_40k
OUT_ROOT=${OUT_ROOT:-$(cd "$ROOT/.." && pwd)/outputs}
OUT=$OUT_ROOT/$RUN
export WANDB_PROJECT=${WANDB_PROJECT_OVERRIDE:-iclr_rebuttal} WANDB_MODE=${WANDB_MODE_OVERRIDE:-online}
export MICRO_BATCH=${MICRO_BATCH:-8}
ARGS=(--dataset.repo_id="$HF_NAMESPACE/$DS_NAME" --dataset.root="$DS" --output_dir="$OUT" --job_name="$RUN"
      --batch_size=64 --num_workers=8 --steps=40000 --save_freq=10000 --log_freq=200
      --policy.type=multi_task_dit --policy.objective=flow_matching --policy.device=cuda --policy.push_to_hub=false
      --wandb.enable=true --wandb.disable_artifact=true --wandb.project="$WANDB_PROJECT" --wandb.mode="$WANDB_MODE"
      --eval.batch_size=50)
LAST=$OUT/checkpoints/last/pretrained_model/train_config.json
if [ -f "$LAST" ]; then ARGS+=(--config_path="$LAST" --resume=true); fi
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$CACHE_ROOT/hf_datasets} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONUNBUFFERED=1
if [ "${1:-}" = --print ]; then printf '%s\n' "MICRO_BATCH=$MICRO_BATCH" python robotwin/lerobot_train_chunked.py "${ARGS[@]}"; exit 0; fi
[ -f "$DS/meta/info.json" ] || { echo "no dataset at $DS" >&2; exit 1; }
if [ -e "$OUT" ] && [ ! -f "$LAST" ]; then echo "$OUT exists without checkpoints/last: remove it to start again" >&2; exit 1; fi
cd "$CODE_ROOT"
exec python robotwin/lerobot_train_chunked.py "${ARGS[@]}"
