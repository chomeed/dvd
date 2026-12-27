#!/usr/bin/env bash
# One DICE-RL cell on a ManiSkill3 task: dvd's unmodified trainer (online_rl_mimicgen.train_online --method dice_rl)
# with the maniskill_dsrl hooks (MS_DSRL=1 + ms_dicerl_hooks).
#   sbatch -J <name> [-p .. -q ..] maniskill_dsrl/run_dicerl.sbatch <q|dvd> <task> <seed> [steps]
# ARGS = dvd/configs/dice_rl/q.sh and dvd.sh with DISTILL=tdonly (the paper recipe outside square_d0; non-hammer
# branch: --update-every 4 --compile-parts all, the continuation WM, --dvd-rows 0), token for token, except the paths:
#   prior  outputs/maniskill_dsrl/priors/<PRIOR>, the DSRL cells' prior
#   V      v_dino_robometer_pred_progress_<task>_ph_conv_150k_mqattn_pv4, the progress-distilled pv4 V (dvd.sh's V_PV4)
#   WM     the continuation world model, through an alias directory mimicgen_<task>_224x224_dinowm_<tag>
#          (train_online refuses a --dino-wm-ckpt whose path lacks that string; the alias links the maniskill3_ one)
#   out    outputs/maniskill_dsrl/runs_dicerl/<name>, wandb iclr_rebuttal, group <task>_dicerl_{q,dvd}
# Evaluation is off in the run, as in the campaign: maniskill_dsrl/eval_dicerl.sbatch scores each checkpoint (best of 16).
# DVD needs a 48 GB+ card (37 GiB on the reference machine; an earlier copy on a 24 GB 3090 ran out of memory), Q fits 24 GB.
# SMOKE=1: SMOKE_STEPS (2000) env steps, a checkpoint every 1000, wandb off, run name *_smoke<job id>.
# DRYRUN=1 prints the argv; TRAIN_ONLINE_DRYRUN=1 lets the trainer print its resolved config and exit.
#SBATCH -t 3-00:00:00
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH -o /scratch2/chomeed/iclr2027_rebuttal/maniskill_dsrl/logs/%x_%j.log
set -euo pipefail
ARM=${1:?q|dvd}; TASK=${2:?task}; SEED=${3:?seed}; STEPS=${4:-600000}
ROOT=/scratch2/chomeed/iclr2027_rebuttal
OUT=$ROOT/outputs/maniskill_dsrl
case "$TASK" in
  lift_peg)      PRIOR=${PRIOR:-lift_peg_10k};      DATASET=maniskill3_lift_peg_upright_224x224_robotstate9 ;;
  peg_insertion) PRIOR=${PRIOR:-peg_insertion_20k}; DATASET=maniskill3_peg_insertion_side_224x224_robotstate9 ;;
  *) echo "unknown task $TASK" >&2; exit 2 ;;
esac
BASE_TAG=ph_conv_150k; WM_TAG=${BASE_TAG}_cont150k
ALIAS=$ROOT/outputs/dinowm/wm_alias/mimicgen_${TASK}_224x224_dinowm_${WM_TAG}
mkdir -p "$(dirname "$ALIAS")"
[ -e "$ALIAS" ] || ln -sfn "$ROOT/outputs/dinowm/wm/maniskill3_${TASK}_224x224_dinowm_${WM_TAG}" "$ALIAS"
WM=$ALIAS/wm_dinov2s14_${WM_TAG}.pt
V=$ROOT/outputs/dinowm/value/v_dino_robometer_pred_progress_${TASK}_${BASE_TAG}_mqattn_pv4
PRIOR_DIR=$OUT/priors/$PRIOR
PIXEL_CACHE_FILE=$OUT/cache/pixel_cache/pixel_cache_${DATASET}_224.npy
for f in "$WM" "$V" "$PRIOR_DIR" "$PIXEL_CACHE_FILE"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
[ "${SMOKE:-}" = 1 ] && STEPS=${SMOKE_STEPS:-2000}
K=$((STEPS / 1000))k
case "$ARM" in
  q)   NAME=dicerl-q_${TASK}_${PRIOR}_pixq_${K}_s$SEED; GROUP=${TASK}_dicerl_q
       ARGS=(--task "$TASK" --method dice_rl --total-env-steps "$STEPS" --residual-scale 1.0 --pixel-obs --pixel-feature-dim 128
         --expert-ratio 0.3 --adaptive-expert-ratio --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000
         --bon-axis prior --eval-freq 999999999 --save-freq 50000 --eval-samples 16 --multi-sample-k 4) ;;
  dvd) NAME=dicerl-dvd_${TASK}_${PRIOR}_${WM_TAG}_mqattn_pv4_dpinitvtd_tdonly_${K}_s$SEED; GROUP=${TASK}_dicerl_dvd
       ARGS=(--task "$TASK" --method dice_rl --total-env-steps "$STEPS" --residual-scale 1.0 --expert-ratio 0.3 --adaptive-expert-ratio
         --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000 --bon-axis prior --eval-freq 999999999
         --save-freq 50000 --eval-samples 16 --multi-sample-k 4 --value-finetune)
       ARGS+=(--dino-wm-state-head --dvd-proprio-source predicted)
       ARGS+=(--value-target-tau 0.005 --batch-size 64
         --dvd-fit-rows 64)
       ARGS+=(--update-every 4 --compile-parts all)
       ARGS+=(--bon-source dvd --pixel-obs --pixel-feature-dim 128
         --value-model "$V" --value-variant v_td --value-intervention none --dvd-weight 1.0 --actor-gradient-source-normal dvd1
         --dvd-finetune-dynamics --dvd-dynamics dino_wm --dvd-rows 0 --dino-pool mqattn --no-train-critic --actor-train-encoder
         --dino-wm-ckpt "$WM") ;;
  *) echo "arm must be q or dvd" >&2; exit 2 ;;
esac
[ "${SMOKE:-}" = 1 ] && NAME=${NAME}_smoke${SLURM_JOB_ID:-$$}
RUNS=$OUT/runs_dicerl
ARGS+=(--output-dir "$RUNS/$NAME" --wandb-project iclr_rebuttal --wandb-name "$NAME" --step-penalty 0.0 --eval-strategy greedy
  --eval-episodes 0 --no-save-replay --base-output "$PRIOR_DIR" --seed "$SEED")
[ "${SMOKE:-}" = 1 ] && ARGS+=(--save-freq 1000)

export PATH=/lustre/chomeed/conda/envs/dvd/bin:$PATH
source $ROOT/dvd/scripts/env.sh
export MS_DSRL=1 DSRL_ROOT=/scratch2/chomeed/dvd/third_party/dsrl WANDB_PROJECT=iclr_rebuttal WANDB_MODE=online WANDB_RUN_GROUP=$GROUP
[ "${SMOKE:-}" = 1 ] && export WANDB_MODE=disabled
export PIXEL_CACHE=$PIXEL_CACHE_FILE TORCHINDUCTOR_CACHE_DIR=$OUT/cache/torchinductor TRITON_CACHE_DIR=$OUT/cache/triton
export LD_LIBRARY_PATH=/lustre/chomeed/ffmpeg7/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
[ "$ARM" = dvd ] && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # DVD cells only, as dvd.sh
mkdir -p "$RUNS" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
PY=$ROOT/mtdit_eval/venv_ms/bin/python
ENTRY="import sys; sys.path.insert(0, '$ROOT/maniskill_dsrl'); import ms_dicerl_hooks; from online_rl_mimicgen.train_online import main; main()"
if [ "${DRYRUN:-}" = 1 ]; then echo "NAME=$NAME GROUP=$GROUP"; printf '%s\n' "$PY -c <ms_dicerl_hooks; train_online.main>" "${ARGS[@]}"; exit 0; fi
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
if [ "$ARM" = dvd ] && [ -n "$GPU_MB" ] && [ "$GPU_MB" -lt 40000 ]; then echo "DVD needs a 48 GB+ card, got ${GPU_MB} MiB" >&2; exit 3; fi
if [ -n "${SLURM_JOB_ID:-}" ]; then
  # queued on several partitions at once: the first copy to start takes the lock and cancels the pending copies
  # (a smoke run has a per-job name, so it takes no lock, but still cancels its pending copies)
  if [ "${SMOKE:-}" != 1 ]; then
    LOCK=$OUT/locks/$NAME; mkdir -p "$OUT/locks"
    if ! mkdir "$LOCK" 2>/dev/null; then
      H=$(cat "$LOCK/job" 2>/dev/null || true)
      if [ -n "$H" ] && squeue -h -j "$H" -t R,CG 2>/dev/null | grep -q .; then echo "[lock] $NAME running as job $H; exiting"; exit 0; fi
    fi
    echo "$SLURM_JOB_ID" > "$LOCK/job"
  fi
  for j in $(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PD -o %i); do [ "$j" = "$SLURM_JOB_ID" ] || scancel "$j"; done
fi
echo "[$(date)] job=${SLURM_JOB_ID:-none} host=$(hostname) arm=$ARM task=$TASK seed=$SEED steps=$STEPS name=$NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$ROOT/dvd/rl"
exec "$PY" -c "$ENTRY" "${ARGS[@]}"
