#!/usr/bin/env bash
# One DSRL cell on a ManiSkill3 task, with dvd's unmodified trainer (online_rl_mimicgen.baselines.dsrl_dino) and the
# maniskill_dsrl hooks (MS_DSRL=1).   sbatch -J <name> maniskill_dsrl/run_dsrl.sbatch <q|oursmc|ours> <task> <seed> [steps]
#SBATCH -t 3-00:00:00
#SBATCH -c 12
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH -o /scratch2/chomeed/iclr2027_rebuttal/maniskill_dsrl/logs/%x_%j.log
#
# ARGS are configs/dsrl/_common.sh COMMON + the arm's ARGS (q.sh / oursmc.sh -> dsrl_dvd_cell), token for token, except:
#   paths   prior = the checkpoint whose rollouts trained the WM and V (outputs/maniskill_dsrl/priors/<task>_<k>k),
#           V = v_dino_mc_return_<task>_<wm tag>_mqattn_pv4 (MC-return init, maniskill_wm/fit_v_mqattn.py --target mc),
#           WM = the task's CONTINUATION world model (WM_STAGE=cont, default; as the campaign's DSRL cells) or the base
#           one (WM_STAGE=base; the first lift_peg DVD run), outputs under outputs/maniskill_dsrl/runs, wandb iclr_rebuttal
#   oursmc  TD only (--no-value-distill, as in the campaign arm): the RoboMeter spool flag is still passed (inert) and
#           points at an empty directory
set -euo pipefail
ARM=${1:?q|oursmc}; TASK=${2:?task}; SEED=${3:?seed}; STEPS=${4:-600000}
ROOT=/scratch2/chomeed/iclr2027_rebuttal
OUT=$ROOT/outputs/maniskill_dsrl
case "$TASK" in
  lift_peg)      PRIOR=${PRIOR:-lift_peg_10k} ;;
  peg_insertion) PRIOR=${PRIOR:-peg_insertion_20k} ;;
  *) echo "unknown task $TASK" >&2; exit 2 ;;
esac
# demo buffer = the demos the prior was trained on: a 50-demo prior (*_50demos_*) gets demo episodes 0-49 only
# (DEMO_EPS overrides it, empty = every demo); ms_dsrl_patch applies DSRL_DEMO_EPISODES, the run name says demo<N>ep
case "$PRIOR" in *_50demos_*) DEMO_EPS=${DEMO_EPS-50} ;; *) DEMO_EPS=${DEMO_EPS-} ;; esac
DEMO_TAG=demo${DEMO_EPS:+${DEMO_EPS}ep}1.0to0.1x40k
# PRIOR=<dir under outputs/maniskill_dsrl/priors> swaps the frozen prior (e.g. lift_peg_50demos_40k); WM and V stay the task's
BASE_TAG=ph_conv_150k
# WM_STAGE=cont (default): the continuation world model, as the campaign's DSRL cells loaded; base = the base model.
# V is always the one fitted through the BASE model (value/fit_v.sh), as in the campaign.
case "${WM_STAGE:-cont}" in
  cont) WM_TAG=${BASE_TAG}_cont150k ;;
  base) WM_TAG=$BASE_TAG ;;
  *) echo "WM_STAGE must be cont or base" >&2; exit 2 ;;
esac
WM=$ROOT/outputs/dinowm/wm/maniskill3_${TASK}_224x224_dinowm_${WM_TAG}/wm_dinov2s14_${WM_TAG}.pt
V_MC=$ROOT/outputs/dinowm/value/v_dino_mc_return_${TASK}_${BASE_TAG}_mqattn_pv4
V_DP=$ROOT/outputs/dinowm/value/v_dino_robometer_pred_progress_${TASK}_${BASE_TAG}_mqattn_pv4
SPOOL=$OUT/spool_unused/$TASK; mkdir -p "$SPOOL"

export PATH=/lustre/chomeed/conda/envs/dvd/bin:$PATH
source $ROOT/dvd/scripts/env.sh
export MS_DSRL=1 DSRL_ROOT=/scratch2/chomeed/dvd/third_party/dsrl WANDB_PROJECT=iclr_rebuttal WANDB_MODE=online
if [ -n "$DEMO_EPS" ]; then export DSRL_DEMO_EPISODES=$DEMO_EPS; fi
export PIXEL_CACHE_DIR=$OUT/cache/pixel_cache DSRL_DEMO_CACHE=$OUT/cache/dsrl_demo_store RUNS_ROOT=$OUT/runs
export LD_LIBRARY_PATH=/lustre/chomeed/ffmpeg7/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p "$RUNS_ROOT" "$DSRL_DEMO_CACHE"
PY=$ROOT/mtdit_eval/venv_ms/bin/python
K=$((STEPS / 1000))k
# 24 GB cards (A5000 / RTX 3090 / 4090): the trainer holds ~20 GB and each eval worker ~1 GB, so on a card under
# 30 GB the evals run one at a time (same 100 episodes and seeds, only slower) and the allocator uses expandable segments
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
EVAL_WORKERS=2
if [ -n "$GPU_MB" ] && [ "$GPU_MB" -lt 30000 ]; then
  EVAL_WORKERS=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  echo "[gpu] ${GPU_MB} MiB card: 1 eval worker, expandable segments"
fi

COMMON=(--task "$TASK" --variant na --seed "$SEED" --base-output "$OUT/priors/$PRIOR"
  --total-env-steps "$STEPS" --save-freq 25000 --image-actor --pixel-feature-dim 128 --pixel-shift-pad 4
  --target-entropy 0.0 --init-rollout-chunks 1000 --action-magnitude 1.0 --lr 1e-4 --layer-size 256 --num-layers 3
  --actor-grad-clip 10 --ent-coef-lr 1.5e-3 --activation mish --log-std-min -5 --executed-noise-only resample
  --progressive-exploration-steps 75000 --expert-ratio 0.3 --adaptive-expert-ratio
  --async-eval-episodes 100 --async-eval-workers "$EVAL_WORKERS" --async-eval-seed-start 10000)
case "$ARM" in
  q)
    NAME=dsrl-na-q_${TASK}_${PRIOR}_img_bs256_ue1_ncrit10_ncs1_ramp75k_mish_lsm5_alr1.5e-3_pd2_buf100k_exec56resample_${DEMO_TAG}_${K}_s$SEED
    ARGS=("${COMMON[@]}" --q-critic --n-critics 10 --tau 0.01 --critic-grad-clip 10 --noise-critic-steps 1 --policy-delay 2
      --buffer-size 100000 --batch-size 256 --train-freq 1 --utd 1 --dvd-actor-steps 1) ;;
  oursmc|ours)
    # oursmc: V pretrained on Monte Carlo success returns ("mcinit", configs/dsrl/oursmc.sh); ours: on the progress of
    # the task's fine-tuned RoboMeter LoRA ("dpinit", configs/dsrl/ours.sh; fit_v.sbatch <task> dp). TD only online.
    if [ "$ARM" = ours ]; then VM=$V_DP; VINIT=dpinitvtd; else VM=$V_MC; VINIT=mcinitvtd; fi
    [ -f "$VM/config.json" ] || { echo "no V at $VM" >&2; exit 1; }
    [ -f "$WM" ] || { echo "no WM at $WM" >&2; exit 1; }
    NAME=dsrl-na-dvd1.0_${TASK}_${PRIOR}_${WM_TAG}_mqattn_pv4_${VINIT}_img_bs64_dvdrowsall_ue4_utd2as2_alr1.5e-3_lsm5_mish_ramp75k_exec56resample_${DEMO_TAG}_nodistill_${K}_s$SEED
    ARGS=("${COMMON[@]}" --dvd-weight 1.0 --value-model "$VM" --dino-pool mqattn --dino-wm-ckpt "$WM"
      --dino-wm-arch 6,6,2048 --dvd-proprio-source predicted --dvd-rows 0 --dvd-fit-rows 64 --value-target-tau 0.005
      --value-distill-robometer "$SPOOL" --value-distill-every 20 --value-distill-batch 256 --value-distill-frames 64
      --value-distill-capacity 20000 --value-distill-mix succ=0.6,fail=0.4 --value-distill-target progress --value-distill-pred
      --no-value-distill
      --batch-size 64 --train-freq 4 --utd 2 --dvd-actor-steps 2 --dvd-fit-utd 0.25 --value-lr 1e-4 --dvd-dynamics-lr 1e-4) ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
ARGS+=(--wandb-project "$WANDB_PROJECT" --wandb-name "$NAME" --output-dir "$RUNS_ROOT/$NAME")
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${DRYRUN:-}" != 1 ]; then
  # queued on several partitions at once: the first copy to start takes the lock and cancels the pending copies
  LOCK=$OUT/locks/$NAME; mkdir -p "$OUT/locks"
  if ! mkdir "$LOCK" 2>/dev/null; then
    H=$(cat "$LOCK/job" 2>/dev/null || true)
    if [ -n "$H" ] && squeue -h -j "$H" -t R,CG 2>/dev/null | grep -q .; then echo "[lock] $NAME running as job $H; exiting"; exit 0; fi
  fi
  echo "$SLURM_JOB_ID" > "$LOCK/job"
  for j in $(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t PD -o %i); do [ "$j" = "$SLURM_JOB_ID" ] || scancel "$j"; done
fi
echo "[$(date)] job=${SLURM_JOB_ID:-none} host=$(hostname) arm=$ARM task=$TASK seed=$SEED steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd "$ROOT/dvd/rl"
if [ "${DRYRUN:-}" = 1 ]; then printf '%s\n' "$PY -m online_rl_mimicgen.baselines.dsrl_dino" "${ARGS[@]}"; exit 0; fi
exec "$PY" -m online_rl_mimicgen.baselines.dsrl_dino "${ARGS[@]}"
