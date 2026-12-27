#!/usr/bin/env bash
# launch_dicerl_vinit.sh (2026-10-14) = launch_dicerl_ab.sh + two DICE-RL V-INITIALISATION arms, ARM=randv and ARM=mcinit.
# User 2026-10-14: "do we have randv and mcinitvtd for dice-rl like we did for dsrl?" ... "if not, queue them too". Used only by the
# V-init queue post_iclr2027/queue_vinit_dicerl.sh (never name a queue queue_dicerl*: queue_dicerl_ab.sh holds every A/B launch while
# any `bash queue_dicerl*.sh` runs); launch_dicerl.sh / launch_dicerl_ab.sh stay as pinned for the live queues. For
# ARM=dvd/dvdtd/dvdd/q this file gives the same resolved config and argv as launch_dicerl_ab.sh (dry-run verified 10-14 on every valid
# task, 600k and 1M).
# TWIN of both new arms = the TD-only DVD cell of the same task/seed/steps: launch_dicerl_ab.sh ARM=dvdtd on square_d0, ARM=dvd on
#   square_d1 / threading_d0 / hammer_cleanup_d1, i.e. dicerl-dvd_<task>_dpinitvtd_tdonly_<K>_s<S>. Both new arms are TD-only on every
#   task (no --value-distill-*, no --value-distill-pred) and differ from that twin ONLY in how V starts (dry-run verified: the resolved
#   configs differ in value_scratch + attn_pool_scratch, resp. value_model, plus output_dir / wandb_name; the group is WANDB_RUN_GROUP):
# ARM=randv: twin + --value-scratch --attn-pool-scratch = a FULLY random V. The 3 VNet members (trunk + v_head + p_head) keep PyTorch's
#   default init (no weight file is read) and the mqattn pv4 readout is rebuilt from mqattn_pool.pt's own meta spec with its default
#   init (queries randn*0.02, i.e. near-uniform attention; Linear 3072->768). The twin's plain pv4 V dir only supplies the architecture
#   (777 = 768 pooled + 9 proprio; 3 x 256x3 LayerNorm/Mish), the seed count and the state scaler. V + readout train online by TD in
#   V's Adam (--value-finetune, no --attn-pool-freeze); the Polyak target (tau 0.005) starts as a copy of the random V. Name token
#   randvtd in place of dpinitvtd; wandb group <task>_dicerl_dvd_randv.
# ARM=mcinit: twin with --value-model = 0814/v_dino_mc_return_<task>_<base tag>_mqattn_pv4, derived from the twin's progress V dir by
#   s/robometer_pred_progress/mc_return/ (so it is always the twin's base WM tag): readout + 3 heads pretrained offline on the Monte
#   Carlo success return gamma^(t_r - t) per primitive step (0 on failures) by the same fitter (wm_runs/mqattn/fit_v_mqattn_task_pred.py
#   --target mc), on the same frames, base-WM features and state scaler (md5-identical) as the progress V; then the twin's online TD.
#   Name token mcinitvtd; wandb group <task>_dicerl_dvd_mcinit. The launcher refuses if that dir is incomplete.
# HOW THEY DIFFER FROM DSRL's randv / oursmc (launch_hammer_dsrl.sh): (a) the method: DICE-RL = residual actor + best-of-16 prior draws
#   ranked by gamma^8 V(f); DSRL = noise-space SAC, single draw. Compare V inits WITHIN a method. (b) randv seeding: here every seed
#   draws its OWN random V (set_seed(SEED) in train_online.train; nothing reseeds before V and the fresh readout are built). In DSRL
#   every seed starts from ONE shared random V (torch.manual_seed(0) in check_equivalence runs right before V is built), so DSRL's
#   randv seed spread understates init variance. (c) dsrl_dino --value-pool-scratch == train_online --attn-pool-scratch: both rebuild
#   the readout from the blob's meta and train it in V's optimiser. (d) DSRL took the random V's shapes from the _pv4_seg dir on
#   square_d1 / threading_d0; architecture and state scaler are identical to the plain pv4 dir used here. (e) mcinit loads exactly the
#   MC dirs DSRL oursmc loads, but DSRL's progress twin on square_d1 / threading_d0 is the _pv4_seg V while here twin and mcinit are
#   both the plain-pv4 family. (f) DSRL randv names drop the V-init token and end in _randv; here randvtd replaces dpinitvtd.
#   (g) No V-specific warm-up, here or in the twin: the twin's exploration ramp applies unchanged (a chunk is "enabled" with
#   probability min(1, env_steps / 75k); enabled chunks take the best-of-16 V(f) pick once updates > 250, the residual actor's own
#   sample before that; the rest take the plain prior draw), and dV/da drives the SVG actor term from the first update
#   (--actor-value-after, which would hold that term back for N env steps, is 0 in the twin and therefore here too).
# ---- launch_dicerl_ab.sh's header, unchanged in substance (it describes the ARM=dvd/dvdtd/dvdd/q cells this file still builds) ----
# One DICE-RL (train_online.py --method dice_rl) run of the post_iclr2027 campaign (2026-10-08). User: "could you also run
# dice-rl?" -> "All 4 tasks, campaign-style" (DVD + Q, s43/s44 at 600k, s45 at 1M), "After the DSRL queue", "Paper DICE-RL" DVD
# recipe, "Paper pixq" Q recipe, "Prune like DSRL".
# ARM=dvd: the paper/supplementary dpinitvtd DICE-RL recipe (wandb EXPERIMENT1 cells; argv verified token for token against the
#   wandb-metadata of q3afuix6 square_d0 s43, xbatc6cj threading s44, pqp5gbbm hammer s43 and the 3dspr2q9 square_d1 argv):
#   best-of-16 prior draws ranked by gamma^8 V(f), residual actor trained through the DINO-WM, offline progress-pretrained pv4 V
#   fine-tuned online with TD. square_d0 adds online RoboMeter progress distillation (rm_spool_square; the 09-26 rule "square d0
#   td + distill, the other 3 td only"). hammer keeps its own cell: base 217k WM, --svg-rows 256, 1 update per chunk (no
#   --update-every 4 / --compile-parts). Plain pv4 V dirs on every task (not the _pv4_seg dirs the DSRL arm uses).
# ARM=dvdtd (2026-10-08, user: "add it and prioritize it" = a distill vs no-distill A/B on square_d0): square_d0 ONLY; ARM=dvd
#   with every --value-distill-* flag and --value-distill-pred removed, i.e. TD-only like the other tasks' DVD cells. Name token
#   tdonly, wandb group square_d0_dicerl_dvd_tdonly. Everything else is identical (dry-run verified).
# ARM=dvdd (2026-10-09, user: "could you run distilled version too (or no distilled version for square d0)?" = a 4-task DICE-RL
#   distill vs no-distill A/B): threading_d0 / square_d1 / hammer_cleanup_d1 ONLY; their ARM=dvd cell plus square_d0's 7 distill
#   flags, distilling from the teacher that labelled that task's V (checked 10-09, labels reproduced bit for bit): threading_d0
#   rm_spool (threading_d0_seg_lora), square_d1 rm_spool_square_d1 (NON-seg HF robometer-4b-lora-square-d1; NOT the _seg spool),
#   hammer_cleanup_d1 rm_spool_hammer (hammer_cleanup_seg_lora). Name token tddistill, wandb group <task>_dicerl_dvd_tddistill.
#   This file is launch_dicerl.sh + ARM=dvdd and is used only by queue_dicerl_ab.sh (launch_dicerl.sh itself stays as pinned for
#   the live queue_dicerl.sh); for ARM=dvd/dvdtd/q both files give byte-identical configs (dry-run verified).
#   ANALYSIS NOTES for the 4-task A/B (pair runs by twin name; compare matched 50k bon16 evals; check each pair's code_version.json):
#   (a) --value-distill-every counts UPDATES: hammer (1 update per chunk) distils ~4x more often per env step than the update-every-4
#       tasks (~3,750 vs ~940 fits per 600k); kept at 20 like every earlier hammer distill cell. (b) On held-out data the threading and
#       square_d0 teachers INVERT success vs failure (succ-fail -0.051 / -0.023); square_d1 (+0.057) and hammer (+0.148) do not.
#       (c) The square_d1 teacher identity (non-seg HF snapshot) rests on indirect evidence (V fitted on chomeed-2: config label, fit
#       date, succ-fail match). (d) Flag/exclude runs whose log shows "[rm-distill] DISABLED" or bursts of rm_distill_failures.
# ARM=q: the paper pixq recipe (the 3-seed yonsei cells, e.g. kq0y2xyr): pixel Q critic ensemble (10), full-batch Q rows,
#   1 update per chunk, no compile; best-of-16 by min-Q.
# Only deviations from the references: --save-freq 50000 for Q (the paper pixq saved every 25k; the DVD cells already saved every
#   50k): every saved checkpoint gets a best-of-16 eval and prune_guard.py never deletes an unevaluated one, so 50k halves both the
#   eval load and the disk; saving does not touch training. Plus --total-env-steps 600k/1M, wandb project post_iclr2027, the output
#   location and the seeds.
# Run dirs live in post_iclr2027/dicerl/<name> (NOT directly in post_iclr2027: prune_guard.py's critic-study name check scans
# that level). train_online refuses an existing output dir, so a relaunch can never overwrite a run. RELAUNCH of a dead cell under
# the same name: move its dir OUT of post_iclr2027/dicerl/ (e.g. to dicerl_dead/), wait until no eval names it, then move aside its
# exact-name eval files -- wm_runs/bon16_evals/<name>_<step>.{json,partial.json,log} and post_iclr2027/logs/eval_dicerl_failed/
# <name>_<step> and .rmalert_<name> -- or they would be taken for evals of the new attempt's same-step checkpoints. This launcher
# refuses (exit 2, first log line "refusing:") while any of them remains.
# usage: TASK=square_d0|square_d1|threading_d0|hammer_cleanup_d1 ARM=dvd|dvdtd|dvdd|q|randv|mcinit SEED=43 STEPS=600000 G=<gpu>
#          bash launch_dicerl_vinit.sh
#        NAME_ONLY=1 ... prints the run name and exits; TRAIN_ONLINE_DRYRUN=1 ... prints the resolved config and exits.
set -eu
H=/NHNHOME/WORKSPACE/26moe002_B/chomeed; W=$H/wm_runs; R=$H/workspace/ICLR/online_rl_mimicgen; P=$H/post_iclr2027
E=$W/encspace_cache; PRI=$H/hdr_robot/priors
: "${TASK:?}" "${ARM:?}" "${SEED:?}" "${STEPS:?}"
K=$((STEPS / 1000))k
case $TASK in
  square_d0) PRIOR=$PRI/square_d0_40k_rs9; WM=$E/mimicgen_square_d0_224x224_dinowm_ph_conv_150k_cont150k/wm_dinov2s14_ph_conv_150k_cont150k.pt
    VDIR=$R/0814/v_dino_robometer_pred_progress_square_d0_ph_conv_150k_mqattn_pv4;;
  square_d1) PRIOR=$PRI/square_d1_45k_statefix; WM=$E/mimicgen_square_d1_224x224_dinowm_ph_conv_150k_cont150k/wm_dinov2s14_ph_conv_150k_cont150k.pt
    VDIR=$R/0814/v_dino_robometer_pred_progress_square_d1_ph_conv_150k_mqattn_pv4;;
  threading_d0) PRIOR=$PRI/threading_d0_55k_statefix; WM=$E/wm_dinov2s14_ph_conv_168k_cont168k.pt
    VDIR=$R/0814/v_dino_robometer_pred_progress_threading_d0_ph_conv_168k_mqattn_pv4;;
  hammer_cleanup_d1) PRIOR=$PRI/hammer_cleanup_d1_35k_statefix; WM=$E/mimicgen_hammer_cleanup_d1_224x224_dinowm_ph_conv_217k/wm_dinov2s14_ph_conv_217k.pt
    VDIR=$R/0814/v_dino_robometer_pred_progress_hammer_cleanup_d1_ph_conv_217k_mqattn_pv4;;
  *) echo "TASK must be square_d0, square_d1, threading_d0 or hammer_cleanup_d1"; exit 2;;
esac
[ $ARM = dvdtd ] && [ $TASK != square_d0 ] && { echo "ARM=dvdtd is the square_d0 TD-only control; use ARM=dvd for $TASK (already TD-only)"; exit 2; }
[ $ARM = dvdd ] && [ $TASK = square_d0 ] && { echo "ARM=dvdd is the TD+distill arm of the other tasks; use ARM=dvd for square_d0 (already TD+distill)"; exit 2; }
case $TASK in square_d0) SPOOL=$W/rm_spool_square;; threading_d0) SPOOL=$W/rm_spool;; square_d1) SPOOL=$W/rm_spool_square_d1;; hammer_cleanup_d1) SPOOL=$W/rm_spool_hammer;; esac
MCDIR=${VDIR/robometer_pred_progress/mc_return}       # ARM=mcinit: the MC-return V fitted on the same base WM tag as VDIR
case $ARM in
  dvd|dvdtd|dvdd|randv|mcinit)
    # randv / mcinit: VTAG resolves to tdonly on every task (TD-only twin), so DISTILL and DPRED stay empty below
    if { [ $TASK = square_d0 ] && [ $ARM = dvd ]; } || [ $ARM = dvdd ]; then VTAG=tddistill; else VTAG=tdonly; fi
    VINIT=dpinitvtd; SCRATCH=()
    if [ $ARM = randv ]; then VINIT=randvtd; SCRATCH=(--value-scratch --attn-pool-scratch); fi
    if [ $ARM = mcinit ]; then VINIT=mcinitvtd; VDIR=$MCDIR; fi
    NAME=dicerl-dvd_${TASK}_${VINIT}_${VTAG}_${K}_s$SEED
    GROUP=${TASK}_dicerl_dvd; [ $ARM = dvdtd ] && GROUP=${TASK}_dicerl_dvd_tdonly; [ $ARM = dvdd ] && GROUP=${TASK}_dicerl_dvd_tddistill
    [ $ARM = randv ] && GROUP=${TASK}_dicerl_dvd_randv; [ $ARM = mcinit ] && GROUP=${TASK}_dicerl_dvd_mcinit
    DISTILL=(); [ $VTAG = tddistill ] && DISTILL=(--value-distill-robometer $SPOOL --value-distill-every 20
      --value-distill-batch 256 --value-distill-frames 64 --value-distill-capacity 20000 --value-distill-mix succ=0.6,fail=0.4
      --value-distill-target progress)
    DPRED=(); [ $VTAG = tddistill ] && DPRED=(--value-distill-pred)
    UPD=(--update-every 4 --compile-parts all); ROWS=0
    if [ $TASK = hammer_cleanup_d1 ]; then UPD=(); ROWS=256; fi
    ARGS=(--task $TASK --method dice_rl --total-env-steps $STEPS --residual-scale 1.0 --expert-ratio 0.3 --adaptive-expert-ratio
      --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000 --bon-axis prior --eval-freq 999999999
      --save-freq 50000 --eval-samples 16 --multi-sample-k 4 --value-finetune "${DISTILL[@]}"
      --dino-wm-state-head --svg-proprio-source predicted "${DPRED[@]}" --value-target-tau 0.005 --batch-size 64
      --svg-fit-rows 64 "${UPD[@]}" --bon-source svg --pixel-obs --pixel-feature-dim 128
      --value-model $VDIR "${SCRATCH[@]}" --value-variant v_td --value-intervention none --svg-weight 1.0 --actor-gradient-source-normal svg1
      --svg-finetune-dynamics --svg-dynamics dino_wm --svg-rows $ROWS --dino-pool mqattn --no-train-critic --actor-train-encoder
      --dino-wm-ckpt $WM);;
  q)
    NAME=dicerl-q_${TASK}_pixq_${K}_s$SEED
    GROUP=${TASK}_dicerl_q
    ARGS=(--task $TASK --method dice_rl --total-env-steps $STEPS --residual-scale 1.0 --pixel-obs --pixel-feature-dim 128
      --expert-ratio 0.3 --adaptive-expert-ratio --adaptive-expert-ratio-steps 40000 --progressive-exploration-steps 75000
      --bon-axis prior --eval-freq 999999999 --save-freq 50000 --eval-samples 16 --multi-sample-k 4);;
  *) echo "ARM must be dvd, dvdtd, dvdd, q, randv or mcinit"; exit 2;;
esac
NSTEP=(); [ $ARM = q ] && NSTEP=(--nstep 1)            # the yonsei pixq argv ends with --nstep 1 (= the default)
if [ -n "${NAME_ONLY:-}" ]; then echo $NAME; exit 0; fi
: "${G:?}"
if [ $ARM = randv ] || [ $ARM = mcinit ]; then   # the V dir this arm reads must be complete (dry runs check it too)
  VNEED="config.json state_scaler.json mqattn_pool.pt"
  [ $ARM = mcinit ] && VNEED+=" weights/v_td_seed0.pt weights/v_td_seed1.pt weights/v_td_seed2.pt"
  for f in $VNEED; do [ -s $VDIR/$f ] || { echo "refusing: ARM=$ARM needs $VDIR/$f (missing or empty)"; exit 2; }; done
fi
OUT=$P/dicerl/$NAME
if [ -z "${TRAIN_ONLINE_DRYRUN:-}" ] && { ls -1A $W/bon16_evals 2>/dev/null | grep -qE "^${NAME}_[0-9]{6,7}\.(json|partial\.json|log)(\.tmp[0-9]*)?$" ||
     ls -1A $P/logs/eval_dicerl_failed 2>/dev/null | grep -qE "^(\.rmalert_)?${NAME}(_[0-9]{6,7})?$"; }; then
  echo "refusing: evals / eval-failure markers of an earlier $NAME exist ($W/bon16_evals/${NAME}_<step>.*, $P/logs/eval_dicerl_failed/${NAME}_<step> or .rmalert_${NAME}); move them aside first"
  exit 2
fi
mkdir -p $P/dicerl
source $W/eval_env.sh
unset WS_TASK RESUME VALUEFT VALUETAU UTD BATCH NSTEP
export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G PIXEL_IMG=224 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online WANDB_RUN_GROUP=$GROUP
[ $ARM != q ] && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # task_dino.sbatch:78 (DVD cells only)
cd $R
exec $CONDA_PREFIX/bin/python -m online_rl_mimicgen.train_online "${ARGS[@]}" \
  --output-dir $OUT --wandb-project post_iclr2027 --wandb-name $NAME --step-penalty 0.0 --eval-strategy greedy \
  --eval-episodes 0 --no-save-replay --base-output $PRIOR --seed $SEED "${NSTEP[@]}"
