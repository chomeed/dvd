# Per-task asset table. Sourced by every config (needs TASK and the roots of scripts/env.sh). It is the only place
# that maps a task to the files a run loads; scripts/fetch_assets.py downloads exactly these paths.
#
#   task (paper name)                   simulator   base policy                      dynamics model   value model for DSRL
#   square_d0         Square-D0         mimicgen    square_d0_40k_rs9                ph_conv_150k     robometer_progress
#   square_d1         Square-D1         mimicgen    square_d1_45k_statefix           ph_conv_150k     robometer_progress_failure_cut
#   threading_d0      Threading-D0      mimicgen    threading_d0_55k_statefix        ph_conv_168k     robometer_progress_failure_cut
#   hammer_cleanup_d1 HammerCleanup-D1  mimicgen    hammer_cleanup_d1_35k_statefix   ph_conv_217k     robometer_progress
#   lift_peg          LiftPegUpright    maniskill3  lift_peg_10k                     ph_conv_150k     robometer_progress
#
# Base policy: the frozen flow-matching policy ("prior" in the code), $CKPT_ROOT/priors/<name>.
# Dynamics model: a DINO-WM tagged ph_conv_<steps>. Every value model was fitted through the BASE model <tag>; the
#   runs load the CONTINUED model <tag>_cont<steps> (WM_CONT), except DICE-RL on hammer_cleanup_d1, which loads the
#   base model (WM_BASE).
# Value model: DICE-RL always starts from the RoboMeter-progress fit (V_PV4). DSRL starts from the same directory on
#   square_d0, hammer_cleanup_d1 and lift_peg, and from the refit on failure-cut RoboMeter labels (V_PV4 + "_seg") on
#   square_d1 and threading_d0. V_MC is the Monte Carlo return fit of the value-initialisation ablation.
# DEMO_DATASET and PIXEL_CACHE_FILE are not passed to the trainers, which derive the same two paths from the roots
# (TASKS in src/online_rl_mimicgen/common.py); they are here for scripts/build_pixel_cache.sh and the tests.
# SPOOL is the request/response directory of the task's RoboMeter server. Only configs/extras/*_distill.sh use it;
# the DSRL + DVD config passes it as an inert flag, as the paper's runs did.

case ${TASK:-} in
  square_d0)         SIM=mimicgen;   PRIOR=square_d0_40k_rs9;              WM_STEPS=150k; V_SEG= ;;
  square_d1)         SIM=mimicgen;   PRIOR=square_d1_45k_statefix;         WM_STEPS=150k; V_SEG=_seg ;;
  threading_d0)      SIM=mimicgen;   PRIOR=threading_d0_55k_statefix;      WM_STEPS=168k; V_SEG=_seg ;;
  hammer_cleanup_d1) SIM=mimicgen;   PRIOR=hammer_cleanup_d1_35k_statefix; WM_STEPS=217k; V_SEG= ;;
  lift_peg)          SIM=maniskill3; PRIOR=lift_peg_10k;                   WM_STEPS=150k; V_SEG= ;;
  *)
    echo "TASK must be square_d0, square_d1, threading_d0, hammer_cleanup_d1 or lift_peg (got '${TASK:-}')" >&2
    return 2 ;;
esac

if [ "$SIM" = mimicgen ]; then DEMO_NAME=mimicgen_${TASK}_224x224; else DEMO_NAME=maniskill3_lift_peg_upright_224x224_robotstate9; fi
PRIOR_DIR=$CKPT_ROOT/priors/$PRIOR
WM_BASE_TAG=ph_conv_$WM_STEPS
WM_CONT_TAG=ph_conv_${WM_STEPS}_cont$WM_STEPS
WM_BASE=$CKPT_ROOT/wm/${SIM}_${TASK}_224x224_dinowm_$WM_BASE_TAG/wm_dinov2s14_$WM_BASE_TAG.pt
WM_CONT=$CKPT_ROOT/wm/${SIM}_${TASK}_224x224_dinowm_$WM_CONT_TAG/wm_dinov2s14_$WM_CONT_TAG.pt
V_PV4=$CKPT_ROOT/value/v_dino_robometer_pred_progress_${TASK}_${WM_BASE_TAG}_mqattn_pv4
V_DSRL=$V_PV4$V_SEG
V_MC=$CKPT_ROOT/value/v_dino_mc_return_${TASK}_${WM_BASE_TAG}_mqattn_pv4
SPOOL=$SPOOL_ROOT/$TASK
DEMO_DATASET=$DATA_ROOT/$DEMO_NAME
PIXEL_CACHE_FILE=$CACHE_ROOT/pixel_cache/pixel_cache_${DEMO_NAME}_224.npy

# VALUE_INIT (DVD configs only): how the value model starts. robometer is the paper's method; mc and random are the
# value-initialisation ablation.
value_init() {
  case ${VALUE_INIT:=robometer} in
    robometer|mc|random) ;;
    *) echo "VALUE_INIT must be robometer, mc or random (got '$VALUE_INIT')" >&2; return 2 ;;
  esac
  INIT_TAG=
  if [ "$VALUE_INIT" = mc ]; then INIT_TAG=_mcinit; fi
  if [ "$VALUE_INIT" = random ]; then INIT_TAG=_randinit; fi
}
