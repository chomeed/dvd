# NOT USED IN THE PAPER. DSRL + DVD with online RoboMeter distillation: configs/dsrl/dvd.sh, except that the value
# model is also regressed on fresh RoboMeter progress scores of the policy's own episodes every 20 value updates.
#
#   bash scripts/train.sh --config configs/extras/dsrl_dvd_distill.sh TASK SEED [STEPS]
#
# Needs the task's RoboMeter server answering on $SPOOL_ROOT/<task> for the whole run
# (bash scripts/robometer_teacher.sh start TASK); a run whose log shows "[rm-distill] DISABLED" lost it and trained
# on with TD only. Reference runs exist for square_d0 and hammer_cleanup_d1 (configs/README.md).

source "$(dirname "${BASH_SOURCE[0]}")/../dsrl/_common.sh"
if [ -n "${VALUE_INIT:-}" ]; then echo "VALUE_INIT is not supported by this config" >&2; return 2; fi

GROUP=dsrl_dvd_distill_$TASK
NAME=${GROUP}_${K}_s$SEED
dsrl_dvd_args "$V_DSRL" 1 0
