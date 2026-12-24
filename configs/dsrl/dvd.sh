# DSRL + DVD (ours): the noise-space actor ascends gamma^8 V(f(s, a)) through the dynamics model f and the frozen
# base policy; no Q critic. The value model V starts from the RoboMeter-progress fit and is trained online by TD
# only; f is fine-tuned online on the replay. Batch 64, one update every 4 chunks, replay of 60k chunks.
#
#   bash scripts/train.sh dsrl dvd TASK SEED [STEPS]
#   VALUE_INIT=mc|random bash scripts/train.sh dsrl dvd TASK SEED [STEPS]       # value-initialisation ablation
#
# VALUE_INIT=random re-initialises the value heads and their readout; every seed then starts from the same random
# value model (the trainer seeds it with 0), as in the paper's runs.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
value_init

GROUP=dsrl_dvd${INIT_TAG}_$TASK
NAME=${GROUP}_${K}_s$SEED

VALUE=$V_DSRL; SCRATCH=0
if [ "$VALUE_INIT" = mc ]; then VALUE=$V_MC; fi
if [ "$VALUE_INIT" = random ]; then SCRATCH=1; fi
dsrl_dvd_args "$VALUE" 0 "$SCRATCH"
