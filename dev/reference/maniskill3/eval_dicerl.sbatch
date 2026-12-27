#!/usr/bin/env bash
# Best-of-16 evaluation of a ManiSkill3 DICE-RL run's checkpoints with dvd's eval/eval_bon16.py (through
# maniskill_dsrl/eval_dicerl_bon16.py), the campaign protocol of scripts/eval_loop.sh: each saved checkpoint after
# step 0, 100 episodes on env seeds 10000-10099, 16 prior draws per decision corrected by the deterministic residual and
# ranked by the run's own critic (gamma^8 V(f) for DVD, min-Q for Q). Result: <run>/evals/<step>.json.
#   sbatch -J deval_<run> maniskill_dsrl/eval_dicerl.sbatch <run dir> [watch=1]
# watch=1 polls every 10 min until the run's last checkpoint (>= its total_env_steps) is scored; a checkpoint is scored
# once it is 2 min old (not being written) and only if its json is missing or older than it.
# EPISODES / SEED_START / OUTDIR override (e.g. a paired eval: SEED_START=20000 EPISODES=300 OUTDIR=<dir>).
# Queue: the base pool (base_qos); a 24 GB card is enough. A 6 h limit (one eval is ~80 min) helps backfill.
#SBATCH -p asus_a5000,gigabyte_a5000,suma_rtx4090,dell_rtx3090,base_suma_rtx3090,suma_a6000,gigabyte_a6000
#SBATCH -q base_qos
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH --exclude=node04,node05,node12,node14,node24
#SBATCH -o /scratch2/chomeed/iclr2027_rebuttal/maniskill_dsrl/logs/%x_%j.log
set -euo pipefail
RUN=$(realpath "${1:?run dir}"); WATCH=${2:-1}
EP=${EPISODES:-100}; S0=${SEED_START:-10000}; OD=${OUTDIR:-$RUN/evals}
ROOT=/scratch2/chomeed/iclr2027_rebuttal
export PATH=/lustre/chomeed/conda/envs/dvd/bin:$PATH
source $ROOT/dvd/scripts/env.sh
export MS_DSRL=1 DSRL_ROOT=/scratch2/chomeed/dvd/third_party/dsrl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/lustre/chomeed/ffmpeg7/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
PY=$ROOT/mtdit_eval/venv_ms/bin/python
mkdir -p "$OD"; cd "$ROOT/dvd/rl"
echo "[$(date)] host=$(hostname) run=$RUN episodes=$EP seeds=$S0.. out=$OD watch=$WATCH"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
TOTAL=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['total_env_steps'])" "$RUN/config.json" 2>/dev/null || echo 0)
while true; do
  for ck in $(ls "$RUN"/checkpoints/*.pt 2>/dev/null | sort); do
    s=$(basename "$ck" .pt); [ "$s" = 000000 ] && continue
    [ $(( $(date +%s) - $(stat -c %Y "$ck") )) -ge 120 ] || continue
    out=$OD/$s.json
    if [ -f "$out" ] && [ "$out" -nt "$ck" ]; then continue; fi
    echo "[$(date)] scoring $s"
    if "$PY" "$ROOT/maniskill_dsrl/eval_dicerl_bon16.py" --ckpt "$ck" --out "$out" --episodes "$EP" --seed-start "$S0"; then
      echo "DEVAL-OK $(basename "$RUN") step $s: $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['success_rate'])" "$out")%"
    else
      echo "DEVAL-FAIL $(basename "$RUN") step $s"
    fi
  done
  [ "$WATCH" = 1 ] || break
  last=$(ls "$RUN"/checkpoints/*.pt 2>/dev/null | sort | tail -n 1 | xargs -r basename | sed 's/\.pt$//')
  if [ -n "$last" ] && [ $((10#$last)) -ge "$TOTAL" ] && [ "$TOTAL" -gt 0 ] && [ -f "$OD/$last.json" ]; then echo "[$(date)] DEVAL-DONE"; break; fi
  sleep 600
done
