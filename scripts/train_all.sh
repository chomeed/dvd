#!/usr/bin/env bash
# Train a list of runs on ONE GPU, one after another:
#
#   bash scripts/train_all.sh RUNS_FILE GPU [--list]
#
#   RUNS_FILE   one run per line: the arguments of scripts/train.sh, optionally preceded by VAR=value settings; blank
#               lines and # comments are skipped. configs/runs/*.txt are the paper's runs. Any subset works:
#                 bash scripts/train_all.sh <(grep square_d0 configs/runs/mimicgen.txt) 0
#   GPU         index of the GPU that trains (CUDA device and render device)
#   --list      print every run with its name and what would happen to it, start nothing
#
# Per line, in order:
#   skip      its run directory $RUNS_ROOT/<name> exists: the run is finished, running or dead. Nothing is ever
#             overwritten, resumed or stopped here; to redo a run, move its directory away yourself.
#   skip      it distils online (configs/extras/*_distill.sh) and no RoboMeter server answers on the task's spool
#   run       bash scripts/train.sh ... in the foreground, output to $RUNS_ROOT/logs/<name>.log
# A run that exits non-zero is reported and the list continues. Exit status 0 = every line was run or already had a
# run directory; 1 = at least one line failed, was malformed or was skipped for a missing RoboMeter server.
#
# This is a plain sequential runner: it does not watch memory, disk or other users of the GPU. Start one per GPU, and
# read docs/environment.md for what one run needs. DICE-RL checkpoints are scored by scripts/eval_all.sh (it can run
# alongside); DSRL runs score their own checkpoints.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ $# -lt 2 ] || [ $# -gt 3 ] || { [ $# -eq 3 ] && [ "$3" != --list ]; }; then
  sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2
fi
RUNS=$1; export G=$2; LIST=${3:-}
source "$HERE/env.sh"
[ -r "$RUNS" ] || { echo "cannot read $RUNS" >&2; exit 2; }
mapfile -t LINES < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$RUNS" | sed '/^[[:space:]]*$/d')
[ ${#LINES[@]} -gt 0 ] || { echo "$RUNS lists no run" >&2; exit 2; }
say(){ echo "$(date '+%F %T') $*"; }

pending=0
for line in "${LINES[@]}"; do
  read -r -a words <<< "$line"
  vars=()
  while [ ${#words[@]} -gt 0 ]; do
    case ${words[0]} in [A-Z_]*=*) vars+=("${words[0]}"); words=("${words[@]:1}");; *) break;; esac
  done
  # VALUE_INIT comes from the line only, never from the caller's shell
  run=(env -u VALUE_INIT ${vars[@]+"${vars[@]}"} bash "$HERE/train.sh" ${words[@]+"${words[@]}"})
  if ! argv=$(cd "$CODE_ROOT" && RUN_PRINT_ARGV=1 "${run[@]}" 2>&1); then
    say "BAD LINE ($(echo "$argv" | tail -1)): $line"; pending=$((pending + 1)); continue
  fi
  name=$(sed -n 's/^@NAME=//p' <<< "$argv")
  task=$(grep -x -A1 -- '--task' <<< "$argv" | tail -1)
  distils=no
  if grep -qx -- '--value-distill-robometer' <<< "$argv" && ! grep -qx -- '--no-value-distill' <<< "$argv"; then distils=yes; fi

  if [ -e "$RUNS_ROOT/$name" ]; then
    say "skip  $name: $RUNS_ROOT/$name exists"; continue
  fi
  if [ -n "$LIST" ]; then
    say "run   $name$([ $distils = yes ] && echo "  (needs the $task RoboMeter server)")"; continue
  fi
  if [ $distils = yes ] && ! bash "$HERE/robometer_teacher.sh" check "$task"; then
    say "skip  $name: it distils online, and no RoboMeter server answers for $task"; pending=$((pending + 1)); continue
  fi
  mkdir -p "$RUNS_ROOT/logs"
  say "start $name on GPU $G (log $RUNS_ROOT/logs/$name.log)"
  (cd "$CODE_ROOT" && "${run[@]}") > "$RUNS_ROOT/logs/$name.log" 2>&1 < /dev/null
  rc=$?
  if [ $rc -eq 0 ]; then say "done  $name"; else say "FAILED $name (exit $rc): $(tail -1 "$RUNS_ROOT/logs/$name.log")"; pending=$((pending + 1)); fi
done
say "end of list: $pending line(s) failed, malformed or skipped for a missing RoboMeter server"
[ $pending -eq 0 ]
