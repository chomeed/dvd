#!/usr/bin/env bash
# Clone the four source checkouts this repository uses, at the commits of the reference machine, into $THIRD_PARTY
# (default third_party/, git-ignored). None of them is pip-installed: scripts/env.sh puts them on PYTHONPATH or hands
# their location to the code.
#
#   bash scripts/setup_third_party.sh [--print]
#
#   NVlabs/mimicgen                      the MimicGen task environments
#   ARISE-Initiative/robosuite-task-zoo  objects of HammerCleanup
#   ajwagen/dsrl                         holds the stable-baselines3 fork of the DSRL runs (submodule)
#   robometer/robometer                  RoboMeter (only for configs/extras/*_distill.sh and offline labelling)
#
# A checkout that exists is left alone; its commit is checked. NOT EXECUTED on the reference machine, where the same
# checkouts were already in place (docs/environment.md): --print shows the commands.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PRINT=${1:-}
REPOS=(
  "mimicgen https://github.com/NVlabs/mimicgen 72bd767c255545f462e7ccfb2731f2e5d4c1d9bb"
  "robosuite-task-zoo https://github.com/ARISE-Initiative/robosuite-task-zoo 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed"
  "dsrl https://github.com/ajwagen/dsrl 8d21b9cf55459f022c0e769bca1343edd9d30e5a"
  "robometer https://github.com/robometer/robometer 352d160389daa964788de1ec933d1925f3a6de4f"
)
run() { if [ -n "$PRINT" ]; then printf '%s\n' "$*"; else "$@"; fi; }
run mkdir -p "$THIRD_PARTY"
for entry in "${REPOS[@]}"; do
  read -r name url commit <<< "$entry"
  dir=$THIRD_PARTY/$name
  if [ -d "$dir/.git" ] && [ -z "$PRINT" ]; then
    have=$(git -C "$dir" rev-parse HEAD)
    if [ "$have" = "$commit" ]; then echo "ok    $name at ${commit:0:12}"; else echo "NOTE  $name is at ${have:0:12}, the reference is ${commit:0:12}"; fi
  else
    run git clone "$url" "$dir"
    run git -C "$dir" checkout "$commit"
  fi
  if [ "$name" = dsrl ]; then   # its submodule URL is an SSH URL: fetch it over HTTPS; the other submodule (dppo) is not used
    run git -C "$dir" -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init stable-baselines3
  fi
done
