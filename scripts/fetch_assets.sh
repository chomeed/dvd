#!/usr/bin/env bash
# Download the released models (https://huggingface.co/SRL-shared/dvd) and the demonstration datasets to the paths
# configs/tasks.sh expects:
#
#   bash scripts/fetch_assets.sh [--task TASK ...] [--tier eval|train|offline] [--with refined,robometer] [--dry-run | --check]
#
# = scripts/fetch_assets.py (its --help is the full description; README.md, "Models and data", the table of what goes where) with the
# roots of scripts/env.sh. This command exists to download, so the offline switches are cleared for it alone: an
# HF_OFFLINE=1 exported in the shell stays in force for everything else.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
exec python "$CODE_ROOT/scripts/fetch_assets.py" "$@"
