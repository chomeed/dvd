#!/usr/bin/env bash
# One-time setup: conda environment, pinned packages, third-party code, CPU tests.
#
#   bash scripts/install.sh [ENV_NAME]        ENV_NAME defaults to dvd
#
# Needs conda and git. Installing works on any Linux machine. Training and evaluation need one NVIDIA GPU with EGL
# rendering (docs/environment.md has the versions, the resources of a run and the EGL note for containers).
set -euo pipefail
ENV=${1:-dvd}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v conda >/dev/null || { echo "conda not found: install Miniconda first" >&2; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "conda environment '$ENV' already exists: give another name (bash scripts/install.sh NAME) or remove it first" >&2
  exit 1
fi

conda create -n "$ENV" -c conda-forge python=3.12.14 "ffmpeg=6" -y    # ffmpeg 6.x: torchcodec decodes with it
conda activate "$ENV"
# torch (from pip) loads the system libstdc++ first. Where that one is older than GLIBCXX_3.4.30 (e.g. RHEL 9), the
# conda ffmpeg libraries that torchcodec loads next refuse it. Preloading the environment's own libstdc++ avoids this.
conda env config vars set LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6" > /dev/null
conda deactivate && conda activate "$ENV"
# --no-deps is required: requirements.txt is the complete pinned set, and pip cannot resolve it
# (lerobot 0.6.2 declares numpy<2.3, the pins use numpy 2.3.5).
pip install --no-deps -r requirements.txt
bash scripts/setup_third_party.sh     # MimicGen, robosuite-task-zoo, DSRL's stable-baselines3 fork, RoboMeter
python -c "import torch, torchcodec; print('torch', torch.__version__, '| torchcodec', torchcodec.__version__, 'loads ffmpeg')"
bash dev/tests/run_all.sh                 # CPU only, about 4 min; must end with "0 fail"

command -v nvidia-smi >/dev/null || echo "NOTE: no NVIDIA GPU on this machine. Training and evaluation need one."
echo "Installed. Next: conda activate $ENV"
