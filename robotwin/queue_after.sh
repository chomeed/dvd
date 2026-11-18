#!/usr/bin/env bash
# Start a RoboTwin MT-DiT training run once another process has exited (one GPU, runs back to back).
#   WAIT_PID=<pid> TASK=<task> [PREV_RUN_DIR=<dir>] bash robotwin/queue_after.sh      (detach it with setsid nohup)
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
echo "[queue $(date +%F' '%T)] waiting for pid $WAIT_PID before training $TASK"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
if [ -n "${PREV_RUN_DIR:-}" ]; then
  echo "[queue $(date +%F' '%T)] pid $WAIT_PID exited; $PREV_RUN_DIR checkpoints/last -> $(readlink "$PREV_RUN_DIR/checkpoints/last" 2>/dev/null || echo none)"
fi
sleep 30   # let the GPU memory of the finished run be released
echo "[queue $(date +%F' '%T)] starting $TASK"
exec bash "$ROOT/robotwin/train_mtdit.sh"
