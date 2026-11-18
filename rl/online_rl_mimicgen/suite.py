"""Which simulator suite the process runs on, read once at import time from $DVD_SUITE (mimicgen | robotwin).

The pixel encoder, the DINO world model, its readouts and the DSRL replay size their camera / action / proprio axes
from module constants; this is the one place they come from. A run must set DVD_SUITE before python starts
(configs/tasks.sh exports it for the RoboTwin tasks); dsrl_dino refuses a task of another suite.

  suite     views                                                    action  proprio (pixel actor, WM state)
  mimicgen  agentview, eye_in_hand                                   7       9
  robotwin  cam_high, cam_left_wrist, cam_right_wrist, cam_front     14      14 (the joint state, all of it)
"""
from __future__ import annotations

import os

SUITE = os.environ.get("DVD_SUITE", "mimicgen")
_SPECS = {
    "mimicgen": (("agentview", "eye_in_hand"), 7, 9),
    "robotwin": (("cam_high", "cam_left_wrist", "cam_right_wrist", "cam_front"), 14, 14),
}
if SUITE not in _SPECS:
    raise SystemExit(f"DVD_SUITE={SUITE!r}; known: {sorted(_SPECS)}")
CAMERAS, ACTION_DIM, PROPRIO_DIM = _SPECS[SUITE]
N_VIEWS = len(CAMERAS)


def check_task(task_cfg: dict, task: str) -> None:
    want = task_cfg.get("suite", "mimicgen")
    if want != SUITE:
        raise SystemExit(f"task {task} belongs to suite {want!r} but DVD_SUITE={SUITE!r}; export DVD_SUITE={want}")
