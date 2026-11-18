"""RoboTwin 2.0 behind the gym interface the DSRL code uses (train_online.make_env / rollout_chunk).

The simulator is robotwin/sim_worker.py in RoboTwin's own interpreter, driven through robotwin/eval_ckpt.Sims (one
worker per env). Observations are the LeRobot env layout the prior's preprocess_observation reads:
{"pixels": {cam_high, cam_left_wrist, cam_right_wrist, cam_front: 224x224x3 uint8}, "agent_pos": 14 joint positions},
exactly what the demo dataset holds (sim_worker.observation). rollout_chunk executes a whole action chunk in ONE worker
call and renders once, after the last executed action: DSRL observes only at chunk ends, and the four ray-traced
cameras are most of a step's cost.

An episode ends on eval_success (terminated) or at RoboTwin's step limit (truncated; open_laptop 700). A simulator
that hangs (SimHung: the renderer blocks in the driver about once per 10-20 sim-minutes on this host) or errors
mid-episode is killed/closed and the episode ends there as a failure (truncated, next observation = the last one);
the counts are in .hangs / .errors. A worker error is answered by respawning the worker; at an episode start the
start is retried (ERROR_RETRIES, ERROR_BACKOFF_S apart). A seed whose scene setup is unstable is replaced by
seed + 1_000_000 (.skipped).
"""
from __future__ import annotations

import atexit
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_ROBOTWIN_CODE = Path(__file__).resolve().parents[2] / "robotwin"
if str(_ROBOTWIN_CODE) not in sys.path:
    sys.path.insert(0, str(_ROBOTWIN_CODE))
from eval_ckpt import DEFAULT_ROBOTWIN_PY, DEFAULT_ROBOTWIN_ROOT, SimHung, Sims  # noqa: E402

CLEAR_CACHE_FREQ = 5   # demo_clean.yml clear_cache_freq, as in robotwin/eval_ckpt.py
ERROR_RETRIES, ERROR_BACKOFF_S = 10, 60   # a worker error at episode start: respawn and retry, up to ~10 min


class RoboTwinGymEnv:
    def __init__(self, task: str, horizon: int | None = None, log_dir: str | Path | None = None):
        from .common import TASKS

        self.task, self.rt_task = task, TASKS[task]["robotwin_task"]
        root = Path(log_dir or os.environ.get("ROBOTWIN_SIM_LOGS") or tempfile.mkdtemp(prefix="rtw_logs_"))
        self.log_dir = root / f"pid{os.getpid()}"
        self.sims = Sims(1, self.rt_task, Path(os.environ.get("ROBOTWIN_ROOT", DEFAULT_ROBOTWIN_ROOT)).resolve(),
                         Path(os.environ.get("ROBOTWIN_PYTHON", DEFAULT_ROBOTWIN_PY)), self.log_dir,
                         os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.horizon = horizon
        self.active, self.n_ended = False, 0
        self.hangs = self.errors = 0
        self.skipped: list[int] = []
        self.last_obs = None
        self.seed_used = self.step_lim = None
        self.t = 0
        self._closed = False
        atexit.register(self.close)

    # ---- lifecycle -------------------------------------------------------------------------------------------
    @staticmethod
    def _obs(r: dict) -> dict:
        return {"pixels": r["obs"]["images"], "agent_pos": np.asarray(r["obs"]["state"], dtype=np.float32)}

    def _restart(self) -> None:
        self.sims.restart(0)
        self.n_ended, self.active = 0, False

    def _end(self) -> None:
        if not self.active:
            return
        self.active = False
        self.n_ended += 1
        try:
            self.sims.call(0, cmd="end", clear_cache=(self.n_ended % CLEAR_CACHE_FREQ == 0))
        except (SimHung, RuntimeError):
            self.hangs += 1
            self._restart()

    def reset(self, seed: int | None = None, options=None):
        self._end()
        s = int(seed if seed is not None else 0)
        n_err = 0
        for _ in range(20):
            try:
                r = self.sims.call(0, cmd="start", seed=s, ep=self.n_ended)
            except SimHung:
                self.hangs += 1
                self._restart()
                continue
            except RuntimeError as e:
                # the worker answered with an error, e.g. "cannot create buffer" when the renderer cannot allocate
                # (GPU memory taken by other jobs on the shared card): a fresh worker re-creates the renderer.
                # 2026-11-13 this killed a Q run at 250k env steps; retry with a backoff before giving up.
                self.errors += 1
                n_err += 1
                if n_err > ERROR_RETRIES:
                    raise
                print(f"[robotwin_env] sim error on start (seed {s}), restarting the worker in "
                      f"{ERROR_BACKOFF_S} s ({n_err}/{ERROR_RETRIES}): {str(e).strip().splitlines()[-1]}", flush=True)
                time.sleep(ERROR_BACKOFF_S)
                self._restart()
                continue
            if r["ok"]:
                break
            self.skipped.append(s)
            s += 1_000_000
        else:
            raise RuntimeError(f"RoboTwin {self.rt_task}: no stable scene from seed {seed} in 20 attempts")
        self.active, self.seed_used, self.step_lim, self.t = True, s, int(r["step_lim"]), 0
        self.last_obs = self._obs(r)
        return self.last_obs, {"seed": s}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._end()
        finally:
            self.sims.close()

    # ---- stepping --------------------------------------------------------------------------------------------
    def _limit(self) -> int:
        return self.step_lim if self.horizon is None else min(self.step_lim, int(self.horizon))

    def _run(self, actions: np.ndarray):
        """-> (obs, success, done, steps). A hung / failing simulator ends the episode as a failure."""
        actions = np.asarray(actions, dtype=np.float32).reshape(len(actions), -1)
        actions = actions[: max(self._limit() - self.t, 1)]
        try:
            r = self.sims.call(0, cmd="chunk", actions=actions)
        except SimHung:
            self.hangs += 1
            self._restart()
            self.t += len(actions)
            return self.last_obs, False, True, len(actions)
        except RuntimeError:
            self.errors += 1         # a worker that errored (e.g. renderer allocation) is not trusted: respawn it
            self.t += len(actions)
            self._restart()
            return self.last_obs, False, True, len(actions)
        self.t = int(r["t"])
        self.last_obs = self._obs(r)
        success = bool(r["success"])
        return self.last_obs, success, bool(r["done"]) or success or self.t >= self._limit(), int(r["steps"])

    def step(self, action):
        obs, success, done, _ = self._run(np.asarray(action)[None])
        return obs, float(success), success, done and not success, {"is_success": success}

    def rollout_chunk(self, actions, step_penalty: float = -0.01, use_env_reward: bool = False):
        """train_online.rollout_chunk's contract: (observation, reward, done, success, steps)."""
        obs, success, done, steps = self._run(actions)
        if use_env_reward:
            return obs, float(success), done, success, steps
        return obs, (1.0 if success else step_penalty * steps), done, success, steps


def eval_seeds(task: str, start: int, n: int) -> list[int]:
    """The first n expert-feasible seeds >= start in the task's expert-check cache (robotwin/eval_ckpt.py)."""
    import json

    from .common import TASKS

    path = Path(TASKS[task]["eval_seed_cache"])
    checked = json.loads(path.read_text())["checked"]
    feasible = sorted(int(s) for s, r in checked.items() if r.get("feasible") and int(s) >= start)
    if len(feasible) < n:
        raise SystemExit(f"{path}: only {len(feasible)} feasible seeds >= {start}, need {n}; extend the cache with "
                         f"robotwin/eval_ckpt.py --episodes {n}")
    return feasible[:n]
