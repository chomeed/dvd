#!/usr/bin/env python3
"""One RoboTwin 2.0 simulator, driven over a multiprocessing connection by robotwin/eval_ckpt.py.

    <robotwin env python> robotwin/sim_worker.py --address <unix socket> --task open_laptop   (cwd: the RoboTwin root)

Runs in RoboTwin's own interpreter (numpy 1.x ABI, sapien 3.0.0b1, mplib 0.2.1, curobo), never in the training env.
The policy side never imports RoboTwin; this side never imports LeRobot. The authkey comes from $SIM_WORKER_AUTHKEY.

Protocol: the evaluator sends dicts, this worker answers each with one dict.
  {"cmd": "check", "seed": s}        RoboTwin's expert check (scripts/eval_policy_xpolicylab.py, eval_remote_policy):
                                     setup_demo(seed=s, is_test=True, eval_mode) -> play_once() -> close_env();
                                     feasible = plan_success and check_success(). UnStableError / exceptions: infeasible.
  {"cmd": "start", "seed": s, "ep": i}   setup_demo for the rollout; returns the first observation and step_lim.
  {"cmd": "step", "action": a[14]}   take_action(a, action_type="qpos") (joint targets: 6 + gripper per arm, absolute),
                                     then the observation; done = eval_success or take_action_cnt >= step_lim
                                     (is_episode_end of the official evaluator).
  {"cmd": "chunk", "actions": a[n,14]}  "step" for each action until done, ONE observation after the last executed
                                     one; also returns "steps" (actions executed). DSRL renders only at chunk ends.
  {"cmd": "end", "clear_cache": b}   close_env(clear_cache=b).
  {"cmd": "quit"}
Observation = what the LeRobot dataset holds (verified against chomeed/robotwin2_open_laptop_224x224 episode 0):
  images  cam_high / cam_left_wrist / cam_right_wrist / cam_front  <-  head_camera / left_camera / right_camera /
          front_camera, RGB uint8, the full 320x240 frame squashed to 224x224 with cv2.INTER_AREA (the dataset's
          "resize_mode": "squash"; INTER_AREA is the closest of 7 resamplers to the encoded frames, mean |diff| 1.2/255);
  state   get_obs()["joint_action"]["vector"] (14), the source of the dataset's observation.state.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from multiprocessing.connection import Client

import numpy as np

CAMERAS = {"head_camera": "cam_high", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist",
           "front_camera": "cam_front"}
SIZE = 224


def load_task_args(task: str, task_config: str) -> dict:
    """scripts/eval_policy_xpolicylab.py load_task_args + ensure_xpolicylab_observation_flags, without XPolicyLab."""
    import yaml
    from envs import CONFIGS_PATH

    with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml"), encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"], args["task_config"] = task, task_config
    data_type = args.setdefault("data_type", {})
    data_type["rgb"] = data_type["qpos"] = data_type["endpose"] = True
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        embodiments = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), encoding="utf-8") as f:
        cameras = yaml.safe_load(f)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cameras[head]["h"], cameras[head]["w"]
    emb = args["embodiment"]
    if len(emb) != 1:
        raise ValueError(f"only single dual-arm embodiments are supported here, got {emb}")
    robot_file = embodiments[emb[0]]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True
    with open(os.path.join(robot_file, "config.yml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    args["left_embodiment_config"] = args["right_embodiment_config"] = cfg
    args["eval_mode"] = True          # eval_remote_policy sets it before the loop: step_lim, unseen textures
    args["render_freq"] = 0
    return args


def observation(env) -> dict:
    import cv2

    raw = env.get_obs()
    images = {}
    for cam, key in CAMERAS.items():
        rgb = np.asarray(raw["observation"][cam]["rgb"], dtype=np.uint8)[..., :3]
        images[key] = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    state = np.asarray(raw["joint_action"]["vector"], dtype=np.float32).reshape(-1)
    ep = raw["endpose"]   # the demo dataset's aux.endpose: left pose (7), left gripper, right pose (7), right gripper
    endpose = np.asarray([*ep["left_endpose"], ep["left_gripper"], *ep["right_endpose"], ep["right_gripper"]],
                         dtype=np.float32)
    return {"images": images, "state": state, "endpose": endpose}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--task-config", default="demo_clean")
    a = p.parse_args()

    root = os.getcwd()
    if not os.path.isdir(os.path.join(root, "envs")) or not os.path.isdir(os.path.join(root, "assets", "embodiments")):
        sys.exit(f"sim_worker: run from the RoboTwin root (got cwd {root})")
    sys.path.insert(0, root)
    import importlib

    # RoboTwin renders with ray tracing + the OIDN denoiser (_base_task.setup_scene). OIDN in sapien 3.0.0b1 fails on
    # this GPU ("unsupported device type: CUDA") and silently leaves frames UN-denoised (~5x the dataset's pixel
    # noise); OptiX matches the dataset's frames. Override with RTW_DENOISER=oidn|optix|none.
    import sapien.render as _sr
    _set_den, _den = _sr.set_ray_tracing_denoiser, os.environ.get("RTW_DENOISER", "optix")
    _sr.set_ray_tracing_denoiser = lambda _requested: _set_den(_den)

    from envs.utils.create_actor import UnStableError

    args = load_task_args(a.task, a.task_config)
    env = getattr(importlib.import_module(f"envs.{a.task}"), a.task)()
    conn = Client(a.address, authkey=os.environ["SIM_WORKER_AUTHKEY"].encode())
    conn.send({"ready": True, "pid": os.getpid()})

    def safe_close(clear_cache=False):
        try:
            env.close_env(clear_cache=clear_cache)
        except Exception:
            pass

    while True:
        msg = conn.recv()
        cmd = msg["cmd"]
        try:
            if cmd == "quit":
                safe_close(True)
                conn.send({"ok": True})
                return
            if cmd == "check":
                try:
                    env.setup_demo(now_ep_num=0, seed=int(msg["seed"]), is_test=True, **args)
                    info = env.play_once()
                    feasible = bool(env.plan_success and env.check_success())
                    env.close_env()
                    conn.send({"ok": True, "feasible": feasible, "info": (info or {}).get("info", {})})
                except UnStableError:
                    safe_close()
                    conn.send({"ok": True, "feasible": False, "reason": "unstable"})
                except Exception as e:
                    safe_close()
                    if "CUDA" in str(e) or "out of memory" in str(e):   # infrastructure, not the seed: fatal, never cached
                        raise
                    conn.send({"ok": True, "feasible": False, "reason": f"expert_error: {type(e).__name__}: {e}"})
            elif cmd == "start":
                try:
                    env.setup_demo(now_ep_num=int(msg.get("ep", 0)), seed=int(msg["seed"]), is_test=True, **args)
                except UnStableError:
                    safe_close()
                    conn.send({"ok": False, "reason": "unstable"})
                    continue
                conn.send({"ok": True, "obs": observation(env), "step_lim": int(env.step_lim)})
            elif cmd == "step":
                env.take_action(np.asarray(msg["action"], dtype=np.float64).reshape(-1), action_type="qpos")
                success = bool(env.eval_success)
                done = success or env.take_action_cnt >= env.step_lim
                conn.send({"ok": True, "obs": observation(env), "success": success, "done": done,
                           "t": int(env.take_action_cnt)})
            elif cmd == "chunk":   # several actions, ONE observation (rendered after the last executed one)
                acts = np.asarray(msg["actions"], dtype=np.float64).reshape(len(msg["actions"]), -1)
                success = done = False
                n = 0
                for act in acts:
                    env.take_action(act, action_type="qpos")
                    n += 1
                    success = bool(env.eval_success)
                    done = success or env.take_action_cnt >= env.step_lim
                    if done:
                        break
                conn.send({"ok": True, "obs": observation(env), "success": success, "done": done,
                           "t": int(env.take_action_cnt), "steps": n})
            elif cmd == "end":
                env.close_env(clear_cache=bool(msg.get("clear_cache", False)))
                conn.send({"ok": True})
            else:
                conn.send({"ok": False, "error": f"unknown cmd {cmd!r}"})
        except Exception:
            conn.send({"ok": False, "error": traceback.format_exc()})


if __name__ == "__main__":
    main()
