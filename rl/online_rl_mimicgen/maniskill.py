"""ManiSkill3 tasks for the RL code: the task table, the simulator set-up of the demonstration dataset, and a gym
wrapper with the interface of the MimicGen wrapper (lerobot_env_mimicgen.MimicGenGymEnv).

One task is part of the paper: LiftPegUpright-v1, task id `lift_peg`. The rest of the package reaches this module at
three places, all of which leave the MimicGen tasks untouched:

  common.TASKS                 gets the task's record (demo dataset, base policy, state width 9, horizon 400)
  train_online.make_env        returns ManiSkillGymEnv for the task; both trainers and all evaluators build their
                               environment through that function
  common.FrozenPolicyPrior     conditions the base policy on TEXT, the sentence it was trained with. (The MimicGen
                               base policies are conditioned on their task id instead; AGENTS.md, section 8.)

The simulator must render what the demonstration dataset was rendered with, or the base policy, the dynamics model
and the value model see other images than they were trained on (envs/maniskill3/README.md documents the set-up):

  agentview    the task's base_camera moved to look_at(eye, target) with a field of view of 80 degrees, 224 x 224
  eye_in_hand  a weightless camera on panda_hand at the mount pose of panda_wristcam's camera_link, field of view
               90 degrees, 224 x 224. The demonstrations were recorded with the plain "panda" robot; panda_wristcam
               would add a 0.564 kg camera body and change the dynamics.
  control      pd_ee_delta_pose at 20 Hz, CPU physics, GPU rendering, shader pack "default"
  state        9-D: tool-centre-point position (3), quaternion (4, xyzw, as the simulator returns it) and the two
               finger joint positions
  reward       1.0 on the step the task succeeds, else 0; the episode terminates on success and is truncated at the
               horizon

mani_skill and sapien are imported inside the functions: this module imports in the main environment, and the
MimicGen tasks never need the ManiSkill3 environment (README.md, "Reproduce: ManiSkill3").

Provenance: the paper's LiftPegUpright runs used this package unmodified plus a hook module that installed exactly
these three things at interpreter start (reference/maniskill3/ms_dsrl_patch.py, ms_dicerl_hooks.py and ms_env.py are
its files, verbatim). This module is those hooks written as ordinary code.
"""
from __future__ import annotations

from pathlib import Path

SPECS = {
    "lift_peg": {
        "env_id": "LiftPegUpright-v1",
        "dataset": "maniskill3_lift_peg_upright_224x224_robotstate9",
        "prior": "lift_peg_10k",
        "horizon": 400,
        "text": "Pick up the peg lying on the table and stand it upright.",
        "agentview": {"eye": [0.40, -0.35, 0.45], "target": [-0.05, 0.00, 0.15], "fov_deg": 80.0},
    },
}

HAND_CAMERA_ENV = "LiftPegUprightHandCam-v1"
HAND_MOUNT = {"p": [0.0464982, -0.0200011, 0.0360011], "q": [0, 0.70710678, 0, 0.70710678]}   # panda_hand -> camera_link
_registered = False


def task_records(data_root: Path, ckpt_root: Path) -> dict:
    """The record common.TASKS holds for each task (the same four fields as a MimicGen task)."""
    return {task: {"dataset_root": data_root / spec["dataset"], "il_output": ckpt_root / "priors" / spec["prior"],
                   "state_dim": 9, "horizon": spec["horizon"]}
            for task, spec in SPECS.items()}


def wm_folder_prefix(task: str) -> str:
    """What the folder of a task's dynamics model starts with: maniskill3_<task>_224x224_dinowm."""
    return f"maniskill3_{task}_224x224_dinowm"


def env_config(task: str):
    """The environment config make_policy needs for a pretrained base policy (it only supplies the 7-D action
    feature), with .task set to the training sentence: FrozenPolicyPrior feeds env_cfg.task as the language input."""
    from lerobot_env_mimicgen import MimicGenEnvConfig

    cfg = MimicGenEnvConfig(task="square_d0")
    cfg.task = SPECS[task]["text"]
    return cfg


def _register_hand_camera_env() -> None:
    global _registered
    if _registered:
        return
    import numpy as np
    import sapien
    from mani_skill.envs.tasks.tabletop.lift_peg_upright import LiftPegUprightEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.registration import register_env

    mount = sapien.Pose(p=HAND_MOUNT["p"], q=HAND_MOUNT["q"])

    @register_env(HAND_CAMERA_ENV, max_episode_steps=50)
    class LiftPegUprightHandCam(LiftPegUprightEnv):
        @property
        def _default_sensor_configs(self):
            return super()._default_sensor_configs + [
                CameraConfig("hand_camera", mount, 128, 128, np.pi / 2, 0.01, 100,
                             mount=self.agent.robot.links_map["panda_hand"])]

    _registered = True


def make_sim(task: str, max_episode_steps: int | None = None, **kwargs):
    """The ManiSkill3 environment of the task's demonstration dataset (one environment, CPU physics, GPU rendering)."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import numpy as np
    from mani_skill.utils.sapien_utils import look_at

    spec = SPECS[task]
    if spec["env_id"] != "LiftPegUpright-v1":
        raise ValueError(f"no simulator set-up for {spec['env_id']}")
    _register_hand_camera_env()
    cam = spec["agentview"]
    sensors = dict(shader_pack="default",
                   base_camera=dict(width=224, height=224, pose=look_at(cam["eye"], cam["target"]),
                                    fov=np.deg2rad(cam["fov_deg"])),
                   hand_camera=dict(width=224, height=224))
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    # sim_backend "cpu" is how mani_skill 3.0.0b15 spells physx_cpu
    return gym.make(HAND_CAMERA_ENV, obs_mode="rgb", control_mode="pd_ee_delta_pose", sim_backend="cpu",
                    render_backend="gpu", robot_uids="panda", sensor_configs=sensors, num_envs=1, **kwargs)


_GYM_ENV_CLASS = None


def _gym_env_class():
    global _GYM_ENV_CLASS
    if _GYM_ENV_CLASS is not None:
        return _GYM_ENV_CLASS
    import gymnasium
    import numpy as np
    import torch
    from gymnasium import spaces

    class ManiSkillGymEnv(gymnasium.Env):
        metadata = {"render_modes": ["rgb_array"]}

        def __init__(self, task: str, horizon: int):
            self.task, self.horizon, self._t = SPECS[task]["text"], int(horizon), 0
            self._env = make_sim(task, max_episode_steps=10 ** 6)       # truncation happens here, at the horizon
            img = spaces.Box(0, 255, (224, 224, 3), np.uint8)
            self.observation_space = spaces.Dict({"pixels": spaces.Dict({"agentview": img, "eye_in_hand": img}),
                                                  "agent_pos": spaces.Box(-np.inf, np.inf, (9,), np.float32)})
            self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)
            self._latest = None

        def _obs(self, obs):
            u = self._env.unwrapped
            tcp = u.agent.tcp.pose
            q = tcp.q[0].cpu().numpy()
            state = np.concatenate([tcp.p[0].cpu().numpy(), q[[1, 2, 3, 0]],
                                    u.agent.robot.get_qpos()[0, -2:].cpu().numpy()]).astype(np.float32)
            imgs = {"agentview": obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy(),
                    "eye_in_hand": obs["sensor_data"]["hand_camera"]["rgb"][0].cpu().numpy()}
            self._latest = imgs
            return {"pixels": imgs, "agent_pos": state}

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            obs, _ = self._env.reset(seed=seed)
            self._t = 0
            return self._obs(obs), {"is_success": False, "task": self.task}

        def step(self, action):
            a = np.asarray(action, dtype=np.float32).reshape(7)
            obs, _, _, _, info = self._env.step(torch.as_tensor(a[None]))
            self._t += 1
            success = bool(info["success"][0])
            truncated = self._t >= self.horizon and not success
            return (self._obs(obs), float(success), success, truncated,
                    {"is_success": success, "task": self.task, "elapsed_steps": self._t})

        def render(self):
            if self._latest is None:
                raise RuntimeError("Call reset() before render()")
            return np.concatenate((self._latest["agentview"], self._latest["eye_in_hand"]), axis=1)

        def close(self):
            self._env.close()

    _GYM_ENV_CLASS = ManiSkillGymEnv
    return _GYM_ENV_CLASS


def make_env(task: str, horizon: int | None = None, **variants):
    """train_online.make_env for a ManiSkill3 task. Only the plain sparse-reward environment exists: any of the
    MimicGen environment variants (dense reward, insertion, holder noise, fixed or jittered goal) is refused."""
    asked = {name: value for name, value in variants.items() if value}
    if asked:
        raise ValueError(f"{task}: only the plain sparse-reward ManiSkill3 environment exists (got {asked})")
    return _gym_env_class()(task, horizon or SPECS[task]["horizon"])
