"""Run dvd's DSRL code (online_rl_mimicgen, unmodified) on ManiSkill3 tasks.

Loaded at interpreter start by maniskill_dsrl.pth in mtdit_eval/venv_ms, and only when MS_DSRL=1, so the trainer and
the eval subprocesses it spawns (sys.executable -m ...eval_dsrl_ckpt, environment inherited) all get it. It adds
three hooks and changes nothing else:

  common.TASKS          + lift_peg / peg_insertion: demo dataset, prior (the checkpoint whose rollouts trained the
                          world model and V), state_dim 9 (the prior's whole state), horizon 400 / 500
  train_online.make_env  those tasks -> ManiSkillGymEnv, the MimicGenGymEnv interface on mtdit_eval/ms_env.make_env
                          (the environment verified against the training datasets)
  lerobot_env_mimicgen.MimicGenEnvConfig
                         those tasks -> a MimicGen config (it only supplies the 7-D action feature to make_policy for a
                          pretrained prior) whose .task is the training SENTENCE: FrozenPolicyPrior feeds env_cfg.task
                          as the language input, and these priors were trained on the sentence, not on a task id

ManiSkillGymEnv: obs {"pixels": {"agentview", "eye_in_hand"} uint8 224x224x3, "agent_pos": [tcp p, tcp q xyzw,
finger qpos]}; reward 1.0 on the success step else 0 (sparse, like robosuite's); terminated on success; truncated at
the horizon; info {"is_success", "task", "elapsed_steps"}; render() = the two cameras side by side.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path("/scratch2/chomeed/hf_cache/lerobot/chomeed")
PRIORS = ROOT / "outputs" / "maniskill_dsrl" / "priors"

MS_TASKS = {
    "lift_peg": dict(env_id="LiftPegUpright-v1", dataset="maniskill3_lift_peg_upright_224x224_robotstate9",
                     prior="lift_peg_10k", horizon=400,
                     text="Pick up the peg lying on the table and stand it upright."),
    "peg_insertion": dict(env_id="PegInsertionSide-v1", dataset="maniskill3_peg_insertion_side_224x224_robotstate9",
                          prior="peg_insertion_20k", horizon=500,
                          text="Pick up the peg and insert its orange end into the hole in the box."),
    # alias of lift_peg for fitting V on the 50-demo prior's own rollouts (maniskill_wm WS_TASK lift_peg_50demos);
    # DSRL runs keep task lift_peg and point at its world model / V with WMV=lift_peg_50demos (run_dsrl.sbatch)
    "lift_peg_50demos": dict(env_id="LiftPegUpright-v1", dataset="maniskill3_lift_peg_upright_224x224_robotstate9",
                             prior="lift_peg_50demos_40k", horizon=400,
                             text="Pick up the peg lying on the table and stand it upright."),
}


def _paths():
    for p in (ROOT / "mtdit_eval", ROOT / "dvd" / "rl", ROOT / "dvd" / "envs" / "lerobot_env_mimicgen" / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _make_gym_env_class():
    import gymnasium
    import numpy as np
    import torch
    from gymnasium import spaces

    class ManiSkillGymEnv(gymnasium.Env):
        metadata = {"render_modes": ["rgb_array"]}

        def __init__(self, task: str, horizon: int):
            from ms_env import make_env as ms_make_env
            spec = MS_TASKS[task]
            self.task, self.horizon, self._t = spec["text"], int(horizon), 0
            self._env = ms_make_env(spec["env_id"], max_episode_steps=10 ** 6)   # truncated here, at the horizon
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

    return ManiSkillGymEnv


def apply():
    _paths()
    import lerobot_env_mimicgen
    import online_rl_mimicgen.common as common
    import online_rl_mimicgen.train_online as train_online

    for k, v in MS_TASKS.items():
        common.TASKS[k] = {"dataset_root": DATA / v["dataset"], "il_output": PRIORS / v["prior"],
                           "state_dim": 9, "horizon": v["horizon"]}

    gym_cls = _make_gym_env_class()
    orig_make_env = train_online.make_env

    def make_env(task, horizon=None, reward_shaping=False, **kw):
        if task in MS_TASKS:
            if reward_shaping or any(kw.values()):
                raise ValueError(f"{task}: only the plain sparse-reward env exists (got reward_shaping/{kw})")
            return gym_cls(task, horizon or MS_TASKS[task]["horizon"])
        return orig_make_env(task, horizon, reward_shaping, **kw)

    train_online.make_env = make_env

    orig_cfg = lerobot_env_mimicgen.MimicGenEnvConfig

    def env_config(task="coffee_d0", *args, **kwargs):
        if task in MS_TASKS:
            cfg = orig_cfg(task="square_d0")
            cfg.task = MS_TASKS[task]["text"]
            return cfg
        return orig_cfg(task, *args, **kwargs)

    lerobot_env_mimicgen.MimicGenEnvConfig = env_config
    if os.environ.get("DSRL_DEMO_EPISODES"):
        _limit_demo_episodes(int(os.environ["DSRL_DEMO_EPISODES"]))
    common.MS_DSRL_PATCHED = True


def _limit_demo_episodes(n: int) -> None:
    """DSRL_DEMO_EPISODES=n: the replay's demo buffer keeps demo episodes 0..n-1 only, the demos a prior trained with
    --dataset.episodes=[0..n-1] saw. Later episodes are dropped by masking their success flags (chunk_demo_rows skips
    demos that never succeed), and the limit enters the encoded store's cache key so the all-demo store is not reused."""
    import numpy as np
    import online_rl_mimicgen.baselines.dsrl_demos as dd

    orig_chunk, orig_build = dd.chunk_demo_rows, dd.DemoStore.build.__func__

    def chunk_first_n(episodes, success, *a, **k):
        return orig_chunk(episodes, np.asarray(success, dtype=bool) & (np.asarray(episodes) < n), *a, **k)

    def build(cls, **kw):
        kw["prior_id"] = f"{kw.get('prior_id', '')}|demo_episodes<{n}"
        dd.chunk_demo_rows = chunk_first_n
        try:
            return orig_build(cls, **kw)
        finally:
            dd.chunk_demo_rows = orig_chunk

    dd.DemoStore.build = classmethod(build)
    print(f"[ms-dsrl] demo buffer limited to demo episodes 0-{n - 1}", flush=True)


def wandb_group(name: str) -> str | None:
    """wandb group of a DSRL run from its --wandb-name, in the campaign's style (<task>_q_dsrl / <task>_ours_mcinit_dsrl):
    the 50-demo prior adds _50demos to the task, DVD on the base-stage world model (no _cont in the name) adds _basewm."""
    m = re.match(r"dsrl-na-(q|dvd[\d.]+)_([a-z_]+?)_\2(_50demos)?_\d+k_", name)
    if not m:
        return None
    task = m[2] + (m[3] or "")
    if m[3] and not re.search(r"_demo\d+ep", name):
        task += "_alldemos"      # the first 50-demo runs, superseded: their demo buffer held all of the task's demos
    if m[1] == "q":
        return f"{task}_q_dsrl"
    arm = "ours_dsrl" if "_dpinitvtd_" in name else "ours_mcinit_dsrl"   # the campaign's ours / oursmc groups
    own = "_ownwmv" if "_wmv" in name else ""   # world model and V fitted on the prior's own rollouts (WMV=...)
    return f"{task}_{arm}" + ("" if "_cont" in name else "_basewm") + own


if os.environ.get("MS_DSRL") == "1":
    apply()
    # dsrl_dino's wandb.init passes no group, so WANDB_RUN_GROUP decides it (sys.argv is already set at sitecustomize)
    if "--wandb-name" in sys.argv[:-1] and not os.environ.get("WANDB_RUN_GROUP"):
        _g = wandb_group(sys.argv[sys.argv.index("--wandb-name") + 1])
        if _g:
            os.environ["WANDB_RUN_GROUP"] = _g
