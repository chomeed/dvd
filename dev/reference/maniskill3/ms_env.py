"""The ManiSkill3 environments of the training datasets (the converter's ms_common.py, as described by its author):

  agentview   = the task's base_camera with pose look_at(eye, target) and fov 80 deg, 224x224
  eye_in_hand = PegInsertionSide-v1: panda_wristcam's stock hand_camera (on camera_link), 224x224
                LiftPegUpright-v1:   plain "panda" plus a weightless camera on panda_hand at the same mount pose
                                     (panda_hand -> camera_link of panda_v3.urdf: the pose commented in ManiSkill's
                                     panda.py), fov pi/2, 224x224
  control pd_ee_delta_pose, sim physx_cpu (spelled "cpu" in this ManiSkill), shader_pack default
"""
import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import sapien
from mani_skill.envs.tasks.tabletop.lift_peg_upright import LiftPegUprightEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils.registration import register_env
from mani_skill.utils.sapien_utils import look_at

AGENTVIEW = {
    "LiftPegUpright-v1": dict(eye=[0.40, -0.35, 0.45], target=[-0.05, 0.00, 0.15], fov=np.deg2rad(80.0)),
    "PegInsertionSide-v1": dict(eye=[0.45, 0.00, 0.45], target=[-0.05, 0.05, 0.10], fov=np.deg2rad(80.0)),
}
HAND_MOUNT = sapien.Pose(p=[0.0464982, -0.0200011, 0.0360011], q=[0, 0.70710678, 0, 0.70710678])


@register_env("LiftPegUprightHandCam-v1", max_episode_steps=50)
class LiftPegUprightHandCam(LiftPegUprightEnv):
    @property
    def _default_sensor_configs(self):
        return super()._default_sensor_configs + [
            CameraConfig("hand_camera", HAND_MOUNT, 128, 128, np.pi / 2, 0.01, 100,
                         mount=self.agent.robot.links_map["panda_hand"])]


def make_env(env_id, max_episode_steps=None, **kw):
    cam = AGENTVIEW[env_id]
    sensors = dict(shader_pack="default",
                   base_camera=dict(width=224, height=224, pose=look_at(cam["eye"], cam["target"]), fov=cam["fov"]),
                   hand_camera=dict(width=224, height=224))
    if env_id == "LiftPegUpright-v1":
        make_id, robot = "LiftPegUprightHandCam-v1", "panda"
    else:
        make_id, robot = env_id, "panda_wristcam"
    if max_episode_steps is not None:
        kw["max_episode_steps"] = max_episode_steps
    return gym.make(make_id, obs_mode="rgb", control_mode="pd_ee_delta_pose", sim_backend="cpu",  # = physx_cpu in the converter's newer ManiSkill
                    render_backend="gpu", robot_uids=robot, sensor_configs=sensors, num_envs=1, **kw)
