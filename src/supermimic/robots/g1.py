"""Unitree G1 (29 DoF), mjlab's asset -- the paper's robot and this repository's original setup."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg

JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
ANCHOR_BODY = "torso_link"
ROOT_BODY = "pelvis"
COM_BODY = "torso_link"
FOOT_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"
ACTION_SCALE = G1_ACTION_SCALE
ACTION_CLIP = None  # paper setup: unclipped targets
# Paper: 50 Hz control, 4 substeps of 5 ms.
SIM = dict(timestep=0.005, decimation=4, iterations=10, ls_iterations=20, nconmax=35, njmax=250)
# No robot-side extra randomization defined for the G1 (EnvCfg.q1rl_dr is Q1-only).
EXTRA_DR = None


def get_robot_cfg(act_delay_lag=(0, 0)):
    assert tuple(act_delay_lag) == (0, 0), "no actuator delay configured for the G1"
    return get_g1_robot_cfg()


def xml_path() -> Path:
    import mjlab

    return Path(mjlab.__file__).parent / "asset_zoo/robots/unitree_g1/xmls/g1.xml"


def load_model(xml: str | Path | None = None) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(xml or xml_path()))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    assert tuple(names[1:]) == JOINT_NAMES, f"joint order mismatch: {names[1:]}"
    return model
