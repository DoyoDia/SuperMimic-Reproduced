"""Q1 humanoid (22 DoF) from q1-humanoid-rl (https://github.com/DoyoDia/q1-humanoid-rl): its physics MJCF and deployment contract.

The model is ``robots/q1/q1_physics.xml`` (the one q1_rl trains on and the browser runs),
edited for mjlab: floor, actuators and keyframe removed (mjlab adds terrain, its own
position actuators and the initial state), and the collision geoms -- unnamed in the
file -- named, the soles as ``{left,right}_foot{k}_collision`` with contact priority so the
randomised foot friction is the one that applies (the file gives the floor priority 1).

Actuators: one builtin PD per joint with the contract's kp / kd / effort limit and the
file's armature 0.004, i.e. the same motor model as q1_rl's own environment.
Action scale 0.25 on every joint, the MIMIC_OPENSOURCE_V2 contract's.

q1-humanoid-rl is found from SM_Q1_ROOT, else from this file's place in q1-humanoid-rl/_ref/.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import mujoco

Q1_ROOT = Path(os.environ.get("SM_Q1_ROOT") or Path(__file__).resolve().parents[5])
XML = Q1_ROOT / "robots/q1/q1_physics.xml"
if not XML.exists():
    raise FileNotFoundError(f"{XML} not found; set SM_Q1_ROOT to the q1_rl checkout")


@lru_cache(maxsize=1)
def _contract():
    if str(Q1_ROOT) not in sys.path:
        sys.path.insert(0, str(Q1_ROOT))
    from q1_rl.contract import Contract

    return Contract("mimic_opensource_v2")


JOINT_NAMES: tuple[str, ...] = tuple(_contract().joint_names)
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
FOOT_GEOM_REGEX = r"^(left|right)_foot[0-9]+_collision$"
ACTION_SCALE: dict[str, float] = {n: float(_contract().action_scale) for n in JOINT_NAMES}
# Joint targets clipped to the joint limits, as the robot's MIMIC runtime does (q1_rl contract.action_to_target).
ACTION_CLIP: dict[str, tuple[float, float]] = {
    f"^{n}$": (float(_contract().lower[i]), float(_contract().upper[i])) for i, n in enumerate(JOINT_NAMES)
}
# 50 Hz control. 2 ms x 10: q1_rl's A/B found 2 ms training no worse than its 1 ms default.
SIM = dict(timestep=0.002, decimation=10, iterations=10, ls_iterations=20, nconmax=64, njmax=400)
FOOT_FRICTION = 0.6
# q1_rl's own domain randomization (EnvConfig defaults), applied with EnvCfg.q1rl_dr. Not part of xi:
# the world model sees these only as noise in the transitions.
EXTRA_DR = dict(
    kp_scale=(0.85, 1.15), kd_scale=(0.85, 1.15),   # per episode
    mass_scale=(0.9, 1.1),                          # every link, mass and inertia together, at startup
    pelvis_com=0.02,                                # m, uniform +- per axis, at startup (torso COM is xi's)
    encoder_bias=0.02,                              # rad (paper: 0.01)
    foot_friction=(0.4, 1.2),
    act_delay_s=(0.0, 0.010),                       # policy -> motor latency
)


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(XML))
    for g in list(spec.worldbody.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
    for a in list(spec.actuators):
        spec.delete(a)
    for k in list(spec.keys):
        spec.delete(k)
    counts: dict[str, int] = {}
    for g in spec.geoms:
        if g.contype == 0 and g.conaffinity == 0:
            continue
        body = g.parent.name
        k = counts[body] = counts.get(body, 0) + 1
        side = body.split("_")[0]
        if body.endswith("_ankle_roll_link"):
            g.name = f"{side}_foot{k}_collision"
            g.priority = 1
            g.friction[0] = FOOT_FRICTION
        elif not g.name:
            g.name = f"{body}_collision{k}"
    return spec


def get_robot_cfg(act_delay_lag=(0, 0)):
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    c = _contract()
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(f"^{n}$",),
            stiffness=float(c.kp[i]),
            damping=float(c.kd[i]),
            effort_limit=float(c.effort[i]),
            armature=0.004,
            delay_min_lag=int(act_delay_lag[0]),
            delay_max_lag=int(act_delay_lag[1]),
        )
        for i, n in enumerate(JOINT_NAMES)
    )
    key = mujoco.MjModel.from_xml_path(str(XML)).key_qpos[0]
    init = EntityCfg.InitialStateCfg(
        pos=tuple(float(x) for x in key[0:3]),
        joint_pos={f"^{n}$": float(c.default_dof_pos[i]) for i, n in enumerate(JOINT_NAMES)},
        joint_vel={".*": 0.0},
    )
    return EntityCfg(
        init_state=init,
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    )


def load_model(xml=None) -> mujoco.MjModel:
    """CPU model with the bodies and joint order mjlab simulates (for FK and npz conversion)."""
    model = get_spec().compile() if xml is None else mujoco.MjModel.from_xml_path(str(xml))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    assert tuple(names[1:]) == JOINT_NAMES, f"joint order mismatch: {names[1:]}"
    return model
