"""Robot selection: ``SM_ROBOT=g1`` (default, the paper's Unitree G1) or ``SM_ROBOT=q1`` (启元 Q1).

Everything robot-specific lives in one module per robot; the rest of the code reads the
dimensions below, all derived from the joint count NJ:

    state  s = [root_pos 3, root_quat 4, joint_pos NJ, root_lin_vel_w 3, root_ang_vel_b 3, joint_vel NJ]
    STATE_DIM = 13 + 2 NJ (= NQ + NV)     canonical features FEAT_DIM = 13 + 2 NJ
    DELTA_DIM = 12 + 2 NJ                 policy observation OBS_DIM = 3 NJ + 6
    GOAL_FEAT_DIM = 2 NJ + 10             sim context XI_DIM = 1 + NJ + 3

A robot module provides JOINT_NAMES, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, FOOT_GEOM_REGEX,
COM_BODY, ACTION_SCALE, SIM (timestep, decimation, solver iterations, contact buffers),
get_robot_cfg() (mjlab EntityCfg) and load_model() (a CPU MjModel with the same bodies and
joint order, for the differentiable FK and the npz converter).
"""

from __future__ import annotations

import os

ROBOT = os.environ.get("SM_ROBOT", "g1") or "g1"

if ROBOT == "g1":
    from supermimic.robots.g1 import (  # noqa: F401
        ACTION_CLIP,
        ACTION_SCALE,
        ANCHOR_BODY,
        COM_BODY,
        EXTRA_DR,
        FOOT_GEOM_REGEX,
        JOINT_NAMES,
        ROOT_BODY,
        SIM,
        TRACKED_BODIES,
        get_robot_cfg,
        load_model,
    )
elif ROBOT == "q1":
    from supermimic.robots.q1 import (  # noqa: F401
        ACTION_CLIP,
        ACTION_SCALE,
        ANCHOR_BODY,
        COM_BODY,
        EXTRA_DR,
        FOOT_GEOM_REGEX,
        JOINT_NAMES,
        ROOT_BODY,
        SIM,
        TRACKED_BODIES,
        get_robot_cfg,
        load_model,
    )
else:
    raise ValueError(f"unknown SM_ROBOT={ROBOT!r} (expected g1 or q1)")

NJ = len(JOINT_NAMES)
NQ = 7 + NJ
NV = 6 + NJ
STATE_DIM = NQ + NV
FEAT_DIM = 13 + 2 * NJ
DELTA_DIM = 12 + 2 * NJ
OBS_DIM = 3 * NJ + 6
GOAL_FEAT_DIM = 2 * NJ + 10
XI_DIM = 1 + NJ + 3

# Slices into the state vector.
S_JOINT_POS = slice(7, 7 + NJ)
S_ROOT_LIN_VEL = slice(7 + NJ, 10 + NJ)
S_ROOT_ANG_VEL = slice(10 + NJ, 13 + NJ)
S_JOINT_VEL = slice(13 + NJ, 13 + 2 * NJ)
# Encoder bias inside xi.
XI_BIAS = slice(1, 1 + NJ)
