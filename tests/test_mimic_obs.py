"""obs_mode mimic: the 119-d vector the policy assembles must be the one the Q1 runtime builds.

The reference implementation is q1_rl's Contract.build_obs (the builder its golden trace pins to
the robot's MIMIC_OPENSOURCE_V2 runtime). Fed the mjlab simulator's own state and the command's
current reference frame, it has to reproduce Policy.mimic_obs(obs["policy"], obs["goal"]).
"""

import os
import sys

import numpy as np
import pytest
import torch

from _robot import NPZ, clips  # noqa: E402
from supermimic.robots import ROBOT

pytestmark = [
    pytest.mark.skipif(ROBOT != "q1", reason="the MIMIC_OPENSOURCE_V2 layout is the Q1 runtime's"),
    pytest.mark.skipif(not torch.cuda.is_available() or not NPZ.exists(), reason="needs CUDA + Q1 npz"),
]


def test_mimic_obs_matches_q1_contract():
    from supermimic.envs import SuperMimicEnvCfgArgs, make_env
    from supermimic.envs.mdp.motion_library import discover_npz
    from supermimic.policy.nets import MIMIC_DIM, Policy, PolicyCfg
    from supermimic.robots import GOAL_FEAT_DIM
    from supermimic.robots.q1 import Q1_ROOT

    sys.path.insert(0, str(Q1_ROOT))
    from q1_rl.contract import Contract

    c = Contract("mimic_opensource_v2")
    assert MIMIC_DIM == c.obs_dim == 119
    files = discover_npz(NPZ, names=clips(None))
    env = make_env(SuperMimicEnvCfgArgs(npz_files=[str(f) for f in files], num_envs=16, future_frames=1, history_length=1,
                                        obs_noise=False, domain_randomization=True, replay_capacity=64, seed=4), "cuda:0")
    try:
        robot = env.scene["robot"]
        q0 = robot.data.default_joint_pos[0]
        pol = Policy(PolicyCfg(history=1, goal_dim=GOAL_FEAT_DIM, mimic=True, mimic_q0=tuple(q0.tolist()),
                               encoder_hidden=(32,), decoder_hidden=(32,))).to(env.device)
        cmd = env.command_manager.get_term("motion")
        obs, _ = env.reset()
        worst = 0.0
        for _ in range(30):
            obs, *_ = env.step(0.5 * torch.randn(env.num_envs, c.n_joints, device=env.device))
            ours = pol.mimic_obs(obs["policy"], obs["goal"]).cpu().numpy()
            d = env.sim.data
            state = dict(
                base_quat=d.qpos[:, 3:7].cpu().numpy(),
                base_ang_vel=d.qvel[:, 3:6].cpu().numpy(),
                # what the encoders read: true angle + the per-episode bias
                joint_pos=(d.qpos[:, 7:] + robot.data.encoder_bias).cpu().numpy(),
                joint_vel=d.qvel[:, 6:].cpu().numpy(),
                prev_action=env.action_manager.action.cpu().numpy(),
                motion_ref_pos=cmd.joint_pos.cpu().numpy(),
                motion_ref_vel=cmd.joint_vel.cpu().numpy(),
                motion_ref_quat=cmd.root_quat_w.cpu().numpy(),
            )
            ref = c.build_obs(state)
            worst = max(worst, float(np.abs(ours - ref).max()))
        assert worst < 1e-4, worst
    finally:
        env.close()
