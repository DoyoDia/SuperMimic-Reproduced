"""Policy (goal encoder + shared decoder) and critic (paper Table A.4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from supermimic.world_model.dynamics import MLP
from supermimic.robots import FEAT_DIM, GOAL_FEAT_DIM, NJ, OBS_DIM, XI_DIM
from supermimic.world_model.heads import OBS_TERMS

GOAL_DIM = 10 * GOAL_FEAT_DIM
LATENT_DIM = 32
ACT_DIM = NJ
# MIMIC_OPENSOURCE_V2 layout: ref q NJ, ref qd NJ, ref gravity 3, gravity 3, IMU w 3, q - q0 NJ, qd NJ, last action NJ.
MIMIC_DIM = 5 * NJ + 9


@dataclass
class PolicyCfg:
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    latent_dim: int = LATENT_DIM
    history: int = 10
    # Fixed per-term observation scales (divide): joint_pos, joint_vel, base_ang_vel, projected_gravity, actions.
    obs_term_scale: tuple[float, ...] = (1.0, 5.0, 2.0, 1.0, 1.0)
    # Fixed goal feature scales: joint_pos 29, joint_vel 29, grav 3, ang_vel_b 3, lin_vel_h 3, height 1.
    goal_term_scale: tuple[float, ...] = (1.0, 5.0, 1.0, 2.0, 1.0, 1.0)
    decoder_last_gain: float = 0.01
    goal_dim: int = GOAL_DIM  # 680 (+9 with anchor_obs)
    mimic: bool = False  # EnvCfg.obs_mode == 'mimic': one MLP on the 119-d runtime observation
    mimic_q0: tuple[float, ...] | None = None  # default joint positions (ref q enters absolute)


@dataclass
class CriticCfg:
    hidden: tuple[int, ...] = (256, 128)


def _obs_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    parts = []
    for (name, d), s in zip(OBS_TERMS, cfg.obs_term_scale):
        parts.append(torch.full((cfg.history * d,), 1.0 / s))
    return torch.cat(parts)  # term-major layout matches the flattened history


def _goal_scale_vector(cfg: PolicyCfg, goal_dim: int) -> torch.Tensor:
    sizes = (NJ, NJ, 3, 3, 3, 1)
    per_frame = torch.cat([torch.full((n,), 1.0 / s) for n, s in zip(sizes, cfg.goal_term_scale)])
    k, extra = divmod(goal_dim, GOAL_FEAT_DIM)
    return torch.cat([per_frame.repeat(k), torch.ones(extra)])


class MotionEncoder(nn.Module):
    def __init__(self, cfg: PolicyCfg, goal_dim: int | None = None):
        super().__init__()
        goal_dim = goal_dim or cfg.goal_dim
        self.mlp = MLP(goal_dim, cfg.encoder_hidden, cfg.latent_dim)
        self.register_buffer("scale", _goal_scale_vector(cfg, goal_dim))

    def forward(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(goal * self.scale))


class Decoder(nn.Module):
    def __init__(self, cfg: PolicyCfg, obs_dim: int | None = None):
        obs_dim = obs_dim or cfg.history * OBS_DIM
        super().__init__()
        self.mlp = MLP(cfg.latent_dim + obs_dim, cfg.decoder_hidden, ACT_DIM, last_gain=cfg.decoder_last_gain)
        self.register_buffer("scale", _obs_scale_vector(cfg))

    def forward(self, z: torch.Tensor, obs_hist: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([z, obs_hist * self.scale], dim=-1))


def _mimic_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    sq, sqd, sw, sg, sa = cfg.obs_term_scale
    gq, gqd, gg = cfg.goal_term_scale[0:3]
    sizes_scales = ((NJ, gq), (NJ, gqd), (3, gg), (3, sg), (3, sw), (NJ, sq), (NJ, sqd), (NJ, sa))
    return torch.cat([torch.full((n,), 1.0 / s) for n, s in sizes_scales])


class Policy(nn.Module):
    """a = dec(enc_motion(g), o_hist). Extra goal interfaces can be registered later (plan Appendix B).

    With cfg.mimic, a = mlp(o119): the observation the Q1 MIMIC_OPENSOURCE_V2 runtime builds,
    assembled from the 1-frame proprioception (term-major [q - q0, qd, w, g, a]) and the current
    reference frame's goal features ([ref q - q0, ref qd, ref gravity, ...]); ``forward_mimic``
    takes the 119-d vector itself, which is what the exported ONNX does."""

    def __init__(self, cfg: PolicyCfg):
        super().__init__()
        self.cfg = cfg
        if cfg.mimic:
            assert cfg.history == 1 and cfg.goal_dim == GOAL_FEAT_DIM, "mimic: 1-frame history, 1 goal frame"
            assert cfg.mimic_q0 is not None and len(cfg.mimic_q0) == NJ
            self.encoders = nn.ModuleDict()
            self.mimic_mlp = MLP(MIMIC_DIM, cfg.decoder_hidden, ACT_DIM, last_gain=cfg.decoder_last_gain)
            self.register_buffer("mimic_scale", _mimic_scale_vector(cfg))
            self.register_buffer("q0", torch.tensor(cfg.mimic_q0, dtype=torch.float32))
            return
        self.encoders = nn.ModuleDict({"motion": MotionEncoder(cfg)})
        self.decoder = Decoder(cfg)

    def mimic_obs(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        j = NJ
        q, qd, w, g, a = obs_hist[..., 0:j], obs_hist[..., j : 2 * j], obs_hist[..., 2 * j : 2 * j + 3], obs_hist[..., 2 * j + 3 : 2 * j + 6], obs_hist[..., 2 * j + 6 : 3 * j + 6]
        ref_q, ref_qd, ref_g = goal[..., 0:j] + self.q0, goal[..., j : 2 * j], goal[..., 2 * j : 2 * j + 3]
        return torch.cat([ref_q, ref_qd, ref_g, g, w, q, qd, a], dim=-1)

    def forward_mimic(self, obs119: torch.Tensor) -> torch.Tensor:
        return self.mimic_mlp(obs119 * self.mimic_scale)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, interface: str = "motion") -> torch.Tensor:
        if self.cfg.mimic:
            return self.forward_mimic(self.mimic_obs(obs_hist, goal))
        return self.decoder(self.encoders[interface](goal), obs_hist)


class Critic(nn.Module):
    """V(canonical state 71, goal 680, xi 33, root error 4) -> scalar (one per interface)."""

    def __init__(self, cfg: CriticCfg, feat_dim: int = FEAT_DIM, goal_dim: int | None = None, xi_dim: int = XI_DIM, pcfg: PolicyCfg | None = None):
        super().__init__()
        pcfg = pcfg or PolicyCfg()
        goal_dim = goal_dim or pcfg.goal_dim
        self.mlp = MLP(feat_dim + goal_dim + xi_dim + 4, cfg.hidden, 1)
        self.register_buffer("goal_scale", _goal_scale_vector(pcfg, goal_dim))

    def forward(self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_root: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([feat, goal * self.goal_scale, xi_norm, e_root], dim=-1)).squeeze(-1)
