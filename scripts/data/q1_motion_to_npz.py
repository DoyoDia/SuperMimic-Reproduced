"""q1_rl motion npz (runs/motions/*.npz, 50 Hz, contract joint order) -> this repo's npz format.

    SM_ROBOT=q1 python scripts/data/q1_motion_to_npz.py ../../runs/motions/clip.npz [...] -o data/npz/q1

Takes the root pose and velocity (body 0 = pelvis) and the joints from the q1_rl file and
recomputes every body's link pose and link-origin velocity with this repo's CPU FK on the
model mjlab simulates, so the reference uses exactly the conventions the env reads back.
Prints how far the recomputed body positions are from the q1_rl file's (same model -> ~0).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("SM_ROBOT", "q1")

from supermimic.data.motion_convert import ResampledMotion, forward_kinematics  # noqa: E402
from supermimic.robots import JOINT_NAMES, ROBOT, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("-o", "--out-dir", type=Path, required=True)
    a = ap.parse_args()
    assert ROBOT == "q1", "run with SM_ROBOT=q1"
    model = load_model()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in a.npz:
        z = np.load(f, allow_pickle=False)
        fps = float(np.asarray(z["fps"]).ravel()[0])
        assert abs(fps - 50.0) < 1e-6, f"{f}: {fps} fps, expected 50"
        q = z["body_quat_w"][:, 0].astype(np.float64)
        motion = ResampledMotion(
            fps=fps,
            root_pos=z["body_pos_w"][:, 0].astype(np.float64),
            root_quat=q / np.linalg.norm(q, axis=1, keepdims=True),
            joint_pos=z["joint_pos"].astype(np.float64),
            root_lin_vel_w=z["body_lin_vel_w"][:, 0].astype(np.float64),
            root_ang_vel_w=z["body_ang_vel_w"][:, 0].astype(np.float64),
            joint_vel=z["joint_vel"].astype(np.float64),
        )
        b = forward_kinematics(model, motion)
        n = min(len(b.body_names), z["body_pos_w"].shape[1])
        err = np.abs(b.pos_w[:, :n] - z["body_pos_w"][:, :n]).max()
        out = a.out_dir / f"{f.stem}.npz"
        np.savez(
            out,
            fps=np.array([fps], dtype=np.float32),
            joint_pos=motion.joint_pos.astype(np.float32),
            joint_vel=motion.joint_vel.astype(np.float32),
            body_pos_w=b.pos_w.astype(np.float32),
            body_quat_w=b.quat_w.astype(np.float32),
            body_lin_vel_w=b.lin_vel_w.astype(np.float32),
            body_ang_vel_w=b.ang_vel_w.astype(np.float32),
            joint_names=np.array(JOINT_NAMES),
            body_names=np.array(b.body_names),
            source=np.array(str(f)),
            input_fps=np.array([fps], dtype=np.float32),
        )
        print(f"{out}: {motion.num_frames} frames ({(motion.num_frames - 1) / fps:.2f} s), "
              f"body positions vs q1_rl file max {1000 * err:.3f} mm")


if __name__ == "__main__":
    main()
