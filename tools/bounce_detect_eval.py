"""Bounce mode: how well the head-camera detector measures a ball in the air (sim, rendered 1280 x 720 frames, known truth).

The whole sim pipeline (run_policy --sim --bounce) keeps the ball 0.5 s per drop with the detector and 5.7 s with perfect
detections at the same frame rate and latency (docs/bounce.md): what the detector gets wrong is the gap. This renders the
simulated Albert's head camera with the ball placed at known heights above the blade (arm at home, jittered), runs the
detector as run_policy does in bounce mode, and reports the pixel-centre error, the apparent radius against the true one,
and the 3D error in the blade frame, by height.

    python -m tools.bounce_detect_eval --n 300                # current detector
    python -m tools.bounce_detect_eval --n 300 --save-crops logs/bounce_diag/crops.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from albert.ball_camera import CameraModel, air_roi, ball_3d, blade_roi, detect_roi, refine_ball
from albert.common import ARM_IDX, HOME, NECK_PITCH_IDX, NECK_YAW_IDX, WAIST_IDX, Kinematics, fw_to_mjcf, look_at, mjcf_to_fw
from albert.sim_robot import SIM_CAMERA_FILE, SimAlbert
from asimov_pp.model import BALL_R, BLADE_HT, BLADE_R


def camera(calibrated, size):
    from albert.common import CALIB_FILE_SIM
    j = json.loads((CALIB_FILE_SIM if calibrated else SIM_CAMERA_FILE).read_text())
    p = list(j["params"]); p[6] *= size[0] / j["width"]
    return CameraModel(size[0], size[1], p), j["ball"] if "ball" in j else None


def measure(img, ball, cam, hp, hR, b_c, b_R, hint_px, hint_r, step=4, refine=False):
    """run_policy's bounce-mode detection for one frame: on the blade first, else in the air near the hinted pixel; then the
    centre and radius refined on the silhouette (refine=True, run_policy's default) or, coarse, the radius re-measured by the
    in-air search. -> (x, y, r) or None, and whether it came from the in-air search. No radius scale here (run_policy
    measures one on the resting ball)."""
    roi = blade_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, step=step)
    _, depth = cam.project(b_c, hp, hR)
    r_blade = float(cam._intr(cam.p[6])[0] * BALL_R / depth)
    aroi = air_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, 0.25, step=step)
    det = detect_roi(img, ball, roi, step=step, r_px=r_blade, expect=hint_px)
    air = False
    if det is None:
        det = detect_roi(img, ball, aroi, step=step, on_blade=False, r_px=hint_r, expect=hint_px)
        air = det is not None
    elif not refine:
        d2 = detect_roi(img, ball, aroi, step=step, on_blade=False, r_px=det[2], expect=det[:2], gate_px=max(det[2], 4.0))
        det = None if d2 is None else (det[0], det[1], d2[2])
    if det is not None and refine:
        det = refine_ball(img, det, ball, r_hint=hint_r)
    return det, air


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hmax", type=float, default=0.20, help="highest ball centre above the blade's resting height (m)")
    p.add_argument("--hint-px", type=float, default=8.0, help="predictor's pixel error given as the hint (px, std)")
    p.add_argument("--refine", action="store_true", help="full-resolution refinement of the centre and radius (refine_ball)")
    p.add_argument("--calibrated", action="store_true", help="3D from the sim's calibration (default: the rendered camera)")
    p.add_argument("--save-crops", default=None)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    robot = SimAlbert(seed=a.seed, bounce=True)
    cam, ball = camera(a.calibrated, robot.cam_size)
    ball = ball or dict(color="white", max_sat=0.30, min_val=0.50)
    kin = Kinematics()
    hold = np.array(robot.get_state().joint_pos)
    hold[ARM_IDX] = mjcf_to_fw(HOME)
    hold[NECK_YAW_IDX], hold[NECK_PITCH_IDX] = look_at(Kinematics(), HOME)
    robot.set_joints(hold, duration=1.0)
    fx = cam._intr(cam.p[6])[0]
    out, crops = [], []
    for i in range(a.n):
        q = hold.copy()
        q[ARM_IDX] = mjcf_to_fw(HOME + rng.normal(0, 0.05, 5))
        robot.set_joints(q, duration=0.1)
        h = float(rng.uniform(0, a.hmax)) if rng.uniform() > 0.2 else 0.0
        rr, ang = 0.05 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        robot.place_ball(rr * np.cos(ang), rr * np.sin(ang), height=h)
        robot.sync_render()
        img = robot._render_head()
        tr = robot._frame_truth()
        st = robot.get_state(); qq = np.array(st.joint_pos)
        kin.update(fw_to_mjcf(qq[ARM_IDX]), waist=qq[WAIST_IDX], neck_yaw=qq[NECK_YAW_IDX], neck_pitch=qq[NECK_PITCH_IDX], base_quat=st.quat)
        hp, hR = kin.head_pose(); b_c, b_R = kin.blade_frame()
        P = b_c + b_R @ tr["rel"]
        px, z = cam.project(P, hp, hR)
        hint = (px[0] + rng.normal(0, a.hint_px), px[1] + rng.normal(0, a.hint_px))
        det, air = measure(img, ball, cam, hp, hR, b_c, b_R, hint, fx * BALL_R / z, refine=a.refine)
        row = dict(h=float(tr["rel"][2] - BALL_R - BLADE_HT), true_px=tr["px"], true_r=tr["r_px"], det=det, air=air)
        if det is not None:
            z3, _ = ball_3d(cam, det, hp, hR)
            row["err3"] = b_R.T @ (z3 - P)
            row["err_rng"] = float(np.linalg.norm(z3 - hp) - np.linalg.norm(P - hp))  # roughly along the ray
        out.append(row)
        if a.save_crops and len(crops) < 24 and det is not None:
            x, y = int(tr["px"][0]), int(tr["px"][1]); R_ = int(2 * tr["r_px"])
            c = img[max(0, y - R_):y + R_, max(0, x - R_):x + R_].copy()
            if c.shape[0] == 2 * R_ and c.shape[1] == 2 * R_:
                crops.append(c)
    robot.close()
    report(out, a)
    if a.save_crops and crops:
        from PIL import Image
        s = max(c.shape[0] for c in crops)
        tiles = [np.array(Image.fromarray(c).resize((s, s), Image.NEAREST)) for c in crops]
        rows_ = [np.concatenate(tiles[k:k + 6], 1) for k in range(0, len(tiles) - len(tiles) % 6, 6)]
        Image.fromarray(np.concatenate(rows_, 0)).resize((6 * 160, len(rows_) * 160), Image.NEAREST).save(a.save_crops)
        print("crops:", a.save_crops)


def report(out, a):
    h = np.array([r["h"] for r in out])
    found = np.array([r["det"] is not None for r in out])
    print(f"{len(out)} frames, ball found in {found.mean():.0%} ({'refined' if a.refine else 'coarse'}, "
          f"{'calibrated' if a.calibrated else 'exact'} camera)")
    print(f"{'height':>12} {'n':>4} {'found':>6} {'centre px':>14} {'bias x, y px':>14} {'radius / true':>16} {'3D err mm':>10} "
          f"{'range mm':>14} {'normal mm':>10}")
    for lo, hi in [(-0.01, 0.002), (0.002, 0.02), (0.02, 0.06), (0.06, 0.12), (0.12, 0.3)]:
        k = (h >= lo) & (h < hi)
        f = [r for r, kk in zip(out, k) if kk and r["det"] is not None]
        if not f:
            continue
        dc = np.array([[r["det"][0] - r["true_px"][0], r["det"][1] - r["true_px"][1]] for r in f])
        rr = np.array([r["det"][2] / r["true_r"] for r in f])
        e3 = np.array([r["err3"] for r in f]) * 1000
        rg = np.array([r["err_rng"] for r in f]) * 1000
        print(f"{100 * max(lo, 0):5.1f}-{100 * hi:4.1f} cm {k.sum():4d} {len(f) / k.sum():6.0%} "
              f"{np.median(np.hypot(*dc.T)):6.1f} (p90 {np.percentile(np.hypot(*dc.T), 90):4.1f}) "
              f"{np.median(dc[:, 0]):+5.1f}, {np.median(dc[:, 1]):+5.1f} "
              f"{np.median(rr):6.3f} +- {np.std(rr):.3f} {np.median(np.linalg.norm(e3, axis=1)):10.1f} "
              f"{np.median(rg):+6.1f} +- {np.std(rg):4.1f} {np.median(e3[:, 2]):+10.1f}")


if __name__ == "__main__":
    main()
