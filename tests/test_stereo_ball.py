"""albert/stereo_ball.py on synthetic infrared pairs: a ball rendered at known 3D points through the Gemini's CAD pose, with
noise, shading, a bright distractor on the same row, and the paddle as a darker disc. python tests/test_stereo_ball.py"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from albert.ball_camera import CameraModel  # noqa: E402
from albert.stereo_ball import BALL_R, detect_stereo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = 0.05042


class Frame:
    def __init__(self, L, R):
        self.L, self.R = L, R


def render(cam, P_cam, rng, contrast=60.0, distractor=True, blur_px=0.0):
    lens = cam.lens
    W, H = cam.w, cam.h
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    imgs = []
    for dx in (0.0, -B):  # left camera, then right (at +B along x: the point is at x - B in its frame)
        X, Y, Z = P_cam[0] + dx, P_cam[1], P_cam[2]
        u, v = lens["fx"] * X / Z + lens["cx"], lens["fy"] * Y / Z + lens["cy"]
        r = lens["fx"] * BALL_R / Z
        bg = 20 + 10 * xs / W + rng.normal(0, 2.0, (H, W))  # shading + sensor noise
        pad = np.hypot(xs - u, ys - (v + 1.2 * r)) < 4 * r  # the paddle under the ball: darker
        bg[pad] -= 8
        d = np.hypot(xs - u - 0.5 * blur_px * np.sign(blur_px), ys - v) - r
        ball = np.clip(0.5 - d, 0, 1)  # anti-aliased edge
        img = bg + contrast * ball
        if distractor:  # a bright spot of the same size on the same row, 60 px to the left in both images
            dd = np.hypot(xs - (u - 60 - (0 if dx == 0 else 25)), ys - v) - r
            img += 50 * np.clip(0.5 - dd, 0, 1)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return Frame(*imgs)


def main():
    pose = json.loads((ROOT / "albert" / "camera_calibration_gemini.json").read_text())
    cam = CameraModel.from_json(pose)
    rng = np.random.default_rng(0)
    errs, misses, ts = [], 0, []
    for _ in range(60):
        Z = rng.uniform(0.25, 0.6)
        P = np.array([rng.uniform(-0.25, 0.25) * Z, rng.uniform(-0.2, 0.2) * Z, Z])
        fr = render(cam, P, rng, distractor=rng.random() < 0.5)
        r_px = cam.lens["fx"] * BALL_R / Z
        u = cam.lens["fx"] * P[0] / Z + cam.lens["cx"]; v = cam.lens["fy"] * P[1] / Z + cam.lens["cy"]
        roi = (u - 120, v - 120, u + 120, v + 120)
        t0 = time.perf_counter()
        out = detect_stereo(fr, cam, B, roi, r_px=r_px, expect=(u + rng.normal(0, 5), v + rng.normal(0, 5)), gate_px=4 * r_px)
        ts.append(time.perf_counter() - t0)
        if out is None:
            misses += 1
            continue
        errs.append(out["p_cam"] - P)
    E = np.abs(np.array(errs)) * 1000
    print(f"{len(errs)} found, {misses} missed; |error| mm median x {np.median(E[:, 0]):.1f} y {np.median(E[:, 1]):.1f} "
          f"z(depth) {np.median(E[:, 2]):.1f}, max {E.max():.1f}; {1e3 * np.median(ts):.1f} ms per pair (this machine)")
    assert misses <= 2 and np.median(E[:, 2]) < 4.0 and E.max() < 25.0
    sheet(cam, rng)


def sheet(cam, rng):
    """The calibration case: the ball on a white sheet as bright as itself in infrared, the lower half of the ball shaded.
    Searched in |frame - empty paddle| (bg=), as calibrate_camera --gemini does."""
    errs, misses = [], 0
    ys, xs = np.mgrid[0:cam.h, 0:cam.w].astype(np.float32)
    for _ in range(30):
        Z = rng.uniform(0.3, 0.5)
        P = np.array([rng.uniform(-0.1, 0.1) * Z, rng.uniform(0.0, 0.2) * Z, Z])
        r_px = cam.lens["fx"] * BALL_R / Z
        empty, full = [], []
        for dx in (0.0, -B):
            u = cam.lens["fx"] * (P[0] + dx) / Z + cam.lens["cx"]; v = cam.lens["fy"] * P[1] / Z + cam.lens["cy"]
            base = 15 + rng.normal(0, 1.5, (cam.h, cam.w))
            paper = np.hypot(xs - u, ys - v) < 5 * r_px
            img0 = base + 45 * paper
            d = np.hypot(xs - u, ys - v) - r_px
            ball = np.clip(0.5 - d, 0, 1)
            shade = np.clip(0.5 + 0.5 * (ys - v) / r_px, 0, 1)  # 60 on top (= the sheet), down to 30 at the bottom
            img1 = img0 * (1 - ball) + ball * (15 + 45 - 30 * shade + rng.normal(0, 1.5, img0.shape))
            empty.append(np.clip(img0 + rng.normal(0, 1.0, img0.shape), 0, 255).astype(np.float32))
            full.append(np.clip(img1, 0, 255).astype(np.uint8))
        u = cam.lens["fx"] * P[0] / Z + cam.lens["cx"]; v = cam.lens["fy"] * P[1] / Z + cam.lens["cy"]
        out = detect_stereo(Frame(*full), cam, B, (u - 150, v - 150, u + 150, v + 150), r_px=r_px, bg=tuple(empty))
        if out is None:
            misses += 1
        else:
            errs.append(np.abs(out["p_cam"] - P) * 1000)
    E = np.array(errs)
    print(f"ball on the white sheet (empty-paddle subtraction): {len(errs)} found, {misses} missed; depth error median "
          f"{np.median(E[:, 2]):.1f} mm, max {E[:, 2].max():.1f}")
    assert misses <= 2 and np.median(E[:, 2]) < 8.0


if __name__ == "__main__":
    main()
