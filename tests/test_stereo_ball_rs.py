"""rust/ball_detect's stereo functions (src/stereo.rs) against albert/stereo_ball.py's Python: the same blobs and disc peaks on
synthetic infrared pairs (tests/test_stereo_ball.render) and on the recorded calibration frames, and their speed.
    cargo build --release --manifest-path rust/ball_detect/Cargo.toml && .venv/bin/python tests/test_stereo_ball_rs.py"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import albert.stereo_ball as sb  # noqa: E402
from albert.ball_camera import CameraModel  # noqa: E402
from test_stereo_ball import B, render  # noqa: E402


def same(a, b, tol=1e-3):
    return len(a) == len(b) and (not a or np.abs(np.array(a) - np.array(b)).max() < tol)


def main():
    assert sb.RUST, "build rust/ball_detect first (cargo build --release)"
    cam = CameraModel.from_json(json.loads((ROOT / "albert" / "camera_calibration_gemini.json").read_text()))
    rng = np.random.default_rng(3)
    bad, n, t_rs, t_py = 0, 0, [], []
    for _ in range(40):
        Z = rng.uniform(0.25, 0.6)
        P = np.array([rng.uniform(-0.25, 0.25) * Z, rng.uniform(-0.2, 0.2) * Z, Z])
        fr = render(cam, P, rng, distractor=rng.random() < 0.5)
        r_px = cam.lens["fx"] * sb.BALL_R / Z
        u = cam.lens["fx"] * P[0] / Z + cam.lens["cx"]; v = cam.lens["fy"] * P[1] / Z + cam.lens["cy"]
        for img in (fr.L, fr.R, 255 - fr.L):
            for roi, rp, pol in (((u - 120, v - 120, u + 120, v + 120), r_px, 1), (None, None, 1), ((0, 0, 320, 480), r_px, -1)):
                t0 = time.perf_counter(); a = sb.blobs(img, roi, rp, pol); t1 = time.perf_counter()
                b = sb._blobs_py(img, roi, rp, pol); t2 = time.perf_counter()
                t_rs.append(t1 - t0); t_py.append(t2 - t1)
                n += 1; bad += not same(a, b)
            d1, d2 = sb.disc_peaks(img, (u - 120, v - 120, u + 120, v + 120), r_px), sb._disc_peaks_py(img, (u - 120, v - 120, u + 120, v + 120), r_px)
            n += 1; bad += not same(d1, d2)
    for fn in sorted(glob.glob(str(ROOT / "logs/onboard/calib_gemini_miss_*.npz"))):
        d = np.load(fn)
        for img in (d["L"], d["R"]):
            n += 2
            bad += not same(sb.disc_peaks(img, d["roi"], float(d["r_px"])), sb._disc_peaks_py(img, d["roi"], float(d["r_px"])))
            bad += not same(sb.blobs(img, d["roi"], float(d["r_px"])), sb._blobs_py(img, d["roi"], float(d["r_px"])))
    print(f"{n - bad} of {n} calls give the same result; blobs {1e3 * np.median(t_rs):.2f} ms in Rust vs "
          f"{1e3 * np.median(t_py):.2f} ms in Python (median, this machine)")
    assert bad <= n // 50


if __name__ == "__main__":
    main()
