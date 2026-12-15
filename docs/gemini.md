# Gemini 335 stereo camera

An Orbbec Gemini 335 sits in Albert's brow, in the printed part `ASV1_700_04C_G335` (asimov-1, branch
`claude/gemini335-mount-ce4318`). It goes on a USB 3 port of the Pi 5 and replaces the head camera for the ball.

## Why

On Albert, the head camera loses the bouncing ball: it is a 30 fps rolling-shutter camera, it misses the ball in the air
20–50 % of the time, and it gets distance from the ball's apparent size, off by about 4 cm along the line of sight. Fed a
model of that camera, the sim reproduces Albert's ~1 s catches; with perfect detections it keeps the ball ~10 s
(`docs/bounce.md`).

The Gemini fixes both problems:
- **Clean detections:** a global shutter, 90 fps, 1 ms exposure.
- **Distance from two views:** at 0.45 m, about 3–4 mm.

## What runs

| | |
|---|---|
| `albert/gemini_camera.py` | Both infrared images, 640×480 Y8 at 90 fps, dot projector off, manual exposure. Each pair is stamped with its exposure time on the robot's clock. `python -m albert.gemini_camera` checks the camera; `--ball` prints the distance of a ball held in front of it. |
| `albert/stereo_ball.py` | Finds the ball in the left image: a bright, round blob of the expected size. It then finds the same ball on the same rows of the right image, checks that the depth agrees with the ball's size, and triangulates. The covariance is anisotropic, larger along the line of sight. The image work (blob search, re-centring, the disc search) runs in Rust (`rust/ball_detect/src/stereo.rs`, the same results: `tests/test_stereo_ball_rs.py`) when the library is built, else in Python (`STEREO_BALL_PY=1` forces it). |
| `albert/calibrate_camera.py --gemini` | The left camera's pose in the head, from the ball on the 9 blade spots (the lens comes from the camera). The ball is found as a bright disc against the ring around it (`detect_disc`), which tolerates fingers still on it; the white spot sheet is as bright as the ball in infrared, so the blob search alone failed. Missed spots go to `logs/calib_gemini_miss_*.npz`. It prints the stereo 3D error against the arm model and writes `albert/camera_calibration_gemini.json`. |
| `albert/run_policy.py --gemini` | Balancing and bouncing with the Gemini. The camera's optical axis is aimed at the blade, and the ball's 3D position (`z3`) comes from stereo. On the blade, (u, w) still comes from the left ray and the blade plane. Records the left image at 90 fps. |

`albert/camera_calibration_gemini.json` starts as the CAD pose of the mount: left infrared camera at (0.124, 0.025,
0.061) m in the head frame, pitched 25° down. That is enough to aim the head, but calibrate before relying on it.

## Measured on Albert (2026-12-14, camera on the bench, head not aimed)

- **Camera:** firmware 1.4.60 on USB 3.2. The SDK runs on its V4L2 backend, so it needs no udev rules or root.
- **Optics:** f = 375.8 px at 640×480, centre (318.8, 240.5), no distortion. The pair is rectified, baseline 50.42 mm.
- **Timing:** 89.9 fps with no gaps; both images carry the same stamp; about 8 ms from exposure to Python.
- **Detector on the Pi:**

  | Search region | Python | Rust |
  |---|---|---|
  | Around the blade | 1.3 ms | |
  | Air column above the blade (320×480) | 5.0–6.7 ms | 2.4 ms |
  | Whole image | 9.3–14.8 ms | 5.1 ms |
  | Calibration disc search (pair) | 17.6 ms | 5.8 ms |

  The budget is 11 ms per pair.
- **Light:** the room's LED light gives a mean grey level of 7 of 255 at 1 ms, because LEDs emit almost no infrared. Use a
  halogen lamp or an infrared lamp on the paddle, or a longer exposure and more gain.

## Order on Albert

Build the Rust library for the Pi first (`rust/ball_detect/build_pi.sh`, needs zig: `ZIG_PY=<a python with ziglang>`);
`onboard.sh` copies it.

```bash
albert/onboard.sh albert.gemini_camera --ball --seconds 20          # hold the ball ~40 cm in front of the brow
albert/onboard.sh albert.calibrate_camera --supported --gemini      # gantry, rope taut: 12 arm poses, ball on the blade's centre
albert/onboard.sh albert.run_policy --supported --gantry --controller mpc --gemini --duration 60 --log logs/G1.csv
```

The calibration (albert/gemini_poses.py, after reBot B601) replaced the 9 stencil spots, which kept the arm still: the image
hardly fixed the camera's tilt and the stereo depth was never checked over a range (GB1, 2026-12-15: a resting ball read
+17 mm above the blade). The arm moves the levelled blade +-4 cm around home; one fit solves the camera pose, the stereo's disparity offset (stored as
`lens.disp_offset`, applied by `stereo_ball.triangulate`) and where the ball sat at each pose. On Albert
(2026-12-15): the resting ball within 3 mm of the blade at all 12 poses, reprojection 0.1 px. Synthetic test
(`python -m albert.gemini_poses --selftest`, ball within 3 mm of the centre): heights within ~3 mm, position on the blade
within 2 mm. Redo the fit offline: `python -m albert.gemini_poses --refit albert/calibration_poses_gemini_<date>.json`.

## Setting up a new Pi

`setup_pi.sh` installs `pyorbbecsdk2` with `--no-deps`. Its dependencies are only for its examples, and the
`opencv-python` it pulls in needs `libGL`, which the Pi lacks. A plain `pip install pyorbbecsdk2` left `cv2` broken there
on 2026-12-14.
