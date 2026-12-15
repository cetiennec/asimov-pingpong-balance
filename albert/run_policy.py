"""Run the trained paddle policy on Albert (or on the simulated Albert with --sim).

    python -m albert.run_policy --supported                       # Albert, hanging from its gantry
    python -m albert.run_policy --sim --video videos/albert_sim.mp4 # the whole pipeline in simulation

Loop at 50 Hz: robot state (joints, IMU) + head-camera ball estimate -> the same 40-value observation as in training ->
policy -> right-arm targets (+0.03 rad x action per step) -> robot.trajectory(). Every other joint holds the pose it had when
the script started (STAND), the neck looks at the paddle. Gains: the ones the policy was trained with (common.KP / KD).

What this cannot do on the real robot (menlo-sdk 2026-11): trajectory() switches the walking policy off for every joint, so
Albert balances the ball standing on its gantry, with perturbations (push the paddle, flick the ball, shake the gantry), but
not while walking: that needs an SDK mode where the walking policy keeps the legs and the arm takes external targets.

Stops when the ball is lost (no detection for 0.5 s, or off the blade), after --duration, or on Ctrl+C. Then the arm goes back
to its starting pose and Albert is handed to Menlo's balance controller (balance()), never left to DAMP.

Bounce mode (--bounce LO HI, gantry only, docs/bounce.md): DROP the ball onto the paddle centre from ~5 cm (the policy cannot
launch a ball at rest: in sim the 11-22 arm brakes slower than gravity); once the 3D predictor tracks it bouncing over the
blade, the bounce policy (43 inputs, outputs/albert_bounce_v2) keeps it bouncing to a target apex drawn in [LO, HI] m per
catch. A ball that comes to rest for 1 s ends the catch (drop it again). The
detector also searches the column above the blade (a ball in the air has the room behind it, not the red rubber); each
detection becomes a 3D ball centre (pixel centre -> ray, apparent radius -> distance, the radius scale calibrated while the
ball rests on the blade) for the 3D predictor (estimator.BallKF3D), which knows the paddle's hits from the arm's joint
velocities. Same safety as balancing.

    python -m albert.run_policy --sim --bounce 0.03 0.03 --duration 60 --hand     # simulated Albert, bouncing blade
    python -m tools.mock_real --bounce -- albert.run_policy --supported --gantry --bounce 0.03 0.03 --duration 30
    python -m albert.run_policy --supported --gantry --bounce 0.025 0.03            # Albert, hanging from its gantry
"""
from __future__ import annotations

import os as _os

# one maths thread: on Albert's Pi (4 cores, one taken by Asimov Edge) thread pools fight the detector and the video decoding
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import os
import bisect
import csv
import json
import sys
import threading
import time

import numpy as np

from albert.ball_camera import CameraModel, air_roi, ball_3d, ball_on_blade_cov, blade_roi, debug_image, detect, detect_roi, refine_ball
from albert.common import TAUGHT_GRAVITY, TiltGuard, lean_deg, level_dq, look_at  # noqa: F401
from albert.common import (graceful_signals, CENTRED_STANCE, STALL_S, allow_link_hiccups, state_age, unique_log, to_balance, take_joints, hand_back, BalanceOnExit, safe_pose, FLAT_HOME_FW, HOME, TiltGuard, ACTION_SCALE, ARM_IDX, ARM_SIGN, CAMERA_LATENCY_S, KD, KP, NECK_PITCH, NECK_PITCH_IDX, NECK_YAW, NECK_YAW_IDX,
                           PERIOD, WAIST_IDX, BounceObsBuilder, Kinematics, ObsBuilder, fw_to_mjcf, load_calibration, mjcf_to_fw,
                           uses_paddle_acc, uses_plan_obs, uses_unc_obs)
from asimov_pp.model import ARM_JOINTS, BLADE_HT, BLADE_R, BALL_R
from asimov_pp.ppo import load_policy

LOST_AFTER_S = 0.5
FREEZE_S = 0.06    # a control step this much later than planned: the loop froze (once a run, 120-210 ms, 2026-12-15)
REACQ_S = 0.4      # after a freeze: this long to restart the predictor from fresh detections before the ball counts as lost
BOUNCE_CKPTS = ("outputs/albert_bounce_v2/best.pt", "outputs/albert_bounce/best.pt")  # the first that exists
REST_FRAMES = 6  # bounce mode: the radius scale is measured on a ball seen at the same pixel (< 2 px) for this many frames
AIR_HEIGHT = 0.25  # bounce mode: the detector searches up to this far above the blade (m)


def _tilt_file(a):
    from pathlib import Path
    return Path(__file__).resolve().parent / ("tilt_correction_sim.json" if a.sim else "tilt_correction.json")


def load_tilt_correction(a):
    """--tilt-adapt: the correction the last run left (unit g, blade u and w), or zeros (--tilt-adapt-init zero, or none saved)."""
    f = _tilt_file(a)
    if a.tilt_adapt_init == "zero" or not f.exists():
        print("tilt correction: starts at zero")
        return np.zeros(2)
    j = json.loads(f.read_text())
    g = np.clip(np.array(j["g_corr"], float), -a.tilt_adapt_max, a.tilt_adapt_max)
    print(f"tilt correction: starts at u {np.degrees(g[0]):+.2f}, w {np.degrees(g[1]):+.2f} deg ({f.name}, {j.get('updated', '?')}, "
          f"{j.get('run', '?')}; --tilt-adapt-init zero after moving the paddle)")
    return g


def save_tilt_correction(a, g):
    import datetime
    _tilt_file(a).write_text(json.dumps(dict(g_corr=[float(g[0]), float(g[1])], deg=[float(np.degrees(g[0])), float(np.degrees(g[1]))],
                                            updated=datetime.datetime.now().isoformat(timespec="seconds"), run=a.log), indent=1))


def bounce_stats(h, period=PERIOD):
    """From a ball-height series (m above the blade, one value per control step): the apexes (local maxima above 1 cm)."""
    h = np.asarray(h, float)
    if len(h) < 3:
        return np.array([])
    k = np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > 0.01)) + 1
    return h[k]


def guard(state):
    if getattr(state, "faulted", False):
        sys.exit("Albert reports a fault: not moving.")
    hot = [j.name for j in state.joints if j.temp is not None and j.temp >= 70]
    if hot:
        sys.exit(f"hot actuators ({', '.join(hot)}): let them cool first")
    if getattr(state, "battery", None) is not None and state.battery.soc_percent < 20:
        sys.exit("battery below 20 %")


def main():
    graceful_signals()
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None,
                   help="policy (default: outputs/albert_v3_final/best.pt; with --bounce: outputs/albert_bounce_v2/best.pt)")
    p.add_argument("--no-refine", dest="refine", action="store_false",
                   help="bounce mode: keep the 1/4-resolution blob's centre and radius (default: refined on the ball's silhouette "
                        "at full resolution, ball_camera.refine_ball; sim: 3D detection error 25-45 -> 2-5 mm)")
    p.add_argument("--rust-detector", action="store_true",
                   help="the ball detector's core and refine_ball in Rust (albert/ball_detect_rs.py; build rust/ball_detect first): "
                        "same detections, ~6x faster on the Mac")
    p.add_argument("--no-hint-history", dest="hint_history", action="store_false",
                   help="bounce mode: the in-air search's hint from the predictor's ball now taken back in free flight (the old way) "
                        "instead of the predictor's history at the frame's capture time")
    p.add_argument("--ball-crops", default=None, metavar="DIR",
                   help="bounce mode: save a full-resolution PNG crop around the ball (or where the predictor expects it) for each "
                        "frame, named <capture time>_<x0>_<y0>_<blade|air|miss>.png, to check the detector offline (the camera "
                        "recording is halved and compressed)")
    p.add_argument("--ball-crops-max", type=int, default=3000)
    p.add_argument("--det-noise", type=float, nargs=2, default=(8.0, 1.2), metavar=("CENTRE", "RADIUS"),
                   help="bounce mode: the detection's pixel noise (std, px) the 3D predictor is told. Default 8 px for the centre, "
                        "3x the training's 2.6: the predictor then leans on its flight / impact model across frames, and the "
                        "camera calibration's few-mm bias (varying with the arm's pose) no longer gets good frames gated out "
                        "(sim, whole pipeline, 3 cm target: 2.6 px 1.4-2.1 s per drop, 4 px 2.3 s, 6 px 11 s, 8-10 px the whole "
                        "90 s session)")
    p.add_argument("--recover", type=float, default=0.0, metavar="S",
                   help="bounce mode: when the predictor loses the ball (reset after rejections, or unseen for 0.5 s) but last had it "
                        "over the blade, hold the blade level and re-acquire it from the next detections for up to S s instead of "
                        "ending the catch (0: end it, the old way); a ball off the blade, below or too high still ends it")
    p.add_argument("--tilt-adapt", type=float, default=0.0, metavar="GAIN",
                   help="bounce mode: learn the paddle's flat error online from where the ball sits while bouncing (the slow mean of "
                   "the predictor's ball, unit g per s per blade radius) and add it to the policy's blade gravity, so the policy tilts "
                   "against it. Kept across catches. 0: off. 0.03 tried in sim (docs/bounce.md)")
    p.add_argument("--tilt-adapt-max", type=float, default=0.06, help="--tilt-adapt: bound of the correction (unit g; 0.06 = 3.4 deg)")
    p.add_argument("--tilt-adapt-init", choices=["saved", "zero"], default="saved",
                   help="--tilt-adapt: start from the correction the last run saved (albert/tilt_correction.json, or _sim.json with "
                   "--sim; written at each catch's end) or from zero (after moving the paddle in its holder)")
    p.add_argument("--kf3", nargs="*", default=[], metavar="NAME=VALUE",
                   help="bounce mode: the 3D ball predictor's parameters (asimov_pp.estimator.KF3_PARAMS) changed for this run, e.g. "
                   "restitution=0.75 gate=4.5 reset_after=5 (from replaying B9/B10 with tools/replay_bounce_kf.py: the real paddle "
                   "returns the ball lower than the sim's 0.87; a reset after 3 rejected frames ended 13 of B10's 14 catches)")
    p.add_argument("--bounce", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="bounce the ball instead of balancing it: target apex above the blade drawn in [LO, HI] m per catch "
                        "(start small: 0.025 0.03). Gantry only (--gantry) on Albert")
    p.add_argument("--arm-rest", action=argparse.BooleanOptionalAction, default=False,
                   help="--bounce: start a catch only after the ball rested within 5 cm of the centre (radius scale measured), "
                        "then on a falling ball (B4-B7 on Albert: a resting ball read 1-2.5 cm high, so it rarely armed; off by "
                        "default, B8: any drop)")
    p.add_argument("--controller", default="policy", choices=("policy", "mpc"),
                   help="policy: the PPO checkpoint (--ckpt); mpc: the model-predictive controller (albert/mpc.py), run on Albert since 2026-11-23")
    p.add_argument("--mpc", default="", help="--controller mpc: parameters, 'key=value,...' or a JSON file (albert/mpc.py MPCParams)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Albert")
    p.add_argument("--supported", action="store_true", help="confirms Albert hangs from its gantry")
    p.add_argument("--duration", type=float, default=120.0, help="whole session, s (several catches)")
    p.add_argument("--direct-camera", action="store_true", help="read the camera from /dev/video0 (albert.direct_camera), not "
                   "through Edge and LiveKit: needs Edge started with --no-camera; capture times from the kernel's per-frame stamp")
    p.add_argument("--direct-cam-offset", type=float, default=(json.loads((__import__("pathlib").Path(__file__).resolve().parent / "camera_latency_direct.json").read_text())["offset_s"] if (__import__("pathlib").Path(__file__).resolve().parent / "camera_latency_direct.json").exists() else 0.03),
                   help="--direct-camera: kernel stamp - what the frame shows, s (albert.measure_latency --direct-camera)")
    p.add_argument("--gemini", action="store_true", help="the Orbbec Gemini 335 in the brow instead of the head camera "
                   "(albert/gemini_camera.py): infrared stereo at 90 fps, the ball triangulated (albert/stereo_ball.py), "
                   "camera pose from albert/camera_calibration_gemini.json; aims the camera's optical axis at the blade")
    p.add_argument("--ir-exposure", type=int, default=1000, help="--gemini: infrared exposure, us")
    p.add_argument("--ir-gain", type=int, default=None, help="--gemini: infrared gain (default: as the camera is set)")
    p.add_argument("--ir-polarity", type=int, default=1, choices=(1, -1),
                   help="--gemini: the ball brighter (1) or darker (-1) than what is around it in the infrared image")
    p.add_argument("--cam-latency", type=float, default=CAMERA_LATENCY_S, help="camera capture -> reception, s (measure it)")
    p.add_argument("--edge-gains", action="store_true", help="let Asimov Edge use its own gain table instead of the training gains")
    p.add_argument("--log", default="logs/run.csv", help="run log; also <log>_frames.csv, <log>.jsonl (robot recording), <log>_detect.mp4")
    p.add_argument("--video", default=None, help="--sim only: write a video of the run (outside view + head camera)")
    p.add_argument("--seed", type=int, default=3, help="--sim only")
    p.add_argument("--place", type=float, nargs=2, default=(0.03, -0.02), help="--sim only: where the ball is put (u, w), m")
    p.add_argument("--level", action="store_true", help="while waiting, level the blade by IK (off: the policy was trained from the home pose)")
    p.add_argument("--debug-video", default=None, help="real robot: what the detector saw (frame | masks), <log>_detect.mp4 to keep it; default: only when the raw "
                   "camera is not recorded (--camera-video '')")
    p.add_argument("--camera-video", default=None, help="raw head-camera frames (halved, H.264) for the LeRobot dataset; default: "
                   "<log>_camera.mp4 (+ _camera.csv: frame times), '' to skip")
    p.add_argument("--lerobot", action=argparse.BooleanOptionalAction, default=None,
                   help="after the run, rebuild the local LeRobot dataset with the camera (face blur over every run: minutes). "
                        "Default off; later: python -c 'from tools.export_lerobot import export_after_run; export_after_run()'")
    p.add_argument("--truth-ball", action="store_true", help="--sim only, debugging: use the true ball position, not the camera")
    p.add_argument("--kick", type=float, default=0.0, help="--sim only: flick the ball every 3 s with this speed (m/s)")
    p.add_argument("--freestand", action="store_true", help="--sim only: Albert standing on the floor (no gantry), legs held by PD")
    p.add_argument("--stand-ankle", default="motor", choices=("motor", "joint"), help="--freestand: ankle gain model")
    p.add_argument("--stand-gain", type=float, default=1.0, help="--freestand: scale of every non-arm joint gain")
    p.add_argument("--floor-friction", type=float, default=1.0, help="--freestand")
    p.add_argument("--com-shift", type=float, nargs=2, default=(0.0, 0.0), help="--freestand: torso centre of mass error, m")
    p.add_argument("--stance", type=float, nargs=3, default=None, metavar=("HIP", "KNEE", "ANKLE"),
                   help="leg pitch angles held during the run (left leg, rad; right mirrored). Default: the centred stance. "
                        "Albert's own standing poses tip over under joint control (sim_freestand.py, 2026-11-20 near-fall)")
    p.add_argument("--aim-camera", action="store_true", help="aim the camera's calibrated optical axis at the blade (default: the "
                   "head's forward axis, as in the earlier sessions)")
    p.add_argument("--roi", action=argparse.BooleanOptionalAction, default=True,
                   help="search the ball only around where the arm model puts the blade (--no-roi: the whole frame)")
    p.add_argument("--action-filter", type=float, default=0.0, help="smooth the policy's actions: a = f * a_prev + (1 - f) * a_new "
                   "(0: off). The arm jiggled on Albert: actions changed 3x more step to step than in the sim (2026-11-22 G4)")
    p.add_argument("--start-frames", type=int, default=4, help="consecutive detections on the blade before balancing starts "
                   "(they must line up, slower than 0.25 m/s: a ball resting or rolling, not one still in the hand)")
    p.add_argument("--det-hints", action=argparse.BooleanOptionalAction, default=True,
                   help="tell the detector the ball's expected size (camera model) and where the predictor expects it "
                        "(--no-det-hints: the 2026-11-20 detector, largest ball-like blob)")
    p.add_argument("--level-start", action=argparse.BooleanOptionalAction, default=True,
                   help="level the blade for the body's actual lean before balancing (--no-level-start: the taught pose as is)")
    p.add_argument("--gantry", action="store_true", help="Albert stays hanging from the taut rope (no lowering prompt; tilt limits "
                   "for the gantry: +9 deg relative, 25 deg absolute)")
    p.add_argument("--yes", action="store_true", help="skip the stencil prompt (the rope prompts stay: run in a terminal)")
    p.add_argument("--hand", action="store_true", help="--sim only: put the ball back 2 s after each loss, off-centre and rolling")
    p.add_argument("--hand-speed", type=float, default=0.10, help="--hand: up to this speed (m/s)")
    a = p.parse_args()
    if a.rust_detector:
        import albert.ball_detect_rs as _rs
        _rs.install()
        globals()["refine_ball"] = _rs.refine_ball  # imported by name above (and this module may be __main__)
    if a.ckpt is None:
        a.ckpt = next((c for c in BOUNCE_CKPTS if _os.path.exists(c)), BOUNCE_CKPTS[-1]) if a.bounce else "outputs/albert_v3_final/best.pt"
    if a.bounce and not a.sim and not a.gantry:
        sys.exit("--bounce: on the gantry only for now (add --gantry, rope taut)")
    if a.bounce and a.freestand:
        sys.exit("--bounce: not with --freestand")
    if a.stance is None:  # always a known leg pose: Menlo's own varies (6 deg forward to 11 deg back on the gantry, 2026-11-20)
        a.stance = list(CENTRED_STANCE)
    if not a.sim:
        a.log = unique_log(a.log)  # never overwrite an earlier run
        allow_link_hiccups()
    if a.gemini:
        if a.sim:
            sys.exit("--gemini: on Albert only (the sim renders the old head camera)")
        a.aim_camera = True  # the Gemini looks 25 deg below the head's x axis
        if a.debug_video is None:
            a.debug_video = ""  # the colour masks do not apply to infrared images
    if a.camera_video is None:
        a.camera_video = a.log.replace(".csv", "_camera.mp4")
    if a.debug_video is None:  # the raw recording supersedes it (the masks can be redrawn from it offline): it cost the
        # detector thread ~5 ms per frame on the Pi (14.8 instead of 22 fps reached the detector, 2026-11-22 G1)
        a.debug_video = "" if a.camera_video else a.log.replace(".csv", "_detect.mp4")
    import os
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)

    if a.sim and a.freestand:
        from albert.sim_freestand import FreeStandAlbert
        robot = FreeStandAlbert(seed=a.seed, ankle=a.stand_ankle, gain_scale=a.stand_gain, floor_friction=a.floor_friction,
                                com_shift=a.com_shift, stance=a.stance)
    elif a.sim:
        from albert.sim_robot import SimAlbert
        robot = SimAlbert(seed=a.seed, bounce=bool(a.bounce))
    else:
        if not a.supported:
            sys.exit("Hang Albert from its gantry (for --stance: rope attached, slack once in the stance), then run again with "
                     "--supported. Joint control turns its balancing off.")
        from menlo.asimov import Robot
        robot = Robot().connect("udp" if a.direct_camera or a.gemini else "hybrid")  # --direct-camera: Edge publishes no camera
    calib = load_calibration(sim=a.sim)
    if a.gemini:  # the left infrared camera's pose in the head and its lens; the ball colour stays the head camera's (unused)
        from albert.gemini_camera import CALIB_FILE_GEMINI
        calib = dict(json.loads(CALIB_FILE_GEMINI.read_text()), ball=calib["ball"])
        print(f"camera: Gemini 335 infrared stereo ({calib.get('source', 'calibrated')})", flush=True)
    if a.sim and a.freestand:  # the camera this sim renders, exactly (the sim calibration was fitted with the head elsewhere)
        calib = robot.exact_calibration(calib)
    elif a.sim and _os.environ.get("SIM_EXACT_CAM", "") not in ("", "0"):  # diagnostics: the rendered camera, not its calibration
        from albert.sim_robot import SIM_CAMERA_FILE
        calib = dict(calib, **{k: v for k, v in json.loads(SIM_CAMERA_FILE.read_text()).items() if k in ("width", "height", "params")})
    if a.sim and getattr(robot, "cam_size", None) and robot.cam_size[0] != calib["width"]:  # the sim renders bigger (bounce)
        k_ = robot.cam_size[0] / calib["width"]
        calib = dict(calib, width=robot.cam_size[0], height=robot.cam_size[1], params=list(calib["params"][:6]) + [calib["params"][6] * k_])
    cam = CameraModel.from_json(calib)
    ball = calib["ball"]  # the colour thresholds the camera was calibrated with
    kin, kin_cam = Kinematics(), Kinematics()
    if a.controller == "mpc" and a.bounce:
        raise SystemExit("--controller mpc balances only (the bouncing MPC runs in the sim env: tools/eval_bounce.py)")
    if a.controller == "mpc":
        from albert.mpc import MPCController
        policy = MPCController(a.mpc or None)
        print("controller: MPC", a.mpc or "(defaults)")
    else:
        policy = load_policy(a.ckpt)
    if a.bounce:
        obs_b = BounceObsBuilder(kin, target=a.bounce[0], plan=uses_plan_obs(a.ckpt), unc=uses_unc_obs(a.ckpt),
                                 kf_params={k: float(v) for k, v in (kv.split("=") for kv in a.kf3)})
        if a.kf3:
            print(f"ball predictor: {' '.join(a.kf3)}")
        if a.tilt_adapt:
            obs_b.g_corr = load_tilt_correction(a)
        print(f"BOUNCE mode: {a.ckpt}, target apex {100 * a.bounce[0]:.1f}-{100 * a.bounce[1]:.1f} cm")
    else:
        paddle_acc = a.controller == "mpc" or uses_paddle_acc(a.ckpt)  # the predictor the controller was made with
        obs_b = ObsBuilder(kin, paddle_acc=paddle_acc)
        print("ball predictor:", "tilt + paddle acceleration (KF_PARAMS_ACC)" if paddle_acc else "tilt only (KF_PARAMS)")
    gains = {} if a.edge_gains else dict(kp=KP, kd=KD)
    q_lo = np.array([kin.m.jnt_range[kin.m.joint(j).id][0] for j in ARM_JOINTS]) * 0.97
    q_hi = np.array([kin.m.jnt_range[kin.m.joint(j).id][1] for j in ARM_JOINTS]) * 0.97
    frames, rows = [], []

    frame_rows, saved = [], []

    def save_logs():
        """The run log and the per-frame log (once)."""
        if saved:
            return
        saved.append(True)
        hdr = (["t", "balancing", "ball_u", "ball_w"] + [f"q_{j}" for j in ARM_JOINTS] + [f"a{i}" for i in range(5)]
               + ["t_state", "g_u", "g_w"] + (["ball_h", "ball_vh", "target"] + (["true_h"] if a.sim else []) + ["corr_u", "corr_w"] if a.bounce else [])
               + (["true_u", "true_w"] if a.sim else []))
        with open(a.log.replace(".csv", "_frames.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([["t", "t_capture", "det_u", "det_w", "mode", "accepted", "kf_u", "kf_w", "kf_vu", "kf_vw",
                                       "bias_u", "bias_w", "g_u", "g_w"] + (["det_x", "det_y", "det_z", "det_r_px", "det_air", "r_scale", "hint_px_x", "hint_px_y", "kf_h"]
                                          + (["true_h", "true_px_x", "true_px_y"] if a.sim else []) if a.bounce else [])
                                      + (["true_u", "true_w"] if a.sim else [])
                                      + (["cap_true_x", "cap_true_y", "cap_true_z", "cap_true_px_x", "cap_true_px_y", "cap_true_r_px",
                                          "cap_true_dist", "cap_det_x", "cap_det_y", "cap_det_z", "cap_px_x", "cap_px_y", "cap_r_px_raw"]
                                         if a.sim and a.bounce else [])] + frame_rows)
        det_timing = getattr(save_logs, "det_timing", None)
        if det_timing:  # sequence (gaps: frames the detector skipped), edge capture stamp (ns), received (decoded+converted, SDK
            # clock), the frame's age when the detector picked it up and when done (s), wall clock at the end (ns, vs the edge stamp)
            with open(a.log.replace(".csv", "_timing.csv"), "w", newline="") as fh:
                csv.writer(fh).writerows([["seq", "edge_ns", "received", "age_picked", "age_detected", "wall_ns"]] + det_timing)
        with open(a.log, "w", newline="") as fh:
            csv.writer(fh).writerows([hdr] + rows)
        print("log:", a.log, flush=True)

    try:
        _session(a, robot, calib, cam, ball, policy, kin, kin_cam, obs_b, gains, q_lo, q_hi, frames, rows, frame_rows, save_logs)
    finally:
        save_logs()
        from albert.frame_recorder import close_all
        close_all()
    if a.lerobot:
        from tools.export_lerobot import export_after_run
        export_after_run(os.path.dirname(os.path.abspath(a.log)))  # Albert is with Menlo's balance controller by now



def _session(a, robot, calib, cam, ball, policy, kin, kin_cam, obs_b, gains, q_lo, q_hi, frames, rows, frame_rows, save_logs):
    dbg = []
    with robot, (robot.record(a.log.replace(".csv", ".jsonl")) if not a.sim else robot.record(None)), BalanceOnExit(robot):
        s = robot.get_state(); guard(s)
        if not (a.stance and getattr(s.mode, "name", "") in ("MOVE", "STAND")):
            take_joints(robot)
        start = safe_pose(robot.get_state().joint_pos)
        hold = start.copy()
        # the policy's home (with the taught offsets), levelled below for the actual lean; --no-level-start: the taught flat pose
        hold[ARM_IDX] = FLAT_HOME_FW if (FLAT_HOME_FW is not None and not a.sim and not a.level_start) else mjcf_to_fw(HOME)
        if a.stance:
            from albert.sim_freestand import stance_fw
            hold[:12] = stance_fw(*a.stance, base=start)[:12]
        st0 = robot.get_state()
        real_quat = st0.quat is not None and (not a.sim or a.freestand)
        from scipy.spatial.transform import Rotation
        optical_axis = Rotation.from_rotvec(np.array(calib["params"][:3])).as_matrix()[:, 2]  # the camera's, in the head
        hold[NECK_YAW_IDX], hold[NECK_PITCH_IDX] = look_at(Kinematics(), fw_to_mjcf(hold[ARM_IDX]), waist=hold[WAIST_IDX],
                                                           base_quat=(st0.quat if real_quat else (1, 0, 0, 0)),
                                                           axis_in_head=optical_axis if a.aim_camera else (1.0, 0.0, 0.0))
        early_guard = None
        if a.stance and not a.sim:  # free-standing: take over only while the rope carries part of the weight (stand_test.py)
            input("FREE-STANDING: rope TAUT (carrying part of the weight), E-Stop in hand. Enter: legs to the stance (3 s) ")
        print("arm to the home pose, head aimed at the paddle and then fixed (3 s)" + (", legs to the stance" if a.stance else ""))
        robot.set_joints(hold, duration=3.0, wait=False, **(gains if a.stance else {}))  # held in the background until the loop
        time.sleep(3.2)
        if a.stance and not a.sim:
            # from here on a lean trips straight to Menlo's balance controller; nothing is sent to the joints after a trip.
            # On the gantry (--gantry) Albert hangs from the taut rope and leans up to ~17 deg: only the relative limit applies.
            early_guard = TiltGuard(robot, on_trip=lambda: to_balance(robot), max_extra=9.0 if a.gantry else 6.0,
                                    max_abs=25.0 if a.gantry else 16.0).__enter__()
            if not a.gantry:
                input("Lower the gantry SLOWLY until the rope is slack, then Enter ")
                print(f"rope slack: lean {lean_deg(robot.get_state()):.1f} deg (sim: 8.9)")
        if real_quat and a.level_start:  # level the blade for the body's actual lean (stance, rope): the ball must not roll at once
            kin_lv = Kinematics()
            for _ in range(4):
                stq = robot.get_state()
                q_now = fw_to_mjcf(np.array(stq.joint_pos)[ARM_IDX])
                dq, tilt = level_dq(kin_lv, q_now, stq.quat, stq.joint_pos[WAIST_IDX])
                hold[ARM_IDX] = mjcf_to_fw(np.asarray(fw_to_mjcf(hold[ARM_IDX])) + dq)
                robot.set_joints(hold, duration=0.8, wait=False, **(gains if a.stance else {})); time.sleep(1.1)
            stq = robot.get_state()
            _, tilt = level_dq(kin_lv, fw_to_mjcf(np.array(stq.joint_pos)[ARM_IDX]), stq.quat, stq.joint_pos[WAIST_IDX])
            print(f"blade levelled for a lean of {lean_deg(stq):.1f} deg: {tilt:.1f} deg left; arm moved "
                  f"{np.abs(fw_to_mjcf(hold[ARM_IDX]) - HOME).max():.2f} rad from home at most")
        if real_quat:  # aim the head again with the body as it now stands / hangs (the lean changes with the stance and the rope)
            stq = robot.get_state()
            hold[NECK_YAW_IDX], hold[NECK_PITCH_IDX] = look_at(Kinematics(), fw_to_mjcf(hold[ARM_IDX]), waist=hold[WAIST_IDX],
                                                               base_quat=stq.quat,
                                                               axis_in_head=optical_axis if a.aim_camera else (1.0, 0.0, 0.0))
            robot.set_joints(hold, duration=0.8, wait=False, **(gains if a.stance else {}))
            time.sleep(1.0)
            print(f"head re-aimed for a lean of {lean_deg(stq):.1f} deg: neck yaw {hold[NECK_YAW_IDX]:+.2f}, pitch {hold[NECK_PITCH_IDX]:+.2f}")

        hist_t, hist_s = [], []  # recent joint states, to pair each frame with the arm pose at its capture time
        det_lock = threading.Lock()

        def get_state():
            st = robot.get_state()
            with det_lock:
                hist_t.append(st.received_at); hist_s.append(st)
                if len(hist_t) > 100:
                    del hist_t[:50], hist_s[:50]
            return st

        dbg = []
        from albert.frame_recorder import FrameRecorder
        rec = (FrameRecorder(a.camera_video, fps=90 if a.gemini else 22, max_queue=180 if a.gemini else 44)
               if a.camera_video else None)  # --gemini: the left infrared image, every frame
        det_out = {"uw": None, "R": None, "t_cap": None, "frame": None, "seen": False}
        det_times = []
        det_timing = save_logs.det_timing = []  # robot: per detected frame, where the camera latency goes (<log>_timing.csv)
        det_stop = threading.Event()

        def detector():
            """Background: each new camera frame -> ball (u, w) on the blade. Never dies: an error is printed, the frame skipped."""
            n_err = 0
            while not det_stop.is_set():
                try:
                    _detector()
                except Exception as exc:  # noqa: BLE001 - a dead detector thread would leave the policy blind
                    n_err += 1
                    if n_err <= 3:
                        print(f"  detector error ({exc!r}); continuing", flush=True)
                    time.sleep(0.01)

        cam_src = robot.camera
        if a.direct_camera and not a.sim:
            from albert.direct_camera import DirectCamera
            cam_src = DirectCamera()
            print(f"camera: /dev/video0 directly ({cam_src.fps:g} fps), capture time = kernel stamp - {1000 * a.direct_cam_offset:.0f} ms", flush=True)
        elif a.gemini:
            from albert.gemini_camera import GeminiCamera
            cam_src = GeminiCamera(a.ir_exposure, a.ir_gain)
            import atexit
            atexit.register(cam_src.close)
            print(f"camera: {cam_src.name} {cam_src.width}x{cam_src.height} @ {cam_src.fps} fps, exposure {cam_src.exposure_us} us, "
                  f"gain {cam_src.gain}, baseline {1000 * cam_src.baseline:.1f} mm; capture time = exposure", flush=True)

        from collections import deque
        det_q = deque(maxlen=8)  # every detection, so the control loop can feed all of them to the predictor (Gemini: 90 fps)
        n_extra = [0]

        def older_detections(after, before):
            """Detections captured strictly between two control steps' frames (the Gemini gives ~2 per 50 Hz step)."""
            if after is None:
                return []
            with det_lock:
                return [d for d in det_q if after < d[0] < before]

        def _detector():
            """Each new camera frame -> ball (u, w) on the blade, paired with the arm pose at its capture time."""
            last = None
            wait_new = getattr(cam_src, "wait_new", None)  # direct camera: woken by each new frame (else polled every 3 ms)
            while not det_stop.is_set():
                f = wait_new(last) if wait_new else cam_src.latest()
                if f is None or f.received_at == last:
                    if not wait_new:
                        time.sleep(0.003)
                    continue
                last = f.received_at
                age_pick = getattr(f, "age_s", np.nan)  # decoded and converted -> picked up by the detector
                t_cap = (f.captured_at - (0.0 if a.gemini else a.direct_cam_offset) if hasattr(f, "captured_at")
                         else f.received_at - a.cam_latency)
                with det_lock:
                    i = max(0, bisect.bisect_right(hist_t, t_cap) - 1)
                    st = hist_s[i] if hist_s else None
                if st is None:
                    continue
                q = np.array(st.joint_pos)
                kin_cam.update(fw_to_mjcf(q[ARM_IDX]), waist=q[WAIST_IDX], neck_yaw=q[NECK_YAW_IDX], neck_pitch=q[NECK_PITCH_IDX], base_quat=st.quat)
                img = f.to_numpy()
                time.sleep(0)  # let the 50 Hz control loop run between the heavy steps
                t_d = time.perf_counter()
                frame_t["t"] = t_cap
                res = find_ball_stereo(f) if a.gemini else find_ball(img, 4)
                det_times.append(time.perf_counter() - t_d)
                time.sleep(0)
                uw = res["uw"]
                with det_lock:
                    det_out.update(res, t_cap=t_cap, frame=f, seen=uw is not None or res["z3"] is not None)
                    det_q.append((t_cap, uw, res["R"], res.get("z3"), res.get("R3")))
                det_timing.append((getattr(f, "sequence", 0), getattr(f, "timestamp_ns", 0), f.received_at, age_pick, getattr(f, "age_s", np.nan), time.time_ns()))
                if rec:
                    rec.add(img, f.received_at, t_cap)
                if a.debug_video and len(dbg) < 22 * 300:  # keep what the detector saw (frame | masks), up to 5 min
                    dbg.append((debug_image(img, ball, step=4), uw, t_cap))

        fx = cam._intr(cam.p[6])[0]
        gem_baseline = calib.get("baseline_m", 0.0504)
        det_stats = {"coarse_blade": 0, "coarse_air": 0, "refine_failed": 0}  # bounce mode, for the end report
        n_crops = [0]
        if a.ball_crops:
            _os.makedirs(a.ball_crops, exist_ok=True)
        rest_px = []  # bounce mode, waiting: the last detections on the blade (t, x, y), to tell a ball at rest
        r_scale = []  # bounce mode: measured / expected apparent radius of the ball resting on the blade (lens, blob threshold)
        shared = {"mode": "wait"}  # the control loop's mode, for the detector thread
        last_px, frame_t = {"t": None, "px": None}, {"t": 0.0}  # bounce mode: the last detection's pixel and capture time

        def ball_world_at_capture():
            """Bounce mode: where the 3D predictor puts the ball at the capture time of the frame being detected (free flight
            back over the latency), or None."""
            try:
                x = obs_b.kf.state()
                past = obs_b.kf.state_at(frame_t["t"]) if a.hint_history else None
            except (TypeError, IndexError, ValueError):
                x, past = None, None
            if past is not None:  # the predictor's own history at the capture time (through the bounces)
                return past[0][:3]
            if x is None:
                return None
            L = a.cam_latency  # the ball now, taken back in free flight (wrong across a bounce: 40-200 px off, sim)
            return x[:3] - x[3:] * L + 0.5 * np.array([0.0, 0.0, -9.81]) * L * L

        def air_hints():
            """Bounce mode: the expected radius and pixel of the ball in the air (needed by the in-the-air search)."""
            P = ball_world_at_capture()
            if P is None:
                return {}
            px, z = cam.project(P, *kin_cam.head_pose())
            if not (z > 0.05 and np.all(np.isfinite(px))):
                return {}
            return dict(r_px=float(fx * BALL_R / z), expect=(float(px[0]), float(px[1])))

        def find_ball(img, step):
            """One frame (kin_cam at its capture pose) -> dict: uw, R (the ball on the blade, balancing's measurement); bounce
            mode: also z3, R3 (the ball centre in 3D and its covariance), det (x, y, radius px), air (found in the air)."""
            hp, hR = kin_cam.head_pose(); b_c, b_R = kin_cam.blade_frame()
            roi = blade_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, step=step) if a.roi else None
            det = detect_roi(img, ball, roi, step=step, **det_hints())
            uw, Rz = (None, None) if det is None else ball_on_blade_cov(cam, det[:2], hp, hR, b_c, b_R)
            out = dict(uw=uw, R=Rz, z3=None, R3=None, det=det, air=False)
            if not a.bounce:
                return out
            ah0 = air_hints()
            out["hint"] = ah0.get("expect", (np.nan, np.nan))
            aroi = air_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, AIR_HEIGHT, step=step) if a.roi else None
            if det is None:  # not on the rubber: in the air above the blade, near where the predictor expects it?
                ah = air_hints()
                if ah:
                    det = detect_roi(img, ball, aroi, step=step, on_blade=False, **ah)
                    if det is None and last_px["t"] is not None and frame_t["t"] - last_px["t"] < 0.15:
                        # or near the last detection (the predictor may be off after a hit): the ball moves < ~100 px a frame
                        det = detect_roi(img, ball, aroi, step=step, on_blade=False, r_px=ah["r_px"], expect=last_px["px"],
                                         gate_px=5.0 * ah["r_px"])
                    out.update(det=det, air=det is not None)
            elif not a.refine:  # the radius as the in-air search measures it: the on-blade one varies 0.7-0.9 x (the blade
                # mask clips the ball's shaded edge; sim 2026-11-22), the in-air one is steady (0.87-0.94 x): scaled below
                d2 = detect_roi(img, ball, aroi, step=step, on_blade=False, r_px=det[2], expect=det[:2], gate_px=max(det[2], 4.0))
                det = None if d2 is None else (det[0], det[1], d2[2])
                out["det"] = det
            if det is not None and a.refine:  # centre and radius from the ball's silhouette at full resolution (refine_ball)
                det_stats["coarse_air" if out["air"] else "coarse_blade"] += 1
                det = refine_ball(img, det, ball, r_hint=ah0.get("r_px"))
                det_stats["refine_failed"] += det is None
                out["det"] = det
            still = False
            if det is not None and shared["mode"] == "wait" and uw is not None and not out["air"]:
                rest_px.append((frame_t["t"], det[0], det[1])); del rest_px[:-REST_FRAMES]
                pp = np.array([r_[1:] for r_ in rest_px])
                still = (len(rest_px) == REST_FRAMES and rest_px[-1][0] - rest_px[0][0] < (REST_FRAMES - 1) / 12.0
                         and np.abs(pp - pp.mean(0)).max() < 2.0)  # not still bouncing after the drop: the same pixel for a while
            elif shared["mode"] == "wait":
                rest_px.clear()
            if still:
                # resting on the blade at a known distance: the radius scale (lens, threshold), as a distance ratio. Only once
                # the ball is still: a dropped ball bouncing on the blade made it 1.15-1.2 (sim), 5 cm off in 3D
                rest = b_c + b_R @ np.array([uw[0], uw[1], BLADE_HT + BALL_R])
                o, _ = cam.ray(det[:2], hp, hR)
                z_raw, _ = ball_3d(cam, det, hp, hR, *a.det_noise)
                r_scale.append(np.linalg.norm(rest - o) / np.linalg.norm(z_raw - o)); del r_scale[:-30]
            if a.ball_crops and n_crops[0] < a.ball_crops_max:  # full-resolution crops for checking the detector offline
                cxy = det[:2] if det is not None else ah0.get("expect")
                if cxy is not None:
                    from PIL import Image
                    R_ = int(3 * (det[2] if det is not None else ah0.get("r_px", 30)))
                    x_, y_ = int(cxy[0]), int(cxy[1])
                    im_ = np.asarray(img)[max(0, y_ - R_):y_ + R_, max(0, x_ - R_):x_ + R_]
                    if im_.size:
                        Image.fromarray(im_).save(_os.path.join(a.ball_crops, f"{frame_t['t']:.4f}_{max(0, x_ - R_)}_{max(0, y_ - R_)}"
                                                                f"_{'air' if out['air'] else 'blade' if det is not None else 'miss'}.png"))
                        n_crops[0] += 1
            if det is not None:
                last_px.update(t=frame_t["t"], px=(det[0], det[1]))
                sc = float(np.median(r_scale)) if len(r_scale) >= 5 else 1.0
                out["z3"], out["R3"] = ball_3d(cam, (det[0], det[1], det[2] / sc), hp, hR, *a.det_noise)
            return out

        def find_ball_stereo(f):
            """--gemini: one stereo pair (kin_cam at its capture pose) -> the same dict as find_ball: the ball found in the left
            infrared image, matched in the right one and triangulated (z3, R3: bounce mode); on the blade, uw from the left
            ray and the blade plane (steadier at rest than the stereo depth)."""
            from albert.stereo_ball import detect_stereo
            hp, hR = kin_cam.head_pose(); b_c, b_R = kin_cam.blade_frame()
            out = dict(uw=None, R=None, z3=None, R3=None, det=None, air=False, hint=(np.nan, np.nan))
            if a.roi:
                roi = (air_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, AIR_HEIGHT, step=2) if a.bounce
                       else blade_roi(cam, hp, hR, b_c, b_R, BLADE_R + 0.04, step=2))
                if roi is None:
                    return out
            else:
                roi = None
            _, depth = cam.project(b_c, hp, hR)
            r_px = float(fx * BALL_R / depth) if depth > 0.05 else None
            hints = (air_hints() if a.bounce else det_hints()) if a.det_hints else {}
            expect = hints.get("expect")
            if expect is not None:
                out["hint"] = expect
            res = detect_stereo(f, cam, gem_baseline, roi, r_px=r_px, expect=expect,
                                gate_px=(4.0 * r_px + 20.0) if (expect is not None and r_px) else None,
                                polarity=a.ir_polarity, head_pose=(hp, hR))
            if res is None:
                return out
            det, z3 = res["det"], res["z3"]
            h = float(b_R[:, 2] @ (z3 - b_c))  # height of the ball centre above the blade's mid-plane
            # balancing: the ball is on the blade, whatever the stereo depth says. Its height from the stereo point and the arm
            # model is off by 1-3 cm (calibration: 12 mm median, 32 max), and "in the air" dropped 0.6 s of a resting ball
            # (G1_6, 2026-12-15). The height is kept for the end report.
            det_stats.setdefault("stereo_h", []).append(h)
            out.update(det=det, air=a.bounce and h > BLADE_HT + BALL_R + 0.012)
            if not out["air"]:
                out["uw"], out["R"] = ball_on_blade_cov(cam, det[:2], hp, hR, b_c, b_R)
            if a.bounce:
                out["z3"], out["R3"] = z3, res["R3"]
                last_px.update(t=frame_t["t"], px=(det[0], det[1]))
            if a.ball_crops and n_crops[0] < a.ball_crops_max:
                from PIL import Image
                R_ = int(3 * det[2]); x_, y_ = int(det[0]), int(det[1])
                im_ = np.hstack([f.L[max(0, y_ - R_):y_ + R_, max(0, x_ - R_):x_ + R_],
                                 f.R[max(0, y_ - R_):y_ + R_, max(0, int(res["xr"]) - R_):int(res["xr"]) + R_]])
                if im_.size:
                    Image.fromarray(im_).save(_os.path.join(a.ball_crops, f"{frame_t['t']:.4f}_{x_}_{y_}_{'air' if out['air'] else 'blade'}.png"))
                    n_crops[0] += 1
            return out

        def det_hints():
            """For the frame being detected (kin_cam at its capture pose): the ball's expected radius in pixels, and the pixel
            where the predictor puts the ball at the capture time. {} without --det-hints."""
            if not a.det_hints:
                return {}
            if a.bounce:  # the expected radius where the blade is; the pixel from the 3D predictor
                hp, hR = kin_cam.head_pose()
                _, depth = cam.project(kin_cam.blade_frame()[0], hp, hR)
                if not depth > 0.05:
                    return {}
                h = dict(r_px=float(fx * BALL_R / depth))
                ah = air_hints()
                if "expect" in ah:
                    h["expect"] = ah["expect"]
                return h
            hp, hR = kin_cam.head_pose(); b_c, b_R = kin_cam.blade_frame()
            _, depth = cam.project(b_c, hp, hR)
            if not depth > 0.05:
                return {}
            hints = dict(r_px=float(cam.p[6] * BALL_R / depth))
            try:
                x = obs_b.kf.state()
            except (TypeError, IndexError):  # reset by the control loop at that very moment
                x = None
            if x is not None:  # the predictor's ball now, taken back to the capture time (a hint only: a race is harmless)
                u, w = x[0] - x[2] * a.cam_latency, x[1] - x[3] * a.cam_latency
                px, z = cam.project(b_c + b_R @ np.array([u, w, BLADE_HT + BALL_R]), hp, hR)
                if z > 0.05 and np.all(np.isfinite(px)):
                    hints["expect"] = (float(px[0]), float(px[1]))
            return hints

        def sim_truth_px():
            """--sim, bounce: the true height and the true ball's pixel now (for the frame log)."""
            e = robot.env
            hp, hR = kin_cam.head_pose()
            c_t, R_t = e.blade_frame(); rel, _ = e.ball_in_blade()
            b_c, b_R = kin_cam.blade_frame()
            px, _ = cam.project(b_c + b_R @ rel, hp, hR)
            return [robot.ball_height_truth()[0], float(px[0]), float(px[1])]

        def ball_estimate():
            """Latest result of the detector thread: (u, w) or None, the frame, its capture time."""
            if a.sim:  # simulated time: run the detector inline, on new frames only
                f = robot.camera.latest()
                if f is not None and f is not det_out.get("_last_f") and (det_out["frame"] is None or f.received_at != det_out["frame"].received_at):
                    t_cap = f.received_at - a.cam_latency
                    i = max(0, bisect.bisect_right(hist_t, t_cap) - 1)
                    st = hist_s[i] if hist_s else robot.get_state()
                    q = np.array(st.joint_pos)
                    kin_cam.update(fw_to_mjcf(q[ARM_IDX]), waist=q[WAIST_IDX], neck_yaw=q[NECK_YAW_IDX], neck_pitch=q[NECK_PITCH_IDX], base_quat=st.quat)
                    t_d = time.perf_counter()
                    img = f.to_numpy()
                    if rec:
                        rec.add(img, f.received_at, t_cap)
                    frame_t["t"] = t_cap
                    res = find_ball(img, 4 if img.shape[1] >= 1280 else 3)
                    det_times.append(time.perf_counter() - t_d)
                    if a.bounce:  # the perception's own error, at the capture time (sim truth vs detection, blade frame)
                        tr = getattr(f, "truth", None)
                        b_c, b_R = kin_cam.blade_frame()
                        tdm = _os.environ.get("SIM_TRUE_DET", "")
                        if tr is not None and tdm not in ("", "0") and tr["rel"][2] < 0.5:
                            # diagnostics: a perfect detection at the capture time (the camera's timing and latency kept);
                            # "centre": the true pixel centre with the detector's radius; "radius": the other way round
                            if tdm == "both":  # perfect, with the detector's usual covariance
                                res["z3"], res["R3"] = ball_3d(cam, (*tr["px"], tr["r_px"]), *kin_cam.head_pose(), *a.det_noise, off_axis=False)
                            elif tdm == "1":
                                res.update(z3=b_c + b_R @ tr["rel"], R3=np.eye(3) * 0.002 ** 2, det=(*tr["px"], tr["r_px"]), air=True)
                            elif res.get("det") is not None:
                                d0 = res["det"]; sc_ = float(np.median(r_scale)) if len(r_scale) >= 5 else 1.0
                                dd_ = (tr["px"][0], tr["px"][1], d0[2] / sc_) if tdm == "centre" else (d0[0], d0[1], tr["r_px"])
                                res["z3"], res["R3"] = ball_3d(cam, dd_, *kin_cam.head_pose(), *a.det_noise, off_axis=tdm == "centre")
                        air_miss = float(_os.environ.get("SIM_AIR_MISS", "0"))  # as on Albert (B2-B8): the ball above 2 cm often unseen
                        if tr is not None and air_miss > 0 and tr["rel"][2] - BALL_R - BLADE_HT > 0.02 and np.random.uniform() < air_miss:
                            res.update(det=None, z3=None, R3=None, uw=None, R=None)
                        drop = float(_os.environ.get("SIM_DROP", "0"))  # any frame lost (B15/B16 on Albert: ~1/3 in a catch)
                        if drop > 0 and np.random.uniform() < drop:
                            res.update(det=None, z3=None, R3=None, uw=None, R=None)
                        drel = b_R.T @ (res["z3"] - b_c) if res.get("z3") is not None else np.full(3, np.nan)
                        dd = res.get("det")
                        res["truth_row"] = ([*tr["rel"], *tr["px"], tr["r_px"], tr["dist"]] if tr else [np.nan] * 7) + [*drel] + (
                            [dd[0], dd[1], dd[2]] if dd is not None else [np.nan] * 3)
                    det_out.update(res, t_cap=t_cap, frame=f)
            with det_lock:
                return det_out["uw"], det_out["frame"], det_out["t_cap"], det_out["R"], det_out.get("z3"), det_out.get("R3"), det_out.get("det"), det_out.get("air")

        if not a.sim:
            threading.Thread(target=detector, daemon=True).start()

        # one session: WAIT (blade held level by inverse kinematics) -> ball seen on the blade -> BALANCE (policy)
        # -> ball lost -> WAIT again, without moving back. Ends after --duration or on Ctrl+C.
        if a.sim:
            for _ in range(10):
                robot.trajectory(hold, **gains)
        else:
            if a.yes:
                print("(--yes) stencil paper off the paddle, nothing white around it: starting")
            else:
                input("Stencil paper OFF the paddle, nothing white around it? Enter ")
        q_target = fw_to_mjcf(hold[ARM_IDX])  # the start pose: taught flat pose, levelled for the actual lean (= HOME in sim)
        q_home = q_target.copy()
        if early_guard is not None:
            guard_ctx, early_guard = early_guard, None  # already running
        else:
            guard_ctx = TiltGuard(robot, on_trip=lambda: robot.set_joints(start, duration=2.0, wait=False)) if not a.sim else None
        from scipy.spatial.transform import Rotation
        cam_axis = Rotation.from_rotvec(cam.p[:3]).as_matrix()[:, 2]  # the calibrated optical axis, in the head frame
        kin_look, kin_level = Kinematics(), Kinematics()
        neck = np.array([hold[NECK_YAW_IDX], hold[NECK_PITCH_IDX]])
        if guard_ctx and not guard_ctx.running:
            guard_ctx.__enter__()
        mode, seen, n_catch, t_start_bal = "wait", 0, 0, 0.0
        blind_since, n_recovered, n_blind = None, 0, 0  # --recover: holding level while the predictor re-acquires the ball
        last_ft_wait, n_track, rest_wait, rest_run = None, 0, 0, 0  # bounce mode: tracking the dropped ball while waiting
        armed = not a.arm_rest  # bounce mode: a catch starts only after the ball rested near the centre (radius scale measured)
        recent = []  # consecutive on-blade detections while waiting (t, uw): balancing starts from a straight, slow track
        t_rearm = 0.0  # after a loss, no new start before this time (the hand is putting the ball back)
        last_logged = None
        print(f"detector: {'blade region only (--roi)' if a.roi else 'whole frame'}")
        hand_wait = 0
        last_seen, last_uw, last_ft = -1.0, np.zeros(2), None
        t_prev = t_last = None
        n_steps = int(a.duration / PERIOD)
        reason = "time up"
        tick = time.monotonic()
        stall, last_cmd = 0, hold.copy()
        # a freeze of the whole loop (G1_5_3, 2026-12-15: 206 ms, just after a nudge): the predictor ran on with the old blade
        # pose, rejected the good detections after it, and the ball counted as lost while still on the paddle. Now: no catch-up
        # burst, the predictor restarted from detections captured after the freeze, the pose held meanwhile.
        t_wall_prev, t_resume, reacq_until, freezes, lt = None, None, None, [], []
        import gc
        gc.collect(); gc.freeze()  # the setup's objects out of the collector's way: a full collection is one suspect
        gc_long = []
        def _gc_cb(phase, info, _t=[0.0]):
            if phase == "start":
                _t[0] = time.monotonic()
            elif time.monotonic() - _t[0] > 0.03:
                gc_long.append((info.get("generation"), time.monotonic() - _t[0]))
        gc.callbacks.append(_gc_cb)
        # a C watchdog (runs without the GIL): a step not done within 100 ms -> every thread's stack into <log>_freeze_stacks.txt
        import faulthandler
        stacks_fh = None if a.sim else open(a.log.replace(".csv", "_freeze_stacks.txt"), "w")
        print("WAIT: arm at the home pose; put the ball on the paddle (Ctrl+C to end)")
        try:
            stop_file = os.path.join(os.getcwd(), "STOP")
            if os.path.exists(stop_file):
                os.remove(stop_file)
            for k in range(n_steps):
                t = k * PERIOD
                if k % 25 == 0 and os.path.exists(stop_file):  # touch STOP (e.g. over ssh): end now, hand back to balance
                    os.remove(stop_file); print("STOP file: ending the session", flush=True)
                    break
                lt_prev, lt = lt, [time.monotonic()]  # where a step's time goes: state, ball, policy, send, log, sleep
                if stacks_fh is not None:
                    faulthandler.dump_traceback_later(PERIOD + 0.08, file=stacks_fh)  # re-armed every step (16 us)
                st = get_state()
                lt.append(time.monotonic())
                if not a.sim:
                    now_w = time.monotonic()
                    froze = k > 5 and now_w - t_wall_prev > PERIOD + FREEZE_S  # (the first steps start late)
                    if froze:
                        freezes.append((t, now_w - t_wall_prev))
                        tick = now_w  # no catch-up burst of steps
                        seg = (np.diff(lt_prev + [lt[0]]) * 1000).round().astype(int) if len(lt_prev) == 6 else []
                        print(f"  control loop froze {1000 * (now_w - t_wall_prev):.0f} ms at t={t:.1f} s"
                              + (" (last step, ms: state {}, ball {}, policy {}, send {}, log {}, sleep {}; this get_state {})".format(
                                  *seg, round(1000 * (lt[1] - lt[0]))) if len(seg) == 6 else "")
                              + (": restarting the ball predictor" if mode == "balance" and not a.bounce else ""), flush=True)
                        if mode == "balance" and not a.bounce:
                            t_keep = obs_b.kf.t; obs_b.kf.reset(); obs_b.kf.t = t_keep  # restart from two consistent detections
                            t_resume, reacq_until = st.received_at, t + REACQ_S
                    t_wall_prev = now_w
                if not a.sim and state_age(st) > STALL_S:  # Wi-Fi stall: re-send the last setpoint, compute nothing from old data
                    if not stall:
                        print(f"  link stall at t={t:.1f} s: holding the pose", flush=True)
                    stall += 1
                    robot.trajectory(last_cmd, **gains)
                    tick += PERIOD; time.sleep(max(0.0, tick - time.monotonic()))
                    continue
                if stall:
                    print(f"  link back after {stall * PERIOD:.2f} s", flush=True); stall = 0
                q = np.array(st.joint_pos)
                q_arm = fw_to_mjcf(q[ARM_IDX])
                qd_arm = np.array([st.joints[i].vel or 0.0 for i in ARM_IDX]) / ARM_SIGN
                quat = st.quat if st.quat is not None else (1, 0, 0, 0)  # IMU orientation (the body leans on the gantry)
                uw, f, t_cap, det_R, z3, R3, det_px, det_air = ball_estimate()
                lt.append(time.monotonic())
                t_now = st.received_at  # the clock of the frames' capture times (monotonic on Albert, simulated time in sim)
                if a.truth_ball:
                    uw, t_cap, det_R = robot.ball_truth(), t_now, None
                    if a.bounce:
                        z3, R3 = robot.env.d.xpos[robot.env.ball_body].copy(), np.eye(3) * 1e-6
                shared["mode"] = mode
                # what the predictor is fed: the ball on the blade (balancing) or in 3D (bounce; a ball in the air has no uw)
                fresh = (z3 is not None if (a.bounce and mode != "wait") else uw is not None) and t_cap != last_ft
                new_frame = t_cap is not None and t_cap != last_logged
                accepted = None
                prev_ft = last_ft
                if fresh:
                    last_ft = t_cap
                if a.bounce:  # the 3D predictor advances with the blade's pose and motion (arm model + joint velocities)
                    obs_b.tick(t_now, q_arm, quat, q[WAIST_IDX], qd_arm)
                else:
                    obs_b.tick(t_now, q_arm, quat, q[WAIST_IDX])  # the ball predictor advances with the blade's tilt
                t_prev, t_last = t_last, t_now
                act = np.zeros(5)
                if mode == "wait":
                    if a.level and k % 5 == 0:  # level the blade (IK on the arm model + IMU), 10 Hz, at most 0.02 rad per update
                        dq, tilt = level_dq(kin_level, q_arm, quat, q[WAIST_IDX])
                        q_target = np.clip(q_target + np.clip(0.5 * dq, -0.02, 0.02), q_lo, q_hi)
                    elif not a.level:  # back to the home pose the policy starts from, slowly (0.3 rad/s at most)
                        q_target = q_target + np.clip(q_home - q_target, -0.006, 0.006)  # the (levelled) start pose
                    if a.bounce:  # the 3D predictor tracks the dropped ball from two consistent detections (BallKF3D's start)
                        if z3 is not None and t_cap != last_ft_wait:
                            last_ft_wait = t_cap
                            if obs_b.measure(t_cap, z3, R3) and obs_b.ball() is not None:
                                n_track += 1
                        xb, hb = obs_b.ball(), obs_b.height()
                        if xb is None:
                            n_track = 0
                        moving = hb is not None and (abs(hb[1]) > 0.3 or hb[0] > 0.01)
                        rest_wait = rest_wait + 1 if (hb is not None and not moving) else 0
                        if (not armed and rest_wait >= 25 and t >= t_rearm and xb is not None and np.hypot(*xb[:2]) < 0.05
                                and len(r_scale) >= 5):
                            armed = True
                            print(f"  ARMED: ball centred and still (size scale {np.median(r_scale):.3f}): lift it, drop it onto the "
                                  "centre from ~5 cm", flush=True)
                        elif not armed and rest_wait == 50 and t >= t_rearm:
                            print("  ball at rest but not armed: put it within 5 cm of the centre, hands away", flush=True)
                        # armed by a rest (default): start only on a falling ball (released, > 0.4 m/s down), not while it is
                        # lifted or held above the paddle
                        dropping = hb is not None and (hb[1] < -0.4 and hb[0] > 0.003 if a.arm_rest else moving)
                        if (armed and xb is not None and n_track >= 3 and dropping and np.hypot(*xb[:2]) < BLADE_R - BALL_R
                                and hb[0] < 0.3 and t >= t_rearm):
                            armed = not a.arm_rest
                            mode, n_catch, t_start_bal, last_seen, rest_run = "balance", n_catch + 1, t, t, 0
                            act_prev = np.zeros(5)
                            obs_b.target = float(np.random.uniform(*a.bounce))
                            last_uw = xb[:2]
                            print(f"BOUNCE #{n_catch} at t={t:.1f} s, target apex {100 * obs_b.target:.1f} cm "
                                  f"(ball {100 * hb[0]:.1f} cm above u={100*xb[0]:+.1f}, w={100*xb[1]:+.1f} cm)")
                    elif fresh:
                        on = uw is not None and np.hypot(*uw) < BLADE_R - BALL_R  # well inside the blade
                        if on and (not recent or t_cap - recent[-1][0] < 0.3):
                            recent = (recent + [(t_cap, np.asarray(uw))])[-a.start_frames:]
                            last_uw = np.asarray(uw)
                        else:
                            recent = [(t_cap, np.asarray(uw))] if on else []
                    go = None
                    if not a.bounce and len(recent) >= a.start_frames and t >= t_rearm:
                        # a ball resting or rolling moves on a straight line at a steady speed; one in the hand or bouncing
                        # does not. Velocity from the line fit, not from two frames (a hand's motion made the predictor
                        # throw the ball off the blade at once: 2026-11-22 G3, 9 starts lost within 0.1 s)
                        tt = np.array([r_[0] for r_ in recent]); pp = np.array([r_[1] for r_ in recent])
                        A = np.c_[np.ones_like(tt), tt - tt[-1]]
                        coef, *_ = np.linalg.lstsq(A, pp, rcond=None)
                        resid = np.max(np.linalg.norm(A @ coef - pp, axis=1))
                        if resid < 0.004 and np.hypot(*coef[1]) < 0.25:
                            go = coef
                    if go is not None:  # the ball is on the blade: go
                        mode, n_catch, t_start_bal, last_seen = "balance", n_catch + 1, t, t
                        act_prev = np.zeros(5)
                        if a.controller == "mpc":  # a new balancing: from the arm's current targets, pulled back to the start pose
                            policy.reset(q_target=q_target, pull_to=q_home)
                        t0_ = recent[0][0] - recent[-1][0]
                        obs_b.start(recent[0][0], go[0] + go[1] * t0_, recent[-1][0], go[0])  # the fitted line's ends
                        recent = []
                        obs_b.tick(t_now, q_arm, quat, q[WAIST_IDX])
                        print(f"BALANCE #{n_catch} at t={t:.1f} s (ball at u={100*last_uw[0]:+.1f}, w={100*last_uw[1]:+.1f} cm)")
                else:
                    if fresh and t_resume is not None and t_cap < t_resume:
                        fresh = False  # captured during a freeze: paired with a stale arm pose
                    if fresh and not a.sim:  # the frames since the last step, in order, then the newest (not only the newest)
                        for tc_, uw_, R_, z_, Rz_ in older_detections(prev_ft, t_cap):
                            if (t_resume is None or tc_ >= t_resume) and (z_ if a.bounce else uw_) is not None:
                                n_extra[0] += bool(obs_b.measure(tc_, z_, Rz_) if a.bounce else obs_b.measure(tc_, uw_, R_))
                    if fresh:  # gated: a detection far from the prediction is ignored
                        accepted = obs_b.measure(t_cap, z3, R3) if a.bounce else obs_b.measure(t_cap, uw, det_R)
                    if fresh and accepted:
                        last_seen = t
                    x = obs_b.ball()
                    if x is not None:
                        last_uw = x[:2]
                    if a.recover and a.bounce and blind_since is not None:  # holding level, re-acquiring
                        if x is not None and fresh and accepted and np.hypot(*x[:2]) < BLADE_R - BALL_R:
                            print(f"  ball back after {t - blind_since:.2f} s blind", flush=True)
                            blind_since, n_recovered = None, n_recovered + 1
                            obs_b.hist[:] = 0.0  # the policy restarts from a level, still blade: no stale action history
                            act_prev = np.zeros(5)
                    elif a.recover and a.bounce and (x is None or t - last_seen > LOST_AFTER_S):
                        if x is None or np.hypot(*last_uw) < BLADE_R - 0.5 * BALL_R:  # last seen over the blade: wait for it
                            blind_since, n_blind = t, n_blind + 1
                            t_keep = obs_b.kf.t; obs_b.kf.reset(); obs_b.kf.t = t_keep  # restart from two consistent detections
                            x = None
                    blind = a.recover and a.bounce and blind_since is not None
                    off = x is None or np.hypot(*x[:2]) > BLADE_R - 0.5 * BALL_R
                    rested = False
                    if a.bounce and x is not None:  # in the air above the blade, the ball may be outside the disc for a moment
                        hh, vhh = obs_b.height()
                        off = (off and hh < 0.02) or hh < -0.03 or hh > 0.4
                        rest_run = rest_run + 1 if (hh < 0.005 and abs(vhh) < 0.2) else 0
                        rested = rest_run >= 50  # at rest for 1 s: the policy cannot launch it again
                    if reacq_until is not None and x is not None:
                        print(f"  ball re-acquired {1000 * (t - reacq_until + REACQ_S):.0f} ms after the freeze", flush=True)
                        reacq_until = t_resume = None
                        obs_b.hist[:] = 0.0; act_prev = np.zeros(5)
                        if a.controller == "mpc":
                            policy.reset(q_target=q_target, pull_to=q_home)
                    if reacq_until is not None and t < reacq_until:
                        pass  # restarting the predictor: the arm holds its targets
                    elif blind and t - blind_since <= a.recover:  # blind: the blade back to level (0.2 rad/s at most), no policy
                        dq, _ = level_dq(kin_level, q_arm, quat, q[WAIST_IDX])
                        q_target = np.clip(q_target + np.clip(0.5 * dq, -0.004, 0.004), q_lo, q_hi)
                    elif t - last_seen > LOST_AFTER_S or x is None or off or rested:
                        if blind:
                            print(f"  not re-acquired within {a.recover:.1f} s", flush=True)
                        blind_since = None
                        if rested:
                            print(f"  ball at rest after {t - t_start_bal:.1f} s: WAIT, drop it onto the paddle again")
                        else:
                            print(f"  ball lost after {t - t_start_bal:.1f} s: WAIT (arm glides back to home), put the ball back"
                                  + (f" (tilt correction u {np.degrees(obs_b.g_corr[0]):+.2f}, w {np.degrees(obs_b.g_corr[1]):+.2f} deg)"
                                     if a.bounce and a.tilt_adapt else ""))
                        if a.bounce and a.tilt_adapt:
                            save_tilt_correction(a, obs_b.g_corr)
                        mode, recent, t_rearm = "wait", [], t + 0.5
                        reacq_until = t_resume = None
                        if a.bounce:  # the predictor starts again from the next drop
                            obs_b.reset(); n_track, rest_wait, rest_run = 0, 0, 0
                    else:
                        if a.bounce and a.tilt_adapt and x is not None:  # the ball's steady offset from the centre = the flat error
                            obs_b.g_corr = np.clip(obs_b.g_corr + a.tilt_adapt * PERIOD * np.asarray(x[:2]) / BLADE_R,
                                                   -a.tilt_adapt_max, a.tilt_adapt_max)
                        obs = obs_b.build(q_arm, qd_arm, st.gravity, st.gyro)
                        act = np.clip(policy(obs), -1, 1)
                        if a.action_filter:  # what the arm gets is what the policy sees as its last action
                            act = a.action_filter * act_prev + (1 - a.action_filter) * act
                        act_prev = act
                        obs_b.push_action(act)
                        step_scale = float(np.clip((t_now - t_prev) / PERIOD, 1.0, 1.5)) if t_prev is not None else 1.0
                        q_target = np.clip(q_target + act * ACTION_SCALE * step_scale, q_lo, q_hi)  # same rad/s at a slower loop
                cmd = hold.copy(); cmd[ARM_IDX] = mjcf_to_fw(q_target)
                cmd[NECK_YAW_IDX], cmd[NECK_PITCH_IDX] = neck
                lt.append(time.monotonic())
                robot.trajectory(cmd, **gains); last_cmd = cmd
                lt.append(time.monotonic())
                bh = (obs_b.height() or (np.nan, np.nan)) if a.bounce else None
                rows.append([t, mode == "balance", *last_uw, *q_arm, *act, t_now, *(obs_b._R.T @ [0, 0, -1.0])[:2]]
                            + ([*bh, obs_b.target] + ([robot.ball_height_truth()[0]] if a.sim else []) + [*obs_b.g_corr] if a.bounce else [])
                            + ([*robot.ball_truth()] if a.sim else []))
                if new_frame:  # every camera frame: what the detector said, whether the predictor took it, the estimate
                    last_logged = t_cap
                    xk = obs_b.ball()
                    frame_rows.append([t_now, t_cap, *(uw if uw is not None else (np.nan, np.nan)), mode, accepted,
                                       *(xk if xk is not None else [np.nan] * 4), *obs_b.kf.bias(), *obs_b._R.T[:2] @ [0, 0, -1.0]]
                                      + ([*(z3 if z3 is not None else [np.nan] * 3), det_px[2] if det_px is not None else np.nan,
                                          bool(det_air), float(np.median(r_scale)) if r_scale else np.nan, *det_out.get("hint", (np.nan, np.nan)),
                                          (obs_b.height() or (np.nan,))[0]] + (sim_truth_px() if a.sim else []) if a.bounce else [])
                                      + ([*robot.ball_truth()] if a.sim else [])
                                      + (list(det_out.get("truth_row", [np.nan] * 13)) if a.sim and a.bounce else []))
                if a.sim:
                    if k == 100:
                        robot.place_ball(*a.place)  # the "hand" puts the ball on the blade after 2 s
                    elif a.bounce and k == 175:  # bounce: then picks it up and drops it from 6 cm (the rest calibrated the radius)
                        robot.place_ball(*a.place, height=0.06)
                    elif a.hand and mode == "wait" and k > 175 and (a.bounce or np.hypot(*robot.ball_truth()) > BLADE_R):
                        hand_wait += 1
                        if hand_wait >= 100:  # 2 s after the ball was lost, put it back as a person does: off-centre and rolling
                            hr = robot.env.rng
                            pr, pa, va = 0.035 * np.sqrt(hr.uniform()), hr.uniform(0, 2 * np.pi), hr.uniform(0, 2 * np.pi)
                            sp = hr.uniform(0, a.hand_speed)
                            robot.place_ball(pr * np.cos(pa), pr * np.sin(pa), vel=(sp * np.cos(va), sp * np.sin(va)),
                                             height=0.06 if a.bounce else 0.0)
                            hand_wait = 0
                    if a.kick and k > 0 and k % 150 == 0:
                        e = robot.env; ang = robot.env.rng.uniform(0, 2 * np.pi)
                        _, R = e.blade_frame(); e.d.qvel[e.ball_v:e.ball_v + 3] += R @ [a.kick * np.cos(ang), a.kick * np.sin(ang), 0]
                    if a.video and k % 2 == 0:
                        robot.sync_render()
                        frames.append((robot.rd.qpos.copy(), None if f is None else f.to_numpy()))
                else:
                    lt.append(time.monotonic())
                    tick += PERIOD
                    time.sleep(max(0.0, tick - time.monotonic()))
        except KeyboardInterrupt:
            reason = "Ctrl+C"
        det_stop.set()
        if guard_ctx:
            guard_ctx.__exit__()
            if guard_ctx.tripped:
                reason = f"Albert leaned {guard_ctx.tripped:.0f} deg"
        bal = sum(1 for r in rows if r[1]) * PERIOD
        if det_times:
            print(f"detector: {1000 * np.median(det_times):.1f} ms per frame (median), {1000 * np.percentile(det_times, 95):.1f} ms p95")
        if len(det_timing) > 10:
            T = np.array(det_timing, dtype=float); gap = np.diff(T[:, 0]); dt_cam = np.diff(T[:, 2]) / np.maximum(gap, 1)
            stamp = (T[:, 5] - T[:, 1]) / 1e6 if T[:, 1].any() else None  # wall clock at detection - edge stamp: offset + delay
            print(f"camera timing: {1 / np.median(dt_cam):.0f} fps delivered, detector took {len(T)} frames "
                  f"({np.mean(gap > 1) * 100:.0f}% after skipping some), waited {1000 * np.median(T[:, 3]):.1f} ms after decode, "
                  f"detected {1000 * np.median(T[:, 4] - T[:, 3]):.1f} ms later"
                  + (f"; edge stamp to detection {np.median(stamp):.0f} ms median, {np.percentile(stamp, 90) - np.percentile(stamp, 10):.0f} ms "
                     "p10-p90 spread (meaningful only if the edge stamp is the Pi's wall clock)" if stamp is not None else "; no edge stamp"))
        gc.callbacks.remove(_gc_cb); gc.unfreeze()
        if stacks_fh is not None:
            faulthandler.cancel_dump_traceback_later(); stacks_fh.close()
            if os.path.getsize(stacks_fh.name):
                print(f"thread stacks during the freeze(s): {stacks_fh.name}")
            else:
                os.remove(stacks_fh.name)
        if freezes or gc_long:
            print(f"control loop froze {len(freezes)}x (" + ", ".join(f"{1000 * d:.0f} ms at {t_:.1f} s" for t_, d in freezes)
                  + f"); garbage collections over 30 ms: {len(gc_long)}"
                  + (" (" + ", ".join(f"gen {g_} {1000 * d:.0f} ms" for g_, d in gc_long[:5]) + ")" if gc_long else ""))
        print(f"session {len(rows) * PERIOD:.0f} s ({reason}): {n_catch} catches, {bal:.1f} s {'bouncing' if a.bounce else 'balancing'} in total"
              + (f"; --recover: {n_blind} times blind, {n_recovered} re-acquired" if a.recover else ""))
        if a.bounce and a.tilt_adapt:  # the run may end mid-catch: keep what it learnt
            save_tilt_correction(a, obs_b.g_corr)
            print(f"tilt correction: u {np.degrees(obs_b.g_corr[0]):+.2f}, w {np.degrees(obs_b.g_corr[1]):+.2f} deg, saved for the next run")
        if n_extra[0]:
            print(f"predictor: {n_extra[0]} more frames used besides the newest at each step")
        if a.gemini and det_stats.get("stereo_h"):
            hh_ = 1000 * (np.array(det_stats["stereo_h"]) - BLADE_HT - BALL_R)
            print(f"stereo ball height vs the blade (arm model): median {np.median(hh_):+.1f} mm, p5 {np.percentile(hh_, 5):+.1f}, "
                  f"p95 {np.percentile(hh_, 95):+.1f}; above +12 mm ('in the air'): {np.mean(hh_ > 12) * 100:.1f}% of detections")
        if a.bounce and rows:
            if a.refine:
                print(f"detector: ball on the blade {det_stats['coarse_blade']}, in the air {det_stats['coarse_air']} frames; "
                      f"silhouette fit rejected {det_stats['refine_failed']}")
            bounce_report(rows, a.sim)
        save_logs()  # before anything else moves the robot
        if a.stance and not a.sim:
            if guard_ctx and guard_ctx.tripped:
                print("tripped: Menlo's balance controller has the robot; nothing more is sent to the joints")
            else:
                # everything stays where it is (arm at home, legs in the stance): lowering the arm free-standing tips Albert
                # forward (sim: 12 -> 20 deg). The SDK re-sends this target in the background while we wait for Enter.
                robot.set_joints(hold, duration=1.0, wait=False, **gains)
                if not a.gantry:  # on the gantry the rope already carries Albert
                    input("Raise the gantry until the rope is taut again, then Enter: control back to Menlo's balance controller ")
                hand_back(robot)
        else:
            print("arm back to its starting pose (3 s)")
            hand_back(robot, start)

    if rec:
        print(rec.close(), flush=True)
    if not a.sim and a.debug_video and dbg:
        import imageio
        from PIL import Image, ImageDraw
        out = []
        for im, uw, tc in dbg:
            pil = Image.fromarray(im); d_ = ImageDraw.Draw(pil)
            d_.text((6, 4), f"t={tc - dbg[0][2]:6.2f}s  " + ("no ball" if uw is None else f"u={100*uw[0]:+.1f} w={100*uw[1]:+.1f} cm"), fill=(255, 255, 0))
            out.append(np.asarray(pil))
        imageio.mimwrite(a.debug_video, out, fps=22, quality=7, macro_block_size=1)
        print("detector video:", a.debug_video)
    save_logs()
    if a.sim and rows:
        r = np.array(rows, float); r = r[r[:, 1] > 0]
        err = np.hypot(r[:, 2] - r[:, -2], r[:, 3] - r[:, -1]) * 1000 if len(r) else np.array([np.nan])
        print(f"camera estimate vs truth: {np.mean(err):.1f} mm mean, {np.percentile(err, 95):.1f} mm p95")
        if a.bounce and len(r):
            eh = np.abs(r[:, 17] - r[:, 20]) * 1000
            print(f"height estimate vs truth: {np.nanmedian(eh):.1f} mm median, {np.nanpercentile(eh, 95):.1f} mm p95")
    if a.video and frames:
        write_video(a.video, frames)


def bounce_report(rows, sim):
    """Per catch: time kept, bounces (apexes) and their regularity, from the true height (sim) and from the predictor's."""
    r = np.array(rows, float)
    on = r[:, 1] > 0
    i_h, i_tgt = 17, 19  # ball_h, ball_vh, target (then true_h in sim) after t, balancing, u, w, q(5), a(5), t_state, g_u, g_w
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]]); ends = np.flatnonzero(on & ~np.r_[on[1:], False])
    allap, alln, allt = [], [], []
    for k, (s0, s1) in enumerate(zip(starts, ends), 1):
        h_est = r[s0:s1 + 1, i_h]
        h = r[s0:s1 + 1, i_tgt + 1] if sim else h_est
        ap = bounce_stats(h)[1:]  # the first apex can be the launch from rest
        dur = (s1 - s0 + 1) * PERIOD
        allap += list(ap); alln.append(len(ap)); allt.append(dur)
        reg = f"apex {100 * ap.mean():.1f} +- {100 * ap.std():.1f} cm (CV {ap.std() / ap.mean():.2f})" if len(ap) > 1 else "apex -"
        print(f"  catch {k}: {dur:4.1f} s, {len(ap)} bounces ({'true' if sim else 'estimated'} height), {reg}, "
              f"target {100 * r[s0, i_tgt]:.1f} cm")
    if allap:
        ap = np.array(allap)
        print(f"bounce: {np.mean(allt):.1f} s and {np.mean(alln):.1f} bounces per catch ({len(alln)} catches), "
              f"{np.sum(alln) / np.sum(allt):.2f} bounces/s, apex {100 * ap.mean():.1f} +- {100 * ap.std():.1f} cm (CV {ap.std() / ap.mean():.2f})")


def write_video(path, frames):
    """Outside view of the simulated Albert with the head camera inset."""
    import imageio
    import mujoco

    from asimov_pp.model import build
    m = build("render"); d = mujoco.MjData(m); rend = mujoco.Renderer(m, 540, 960)
    out = []
    for qpos, head in frames:
        d.qpos[:] = qpos; mujoco.mj_forward(m, d)
        c = mujoco.MjvCamera(); c.lookat[:] = [qpos[0] + 0.15, qpos[1] - 0.1, 0.85]; c.distance = 1.3; c.azimuth = 200; c.elevation = -20
        rend.update_scene(d, c); img = rend.render().copy()
        if head is not None:
            small = head[::2, ::2]; img[10:10 + small.shape[0], -10 - small.shape[1]:-10] = small
        out.append(img)
    imageio.mimwrite(path, out, fps=25, quality=8, macro_block_size=8)
    print("video:", path)


if __name__ == "__main__":
    main()
