"""Calibrate Albert's head camera against the paddle: pose of the camera in the head + focal length.

The arm goes to the home pose (blade level) and the head looks at the paddle. You put the (white) ball on marked spots of the blade
(centre, 4 cm towards the tip / the handle / left / right, and the four diagonals), press Enter each time; the script detects
the ball, computes where its centre is from the arm's forward kinematics, and fits the camera. Then it checks itself: every
spot is estimated back from its pixel, and the error is printed. Writes albert/camera_calibration.json and
albert/calibration_mask.png (with --sim: *_sim.json / *_sim.png) (left: the frame; right: blue = blade region, white = ball colour inside it, red cross = detection; tune the thresholds
in ball_camera.py if the ball is not the only white blob).

    python -m albert.calibrate_camera --supported          # on Albert (robot hanging from its gantry)
    python -m albert.calibrate_camera --sim                # on the simulated Albert
    python -m albert.calibrate_camera --supported --gemini # the Gemini 335 in the brow (left infrared camera; the ball found
                                                           # by stereo; -> albert/camera_calibration_gemini.json)

Mark the spots with a pen on the rubber: u runs along the handle (+u towards the tip), w across the blade (+w to the left of
the handle seen from above, robot side), as drawn in albert/calibration_spots.png (spots numbered in the order asked).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from albert.ball_camera import BALL_ORANGE, BALL_WHITE, CameraModel, debug_image, detect
from albert.common import graceful_signals, TAUGHT_GRAVITY, TiltGuard, look_at  # noqa: F401
from albert.common import (KP, KD, lean_deg, with_stance, to_balance, take_joints, hand_back, BalanceOnExit, safe_pose, FLAT_HOME_FW, HOME, TiltGuard, ARM_IDX, BALL, CALIB_FILE, CALIB_FILE_SIM, NECK_PITCH, NECK_PITCH_IDX, NECK_YAW, NECK_YAW_IDX, ROOT,
                           WAIST_IDX, Kinematics, fw_to_mjcf, mjcf_to_fw)

SPOTS = [(0, 0), (0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04), (0.03, 0.03), (0.03, -0.03), (-0.03, 0.03), (-0.03, -0.03)]


def look_pose(state, q_arm_mjcf, sim=False, kin=None, axis=(1.0, 0.0, 0.0)):
    """Arm at the home pose, head looking at the paddle (aimed with the model; axis: the camera's optical axis in the head,
    by default along the head)."""
    tgt = safe_pose(state.joint_pos)
    tgt[ARM_IDX] = FLAT_HOME_FW if (FLAT_HOME_FW is not None and not sim) else mjcf_to_fw(q_arm_mjcf)
    if kin is None:
        tgt[NECK_YAW_IDX], tgt[NECK_PITCH_IDX] = NECK_YAW, NECK_PITCH
    else:
        quat = (1, 0, 0, 0) if sim else (state.quat or (1, 0, 0, 0))
        tgt[NECK_YAW_IDX], tgt[NECK_PITCH_IDX] = look_at(kin, fw_to_mjcf(tgt[ARM_IDX]), waist=tgt[WAIST_IDX], base_quat=quat,
                                                         axis_in_head=axis)
        print(f"  head aimed at the paddle: neck yaw {tgt[NECK_YAW_IDX]:+.2f}, pitch {tgt[NECK_PITCH_IDX]:+.2f} rad")
    return tgt


def snapshot(robot, kin, ball, sim_spot=None, hold=None, gem=None):
    """One detection + the matching head pose and blade frame. In sim, the ball is put on the spot first.
    gem: (GeminiCamera, seed CameraModel, polarity): the ball found in the infrared pair (the detection also carries its
    stereo position in the camera frame, for the check)."""
    if sim_spot is not None:
        for _ in range(20):  # let the camera latency (+ one frame) pass with the ball held on the spot
            robot.place_ball(*sim_spot); robot.trajectory(hold)
    else:
        input("  ... ball on the spot, hands away, then Enter ")
        t_ask = time.monotonic()
    for _ in range(12 if gem else 40):  # the Gemini: ~1 s (a ball at rest is in every frame or none)
        f = (gem[0] if gem else robot.camera).latest()
        if f is not None and (sim_spot is not None or f.received_at > t_ask + 0.3):  # a frame taken after Enter
            miss = {}
            det = detect(f.to_numpy(), ball) if gem is None else _detect_gemini(robot, kin, f, *gem, miss=miss)
            if det is not None:
                break
        if sim_spot is None:
            time.sleep(0.05)
    else:
        if gem is not None and f is not None and sim_spot is None:
            snapshot.misses = getattr(snapshot, "misses", 0) + 1
            _save_miss(f, gem, miss, snapshot.misses)
        return None, f
    if gem is not None and sim_spot is None:
        det = (*det, _head_camera_ball(robot, ball, t_ask))
    s = robot.get_state()
    q = np.array(s.joint_pos)
    kin.update(fw_to_mjcf(q[ARM_IDX]), waist=q[WAIST_IDX], neck_yaw=q[NECK_YAW_IDX], neck_pitch=q[NECK_PITCH_IDX], base_quat=s.quat)
    return (np.array(det[:2]), kin.head_pose(), kin.blade_frame(), det), f


def _head_camera_ball(robot, ball, t_ask):
    """--gemini: the same ball in the head camera (still on Edge's direct feed), to compare the two calibrations. (x, y, r)
    or None (no feed, or the paddle out of its view with the head aimed for the Gemini)."""
    try:
        if not robot.has("camera"):
            _HEAD["why"] = "no head-camera feed on Edge"
            return None
        f = None
        for _ in range(10):
            g = robot.camera.latest()
            if g is not None and g.received_at > t_ask + 0.3:
                f = g
                d = detect(f.to_numpy(), ball)
                if d is not None:
                    return tuple(float(v) for v in d[:3])
            time.sleep(0.05)
        _HEAD["why"] = "no new head-camera frame" if f is None else "ball not found in the head image"
        if f is not None and not _HEAD.get("saved"):  # one look at what it sees, to tell out-of-view from a bad threshold
            import imageio
            out = ROOT.parent / "logs" / "calibration_view_head.png"; out.parent.mkdir(exist_ok=True)
            imageio.imwrite(out, debug_image(f.to_numpy(), ball)); _HEAD["saved"] = str(out)
    except Exception as e:  # the comparison is optional: never lose a Gemini spot over it
        _HEAD["why"] = f"error: {e}"
    return None


_HEAD = {}  # why the head camera missed the last spot, and where its view was saved


def _detect_gemini(robot, kin, f, gcam, seed, polarity, miss=None):
    """The ball resting on the blade in a Gemini pair: searched around the blade as the seed (CAD) pose places it, widened
    (the seed can be a few degrees off): a bright disc of the ball's size against the ring around it (detect_disc: a hand
    touching the ball made the blob search fail, 2026-12-14), else the blob search. Returns (x, y, r, p_cam (3,)) or None;
    miss (a dict) gets the search region and size for the debug dump."""
    from albert.ball_camera import blade_roi
    from albert.stereo_ball import detect_disc, detect_stereo
    s = robot.get_state()
    q = np.array(s.joint_pos)
    kin.update(fw_to_mjcf(q[ARM_IDX]), waist=q[WAIST_IDX], neck_yaw=q[NECK_YAW_IDX], neck_pitch=q[NECK_PITCH_IDX], base_quat=s.quat)
    hp, hR = kin.head_pose(); bc, bR = kin.blade_frame()
    roi = blade_roi(seed, hp, hR, bc, bR, 0.076 + 0.04, margin_px=60, step=2)
    _, depth = seed.project(bc, hp, hR)
    r_px = seed.lens["fx"] * 0.020 / depth if depth > 0.05 else None
    res = detect_disc(f, seed, gcam.baseline, roi, r_px) if r_px else None  # tolerates fingers still on the ball
    if res is None:
        res = detect_stereo(f, seed, gcam.baseline, roi, r_px=r_px, polarity=polarity)
    if miss is not None:
        miss.update(roi=np.array(roi, float), r_px=np.nan if r_px is None else r_px)
    return None if res is None else (*res["det"], res["p_cam"])


def _save_miss(f, gem, miss, n):
    """A spot the Gemini missed: the raw pair and the search region to logs/ (copied back to the Mac by onboard.sh), plus
    a picture: left image with the search region | right image."""
    import imageio
    from albert.gemini_camera import stretch
    LOGS = ROOT.parent / "logs"; LOGS.mkdir(exist_ok=True)
    np.savez_compressed(LOGS / f"calib_gemini_miss_{n}.npz", L=f.L, R=f.R, **miss)
    view = np.stack([stretch(f.L)] * 3, -1)
    if "roi" in miss:
        x0, y0, x1, y1 = [int(np.clip(v, 0, d - 1)) for v, d in zip(miss["roi"], (640, 480, 640, 480))]
        view[[y0, y1], x0:x1 + 1] = (0, 120, 255); view[y0:y1 + 1, [x0, x1]] = (0, 120, 255)
    diff = np.stack([stretch(f.R)] * 3, -1)
    imageio.imwrite(LOGS / "calibration_mask_gemini.png", np.hstack([view, diff]))


def main():
    graceful_signals()
    try:
        _main()
    except KeyboardInterrupt:
        print("\nstopped (Ctrl+C)")


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    p.add_argument("--supported", action="store_true", help="confirms Albert hangs from its gantry (joint control turns balancing off)")
    p.add_argument("--refit", default=None, help="redo the fit from a saved calibration_spots_*.json (no robot)")
    p.add_argument("--gemini", action="store_true", help="calibrate the Gemini 335 (left infrared camera) instead of the head camera")
    p.add_argument("--ir-exposure", type=int, default=3000, help="--gemini: us (the ball is still: a longer exposure is fine)")
    p.add_argument("--ir-gain", type=int, default=None)
    p.add_argument("--poses", action="store_true", help="--gemini: the arm moves the levelled blade to 12 poses and the ball "
                   "rests on its centre at each (albert/gemini_poses.py): fixes the camera's tilt and the stereo's depth bias")
    p.add_argument("--ir-polarity", type=int, default=1, choices=(1, -1), help="--gemini: ball brighter (1) / darker (-1)")
    a = p.parse_args()
    if a.gemini and a.sim:
        sys.exit("--gemini: on Albert only")
    if a.refit:
        refit(a.refit); return
    if a.sim:
        from albert.sim_robot import SimAlbert
        robot = SimAlbert(seed=1)
    else:
        if not a.supported:
            sys.exit("Hang Albert from its gantry, then run again with --supported.")
        from menlo.asimov import Robot
        robot = Robot().connect("udp" if a.gemini else "hybrid")
        if not a.gemini and not robot.has("camera"):
            sys.exit("this connection carries no camera: use hybrid or livekit")
    a.gem = None
    if a.gemini:
        from albert.gemini_camera import CALIB_FILE_GEMINI, GeminiCamera
        gcam = GeminiCamera(a.ir_exposure, a.ir_gain)
        seed = CameraModel.from_json(json.loads(CALIB_FILE_GEMINI.read_text()))
        seed.lens = gcam.lens()
        a.gem = (gcam, seed, a.ir_polarity)
        print(f"Gemini 335: exposure {gcam.exposure_us} us, gain {gcam.gain}; starting from the pose in {CALIB_FILE_GEMINI.name}")
    ball = BALL_WHITE if BALL == "white" else BALL_ORANGE
    kin = Kinematics()
    with robot, BalanceOnExit(robot):
        s = robot.get_state()
        if getattr(s, "faulted", False):
            sys.exit("Albert reports a fault: not moving.")
        take_joints(robot)
        start = safe_pose(robot.get_state().joint_pos)
        axis = (1.0, 0.0, 0.0) if a.gem is None else a.gem[1]._cam()[0][:, 2]
        hold = look_pose(robot.get_state(), HOME, sim=a.sim, kin=kin, axis=axis)
        if not a.sim:
            hold = with_stance(hold)  # Albert's own standing poses tip over under joint control
            input("Rope TAUT (carrying part of Albert's weight), E-Stop in reach. Enter: legs to the centred stance, arm home ")
        try:
            if a.sim:
                _calibrate(a, robot, kin, ball, start, hold)
            else:
                # gantry: the arm forward tips the hanging body ~10 deg; a trip goes straight to Menlo's balance controller
                with TiltGuard(robot, on_trip=lambda: to_balance(robot), max_extra=15.0, max_abs=25.0):
                    _calibrate(a, robot, kin, ball, start, hold)
        except KeyboardInterrupt:
            print("\ninterrupted: back to Menlo's balance controller")
            hand_back(robot)
            raise
    if not a.sim:
        print("done: Albert is under Menlo's balance controller")


def load_lens(sim=False):
    """Albert's lens calibration (albert/calibrate_lens.py), or None: the simulated camera is an ideal pinhole."""
    f = ROOT / "camera_intrinsics.json"
    if sim or not f.exists():
        return None
    return json.loads(f.read_text())


def robust_fit(width, height, samples, truth, min_keep=7, lens=None, params0=None):
    """Fit the camera; while one spot is far off the others (> 3x the median error and > 6 mm: the ball rolled, a hand, the
    wrong spot), drop it and refit, keeping at least min_keep spots. Prints every spot's error."""
    samples, truth = list(samples), list(truth)
    while True:
        cam = CameraModel(width, height, None if params0 is None else np.array(params0, float), lens=lens)
        mean_px, max_px = cam.fit(samples)
        errs = []
        for (px, _, _, _), (u, w, bc, bR, hp, hR) in zip(samples, truth):
            est = cam.ball_on_blade(px, hp, hR, bc, bR)
            errs.append(np.hypot(est[0] - u, est[1] - w) * 1000 if est is not None else np.inf)
        errs = np.array(errs)
        k = int(np.argmax(errs))
        if len(samples) > min_keep and errs[k] > max(6.0, 3 * np.median(errs)):
            u, w = truth[k][0], truth[k][1]
            print(f"  spot u={100*u:+.0f} w={100*w:+.0f} cm is {errs[k]:.0f} mm off (median {np.median(errs):.1f} mm): dropped, refit")
            del samples[k], truth[k]
            continue
        print("  per-spot error (mm): " + ", ".join(f"({100*t[0]:+.0f},{100*t[1]:+.0f}) {e:.1f}" for t, e in zip(truth, errs)))
        return cam, mean_px, max_px, list(errs), samples, truth


def refit(path):
    """Redo the fit from saved spots (no robot); writes albert/camera_calibration.json if it passes."""
    j = json.loads(Path(path).read_text())
    samples, truth = [], []
    for sp in j["spots"]:
        hp, hR, bc, bR = (np.array(sp[k]) for k in ("hp", "hR", "bc", "bR"))
        samples.append((np.array(sp["px"]), np.array(sp["P"]), hp, hR)); truth.append((sp["u"], sp["w"], bc, bR, hp, hR))
    sim = "_sim" in Path(path).name  # simulated spots never touch Albert's calibration
    lens = load_lens(sim)
    cam, mean_px, max_px, errs, samples, truth = robust_fit(j["width"], j["height"], samples, truth, lens=lens)
    ok = np.mean(errs) <= 10.0
    target = CALIB_FILE_SIM if sim else CALIB_FILE
    out = target if ok else target.with_name(target.stem + "_rejected.json")
    prev = json.loads(target.read_text()) if target.exists() else {}
    if ok and target.exists() and not sim:  # the calibration it replaces
        hist = ROOT / "calibration_history"; hist.mkdir(exist_ok=True)
        (hist / f"camera_calibration_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(target.read_text())
    out.write_text(json.dumps(dict(cam.to_json(), ball=prev.get("ball", BALL_WHITE), level_deg=prev.get("level_deg"),
                                   reproj_px=[mean_px, max_px], spot_err_mm=float(np.mean(errs)), spots=Path(path).name), indent=1))
    print(f"refit on {len(samples)} spots{' with the lens calibration' if lens else ''}: {np.mean(errs):.1f} mm mean, "
          f"{np.max(errs):.1f} mm max, reprojection {mean_px:.1f} px mean (before: {prev.get('spot_err_mm', float('nan')):.1f} mm) -> {out}")


def _calibrate(a, robot, kin, ball, start, hold):
    if True:
        print("moving the arm to the home pose and the head towards the paddle (3 s)")
        if a.sim:
            robot.set_joints(hold, duration=3.0)
        else:  # the arm sags a little under the paddle: do not wait for a tight tolerance. The stance needs the training
            # gains (KP, KD): with Edge's own, softer ones the legs give and the hanging body tipped to 19-20 deg (2026-11-22)
            robot.set_joints(hold, duration=3.0, wait=False, kp=KP, kd=KD)
            time.sleep(3.5)
            # level the blade for the body's actual lean (the stance and the rope tilt Albert by up to ~15 deg; a tilted blade
            # lets the ball roll off its spot), then aim the head again
            from albert.common import level_dq
            kin_l = Kinematics()
            for _ in range(4):
                st = robot.get_state()
                q = fw_to_mjcf(np.array(st.joint_pos)[ARM_IDX])
                dq, tilt = level_dq(kin_l, q, st.quat, st.joint_pos[WAIST_IDX])
                hold[ARM_IDX] = mjcf_to_fw(np.asarray(fw_to_mjcf(hold[ARM_IDX])) + dq)
                robot.set_joints(hold, duration=0.8, wait=False, kp=KP, kd=KD); time.sleep(1.2)
            st = robot.get_state()
            q = fw_to_mjcf(np.array(st.joint_pos)[ARM_IDX]); _, tilt = level_dq(kin_l, q, st.quat, st.joint_pos[WAIST_IDX])
            axis = (1.0, 0.0, 0.0) if a.gem is None else a.gem[1]._cam()[0][:, 2]
            hold[NECK_YAW_IDX], hold[NECK_PITCH_IDX] = look_at(kin_l, q, waist=hold[WAIST_IDX], base_quat=st.quat, axis_in_head=axis)
            robot.set_joints(hold, duration=0.8, wait=False, kp=KP, kd=KD); time.sleep(1.2)
            print(f"  blade levelled: {tilt:.1f} deg left (body lean {lean_deg(st):.1f} deg)", flush=True)
            import imageio
            for _ in range(50):
                f = (a.gem[0] if a.gem else robot.camera).latest()
                if f is not None:
                    break
                time.sleep(0.1)
            if a.gem:
                from albert.gemini_camera import stretch
                LOGS = ROOT.parent / "logs"; LOGS.mkdir(exist_ok=True)
                imageio.imwrite(LOGS / "calibration_view_gemini.png", np.hstack([stretch(f.L), stretch(f.R)]))
                print(f"  Gemini view (grey level {f.L.mean():.0f}/255; left | right, contrast-stretched) in "
                      f"{LOGS / 'calibration_view_gemini.png'}")
            else:
                imageio.imwrite(ROOT / "calibration_view.png", debug_image(f.to_numpy(), ball))
                print(f"  head-camera view saved to {ROOT / 'calibration_view.png'} (blue = paddle found)")
            level = None
        if a.gem and a.poses:
            from albert.gemini_poses import run_poses
            run_poses(a, robot, kin, ball, hold)
            hand_back(robot)
            return
        samples, truth, last, stereo, head_px = [], [], None, [], []
        for k, (u, w) in enumerate(SPOTS, 1):  # k: the number printed next to the spot on the sheet (spots_template)
            print(f"spot {k} of {len(SPOTS)} (u={100*u:+.0f} cm, w={100*w:+.0f} cm): ball on spot {k}")
            snap, last = snapshot(robot, kin, ball, sim_spot=(u, w) if a.sim else None, hold=hold, gem=a.gem)
            if snap is None:
                print("  ball not detected: skipped"); continue
            px, (hp, hR), (bc, bR), det = snap
            if a.gem:
                stereo.append(np.asarray(det[3])); head_px.append(det[4] if len(det) > 4 else None)
                print(f"  found at ({px[0]:.1f}, {px[1]:.1f}) px, radius {det[2]:.1f} px, {100 * det[3][2]:.1f} cm from the camera")
            P = bc + bR @ np.array([u, w, 0.005 + 0.020])
            samples.append((px, P, hp, hR)); truth.append((u, w, bc, bR, hp, hR))
        if len(samples) < 5:
            sys.exit(f"only {len(samples)} detections: check the lighting and the ball thresholds (see "
                     + ("logs/calibration_mask_gemini.png and logs/calib_gemini_miss_*.npz)" if a.gem else "calibration_mask.png)"))
        frame = last.to_numpy() if last is not None else None
        if a.gem:
            _finish_gemini(a, samples, truth, stereo, frame, head_px)
            hand_back(robot)
            return
        # every spot, so a fit can be redone without the robot: python -m albert.calibrate_camera --refit <file>
        spots_file = ROOT / ("calibration_spots_sim.json" if a.sim else f"calibration_spots_{time.strftime('%Y%m%d_%H%M%S')}.json")
        spots_file.write_text(json.dumps(dict(width=frame.shape[1], height=frame.shape[0], spots=[
            dict(u=u, w=w, px=np.asarray(px).tolist(), P=np.asarray(P).tolist(), hp=np.asarray(hp).tolist(), hR=np.asarray(hR).tolist(),
                 bc=np.asarray(bc).tolist(), bR=np.asarray(bR).tolist())
            for (px, P, _, _), (u, w, bc, bR, hp, hR) in zip(samples, truth)])))
        print(f"  spots saved to {spots_file}")
        cam, mean_px, max_px, errs, samples, truth = robust_fit(frame.shape[1], frame.shape[0], samples, truth, lens=load_lens(a.sim))
        out = CALIB_FILE_SIM if a.sim else CALIB_FILE
        if np.mean(errs) > 10.0:  # the ball was moving, held, or not on the spots
            out = out.with_name(out.stem + "_rejected.json")
            print(f"  fit rejected ({np.mean(errs):.0f} mm): was the ball resting, hands away, on the right spots?")
        out.write_text(json.dumps(dict(cam.to_json(), ball=ball, level_deg=None if a.sim else level, reproj_px=[mean_px, max_px],
                                              spot_err_mm=float(np.mean(errs))), indent=1))
        print(f"camera fitted on {len(samples)} spots: reprojection {mean_px:.1f} px mean, {max_px:.1f} px max; "
              f"ball position error {np.mean(errs):.1f} mm mean, {np.max(errs):.1f} mm max -> {out}")
        if frame is not None:
            import imageio
            imageio.imwrite(ROOT / ("calibration_mask_sim.png" if a.sim else "calibration_mask.png"), debug_image(frame, ball))
        hand_back(robot)  # the legs stay in the stance until Menlo's controller takes over


def _finish_gemini(a, samples, truth, stereo, frame, head_px=None):
    """--gemini: fit the left camera's pose (lens known), check it against the stereo positions, write the calibration;
    then compare with the head camera, which saw the same spots (_compare_head_camera)."""
    head_px = head_px or [None] * len(samples)
    from albert.gemini_camera import CALIB_FILE_GEMINI
    gcam, seed = a.gem[:2]
    spots_file = ROOT / f"calibration_spots_gemini_{time.strftime('%Y%m%d_%H%M%S')}.json"
    spots_file.write_text(json.dumps(dict(width=gcam.width, height=gcam.height, spots=[
        dict(u=u, w=w, px=np.asarray(px).tolist(), P=np.asarray(P).tolist(), hp=np.asarray(hp).tolist(), hR=np.asarray(hR).tolist(),
             bc=np.asarray(bc).tolist(), bR=np.asarray(bR).tolist(), p_cam=np.asarray(pc).tolist(),
             px_head=None if hx is None else list(hx))
        for (px, P, _, _), (u, w, bc, bR, hp, hR), pc, hx in zip(samples, truth, stereo, head_px)])))
    print(f"  spots saved to {spots_file}")
    cam, mean_px, max_px, errs, kept, kept_truth = robust_fit(gcam.width, gcam.height, samples, truth, lens=gcam.lens(),
                                                              params0=seed.p)
    # the stereo check: each spot's triangulated position, through the fitted pose, against the arm model's
    Rc, t, _ = cam._cam()
    d3 = [np.linalg.norm(hp + hR @ (t + Rc @ pc) - P) * 1000 for (px, P, hp, hR), pc in zip(samples, stereo)]
    ok = np.mean(errs) <= 6.0
    print(f"camera fitted on {len(kept)} spots: reprojection {mean_px:.1f} px mean, {max_px:.1f} px max; on the blade "
          f"{np.mean(errs):.1f} mm mean, {np.max(errs):.1f} mm max; stereo 3D vs the arm model {np.median(d3):.1f} mm median, "
          f"{np.max(d3):.1f} mm max")
    dang = np.degrees(np.arccos(np.clip((np.trace(seed._cam()[0].T @ Rc) - 1) / 2, -1, 1)))
    print(f"  vs the CAD pose: {dang:.1f} deg, {1000 * np.linalg.norm(t - seed.p[3:6]):.0f} mm")
    out = CALIB_FILE_GEMINI if ok else CALIB_FILE_GEMINI.with_name(CALIB_FILE_GEMINI.stem + "_rejected.json")
    if ok and CALIB_FILE_GEMINI.exists():
        hist = ROOT / "calibration_history"; hist.mkdir(exist_ok=True)
        (hist / f"camera_calibration_gemini_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(CALIB_FILE_GEMINI.read_text())
    out.write_text(json.dumps(dict(cam.to_json(), baseline_m=gcam.baseline, camera=f"{gcam.name} {gcam.serial}, left infrared",
                                   source=f"spots {spots_file.name}", reproj_px=[mean_px, max_px], spot_err_mm=float(np.mean(errs)),
                                   stereo_err_mm=float(np.median(d3))), indent=1))
    print(f"  -> {out}" + ("" if ok else " (rejected: was the ball resting, hands away, on the right spots?)"))
    _compare_head_camera(samples, truth, stereo, head_px, cam)
    if frame is not None:
        import imageio
        from albert.gemini_camera import stretch
        imageio.imwrite(ROOT / "calibration_mask_gemini.png", stretch(frame))


def _compare_head_camera(samples, truth, stereo, head_px, gem_cam):
    """The head camera on the same spots: its current calibration's error on the blade, a refit (printed, not written: run
    calibrate_camera without --gemini for that), and where the Gemini's stereo points land in its image."""
    idx = [i for i, h in enumerate(head_px) if h is not None]
    if not CALIB_FILE.exists():
        return
    print(f"head camera: ball seen at {len(idx)} of {len(samples)} spots")
    if len(idx) < 3:
        if _HEAD:
            print(f"  last miss: {_HEAD.get('why')}" + (f"; its view in {_HEAD['saved']}" if _HEAD.get("saved") else ""))
        return
    calib = json.loads(CALIB_FILE.read_text())
    hc = CameraModel.from_json(calib)
    errs, reproj = [], []
    Rg, tg, _ = gem_cam._cam()
    for i in idx:
        u, w, bc, bR, hp, hR = truth[i]
        est = hc.ball_on_blade(head_px[i], hp, hR, bc, bR)
        errs.append(np.hypot(est[0] - u, est[1] - w) * 1000 if est is not None else np.nan)
        z_world = hp + hR @ (tg + Rg @ stereo[i])  # the Gemini's stereo point -> the head camera's image
        px, depth = hc.project(z_world, hp, hR)
        if px is not None and depth > 0:
            reproj.append(np.hypot(px[0] - head_px[i][0], px[1] - head_px[i][1]))
    print(f"  its calibration ({calib.get('source', CALIB_FILE.name)}): on the blade {np.nanmean(errs):.1f} mm mean, "
          f"{np.nanmax(errs):.1f} mm max")
    if reproj:
        print(f"  the Gemini's stereo points in its image: {np.median(reproj):.1f} px median off, {np.max(reproj):.1f} max "
              f"(ball radius ~{np.median([head_px[i][2] for i in idx]):.0f} px)")
    if len(idx) >= 5:
        hs = [(np.array(head_px[i][:2]), samples[i][1], samples[i][2], samples[i][3]) for i in idx]
        ht = [truth[i] for i in idx]
        ref, mpx, _, e2, _, _ = robust_fit(hc.w, hc.h, hs, ht, min_keep=min(5, len(idx)), lens=load_lens(), params0=hc.p)
        Rh0, th0, _ = hc._cam(); Rh1, th1, _ = ref._cam()
        dang = np.degrees(np.arccos(np.clip((np.trace(Rh0.T @ Rh1) - 1) / 2, -1, 1)))
        print(f"  refit on these spots: {np.mean(e2):.1f} mm mean on the blade, {mpx:.1f} px; it moves {dang:.1f} deg, "
              f"{1000 * np.linalg.norm(th1 - th0):.0f} mm from its calibration (not written)")


if __name__ == "__main__":
    main()
