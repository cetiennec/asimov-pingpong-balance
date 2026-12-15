"""Gemini 335 calibration across arm poses (`calibrate_camera --supported --gemini --poses`), after reBot B601's method.

The 9-spot calibration has the arm still: one blade pose, an 8 cm patch seen from 40 cm. The image hardly fixes the camera's
tilt there, and the stereo depth is never checked over a range; on 2026-12-15 a ball resting on the blade read +17 mm above
it (GB1), as large as a bounce. Here the arm moves the levelled blade to POSE_OFFSETS (+-4 cm around home, nearer, further,
higher, lower) and the ball rests on the blade's centre at each; no stencil. One fit then solves, from the left image and the
stereo point together:

    camera pose in the head (6)     disparity offset of the stereo (1, px)     where the ball sat on the blade, per pose (2 each)

The ball is placed by hand, so its (u, w) are unknowns with a 1 cm prior; its height above the blade is known. The disparity
offset goes into the calibration's lens ("disp_offset"), which stereo_ball.triangulate applies.

    python -m albert.gemini_poses --refit albert/calibration_poses_gemini_<date>.json     # the fit again, no robot
    python -m albert.gemini_poses --selftest                                            # synthetic poses: the fit recovers them
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# blade-centre offsets from the levelled home pose, world frame (x forward, y left, z up), m
POSE_OFFSETS = [(0, 0, 0), (0.04, 0, 0), (-0.04, 0, 0), (0, 0.04, 0), (0, -0.04, 0), (0, 0, 0.04), (0, 0, -0.04),
                (0.03, 0.03, 0.03), (-0.03, -0.03, -0.03), (0.03, -0.03, -0.03), (-0.03, 0.03, 0.03), (0, 0, 0)]
BALL_H = 0.025          # ball centre above the blade's mid-plane: half thickness 5 mm + radius 20 mm
SIG_PX, SIG_LAT, SIG_Z, SIG_UW = 0.7, 0.0015, 0.004, 0.004


def blade_pose_ik(kin, q0, c_target, base_quat, waist, lo, hi, iters=40):
    """Arm joints (MJCF, 5) that put the blade centre at c_target (world) with its normal vertical. Damped least squares on
    the model's finite-difference Jacobian. Returns (q, centre error m, tilt deg)."""
    def resid(q):
        kin.update(q, waist=waist, base_quat=base_quat)
        c, R = kin.blade_frame()
        return np.r_[c - c_target, 0.3 * (R[:, 2] - [0.0, 0.0, 1.0])], R
    q = np.array(q0, float)
    for _ in range(iters):
        r, R = resid(q)
        if np.linalg.norm(r[:3]) < 5e-4 and np.linalg.norm(r[3:]) < 0.3 * 0.005:
            break
        J = np.zeros((6, 5))
        for j in range(5):
            dq = np.zeros(5); dq[j] = 1e-4
            J[:, j] = (resid(q + dq)[0] - r) / 1e-4
        step = np.linalg.lstsq(np.vstack([J, 0.02 * np.eye(5)]), np.r_[-r, np.zeros(5)], rcond=None)[0]
        q = np.clip(q + np.clip(step, -0.1, 0.1), lo, hi)
    r, R = resid(q)
    return q, float(np.linalg.norm(r[:3])), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def _model(params, S, lens, B):
    """Residuals: 2D reprojection, stereo point (with the disparity offset) vs the arm's, and the (u, w) prior."""
    Rc = Rotation.from_rotvec(params[:3]).as_matrix(); t = params[3:6]; d0 = params[6]
    f, cx, cy = lens["fx"], lens["cx"], lens["cy"]
    out = []
    for i, s in enumerate(S):
        u, w = params[7 + 2 * i: 9 + 2 * i]
        P = s["bc"] + s["bR"] @ np.array([u, w, BALL_H])
        pc = Rc.T @ (s["hR"].T @ (P - s["hp"]) - t)
        px = f * pc[:2] / pc[2] + [cx, cy]
        ps = s["p_cam"]
        if ps is not None:
            Z = f * B / (f * B / ps[2] + d0)
            out += list((ps * Z / ps[2] - pc) / [SIG_LAT, SIG_LAT, SIG_Z])
        out += list((px - s["px"]) / SIG_PX) + [u / SIG_UW, w / SIG_UW]
    return np.array(out)


def fit_poses(S, lens, B, p0):
    """S: list of dict(px, p_cam, hp, hR, bc, bR) (arrays). p0: the starting camera params (rotvec, t). Returns
    (params (rotvec, t), d0 px, (u, w) per pose, report dict)."""
    x0 = np.r_[np.asarray(p0[:6], float), 0.0, np.zeros(2 * len(S))]
    r = least_squares(_model, x0, args=(S, lens, B), loss="soft_l1", f_scale=2.0)
    x = r.x
    return x[:6], float(x[6]), x[7:].reshape(-1, 2), heights(S, lens, B, x[:6], x[6], x[7:].reshape(-1, 2))


def heights(S, lens, B, p6, d0, uw=None):
    """Per pose: the stereo ball's height above the blade (mm, 0 = resting as it should) and the reprojection error (px)."""
    Rc = Rotation.from_rotvec(p6[:3]).as_matrix(); t = np.asarray(p6[3:6])
    f, cx, cy = lens["fx"], lens["cx"], lens["cy"]
    h, rp = [], []
    for i, s in enumerate(S):
        if s["p_cam"] is not None:
            ps = s["p_cam"]; Z = f * B / (f * B / ps[2] + d0); z = s["hp"] + s["hR"] @ (t + Rc @ (ps * Z / ps[2]))
            h.append(1000 * (s["bR"][:, 2] @ (z - s["bc"]) - BALL_H))
        u, w = uw[i] if uw is not None else (0.0, 0.0)
        P = s["bc"] + s["bR"] @ np.array([u, w, BALL_H])
        pc = Rc.T @ (s["hR"].T @ (P - s["hp"]) - t)
        rp.append(float(np.linalg.norm(f * pc[:2] / pc[2] + [cx, cy] - s["px"])))
    return dict(height_mm=np.array(h), reproj_px=np.array(rp))


def _load(path):
    j = json.loads(Path(path).read_text())
    S = [{k: (np.array(v) if v is not None and k != "offset" else v) for k, v in s.items()} for s in j["poses"]]
    return j, S


def finish(j, S, out_file, prev_calib):
    """Fit, report, write the calibration (the previous one into calibration_history/)."""
    lens, B = j["lens"], j["baseline_m"]
    p_prev = np.asarray(prev_calib["params"][:6], float)
    # a pose whose ball is far from where the arm put the blade centre (> 30 px, ~3 cm: placed off centre, or another blob)
    rp0 = heights(S, lens, B, p_prev, 0.0)["reproj_px"]
    keep = [i for i in range(len(S)) if rp0[i] <= 30.0]
    for i in range(len(S)):
        if i not in keep:
            print(f"  pose {i + 1}: ball {rp0[i]:.0f} px from the blade centre: dropped")
    S = [S[i] for i in keep]
    d_prev = prev_calib.get("lens", {}).get("disp_offset", 0.0)
    before = heights(S, lens, B, p_prev, d_prev)
    p6, d0, uw, after = fit_poses(S, lens, B, p_prev)
    dang = np.degrees(np.linalg.norm((Rotation.from_rotvec(p6[:3]) * Rotation.from_rotvec(p_prev[:3]).inv()).as_rotvec()))
    print(f"{len(S)} poses. Stereo ball height above the blade, mm (0 = resting): before {np.median(before['height_mm']):+.1f} "
          f"median, {np.min(before['height_mm']):+.1f}..{np.max(before['height_mm']):+.1f}; after {np.median(after['height_mm']):+.1f}, "
          f"{np.min(after['height_mm']):+.1f}..{np.max(after['height_mm']):+.1f}")
    print(f"  reprojection {np.mean(after['reproj_px']):.1f} px mean, {np.max(after['reproj_px']):.1f} max; disparity offset "
          f"{d0:+.2f} px; ball placed {1000 * np.median(np.hypot(*uw.T)):.0f} mm from the centre (median); camera moved "
          f"{dang:.1f} deg, {1000 * np.linalg.norm(p6[3:] - p_prev[3:]):.0f} mm from the current calibration")
    for i, (s, hb, ha, e) in enumerate(zip(S, before["height_mm"], after["height_mm"], after["reproj_px"])):
        print(f"    pose {i + 1:2d} {np.round(100 * np.asarray(s['offset']), 0)} cm: height {hb:+6.1f} -> {ha:+5.1f} mm, "
              f"reprojection {e:.1f} px, ball at ({1000 * uw[i, 0]:+.0f}, {1000 * uw[i, 1]:+.0f}) mm")
    ok = np.max(np.abs(after["height_mm"])) < 8.0 and np.mean(after["reproj_px"]) < 3.0
    calib = dict(prev_calib)
    calib["params"] = [*map(float, p6), float(prev_calib["params"][6])]
    calib["lens"] = dict(lens, disp_offset=d0)
    calib.update(source=f"poses {Path(j['file']).name}", poses_height_mm=[float(np.median(after["height_mm"])),
                 float(np.max(np.abs(after["height_mm"])))], reproj_px=[float(np.mean(after["reproj_px"])), float(np.max(after["reproj_px"]))])
    target = out_file if ok else out_file.with_name(out_file.stem + "_rejected.json")
    if ok and out_file.exists():
        hist = out_file.parent / "calibration_history"; hist.mkdir(exist_ok=True)
        (hist / f"{out_file.stem}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(out_file.read_text())
    target.write_text(json.dumps(calib, indent=1))
    print(f"  -> {target}" + ("" if ok else " (rejected: a height still off by 8 mm or more, or a poor reprojection)"))
    return ok


def run_poses(a, robot, kin, ball, hold):
    """On Albert (calibrate_camera --gemini --poses): the blade to each pose, the ball on its centre, one detection each."""
    from albert.calibrate_camera import snapshot
    from albert.common import ARM_IDX, KD, KP, WAIST_IDX, fw_to_mjcf, level_dq, mjcf_to_fw
    from albert.common import Kinematics
    from albert.gemini_camera import CALIB_FILE_GEMINI
    from asimov_pp.model import ARM_JOINTS
    gcam, seed = a.gem[:2]
    kin_ik = Kinematics()
    lo = np.array([kin_ik.m.jnt_range[kin_ik.m.joint(j).id][0] for j in ARM_JOINTS]) * 0.97
    hi = np.array([kin_ik.m.jnt_range[kin_ik.m.joint(j).id][1] for j in ARM_JOINTS]) * 0.97
    st = robot.get_state()
    q_home = fw_to_mjcf(np.array(hold[ARM_IDX]))
    kin_ik.update(q_home, waist=st.joint_pos[WAIST_IDX], base_quat=st.quat)
    c_home = kin_ik.blade_frame()[0].copy()
    rows = []
    frames_dir = Path(CALIB_FILE_GEMINI).parent.parent / "logs" / f"calib_poses_{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"{len(POSE_OFFSETS)} blade poses, +-4 cm around home, blade level: put the ball on the blade's CENTRE each time "
          "(no stencil; a pen dot at the centre helps)")
    for i, off in enumerate(POSE_OFFSETS, 1):
        st = robot.get_state()
        q, err, tilt = blade_pose_ik(kin_ik, q_home, c_home + np.asarray(off), st.quat, st.joint_pos[WAIST_IDX], lo, hi)
        if err > 0.005 or tilt > 1.5:
            print(f"pose {i}: out of reach ({1000 * err:.0f} mm, {tilt:.1f} deg): skipped"); continue
        hold[ARM_IDX] = mjcf_to_fw(q)
        robot.set_joints(hold, duration=2.0, wait=False, kp=KP, kd=KD); time.sleep(2.5)
        for _ in range(2):  # level again for the arm's sag under the paddle
            st = robot.get_state()
            dq, tilt = level_dq(Kinematics(), fw_to_mjcf(np.array(st.joint_pos)[ARM_IDX]), st.quat, st.joint_pos[WAIST_IDX])
            hold[ARM_IDX] = mjcf_to_fw(np.asarray(fw_to_mjcf(hold[ARM_IDX])) + dq)
            robot.set_joints(hold, duration=0.6, wait=False, kp=KP, kd=KD); time.sleep(0.9)
        print(f"pose {i} of {len(POSE_OFFSETS)} (blade {100 * off[0]:+.0f} {100 * off[1]:+.0f} {100 * off[2]:+.0f} cm, "
              f"{tilt:.1f} deg from level): ball on the blade's centre", flush=True)
        snap, fr = snapshot(robot, kin, ball, hold=hold, gem=a.gem)
        if snap is None:
            print("  ball not found: skipped"); continue
        px, (hp, hR), (bc, bR), det = snap
        if fr is not None and hasattr(fr, "L"):  # the pair, to redo the stereo matching offline (logs: the room is in it)
            frames_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(frames_dir / f"pose_{i:02d}.npz", L=fr.L, R=fr.R, px=np.asarray(px), r_px=float(det[2]))
        rows.append(dict(offset=list(off), px=list(map(float, px)), p_cam=np.asarray(det[3]).tolist(), hp=hp.tolist(),
                         hR=hR.tolist(), bc=bc.tolist(), bR=bR.tolist()))
        print(f"  found at ({px[0]:.1f}, {px[1]:.1f}) px, {100 * det[3][2]:.1f} cm from the camera")
    hold[ARM_IDX] = mjcf_to_fw(q_home)
    robot.set_joints(hold, duration=2.0, wait=False, kp=KP, kd=KD); time.sleep(2.2)
    if len(rows) < 6:
        print(f"only {len(rows)} poses: no fit"); return
    path = Path(CALIB_FILE_GEMINI).parent / f"calibration_poses_gemini_{time.strftime('%Y%m%d_%H%M%S')}.json"
    j = dict(file=str(path), lens=gcam.lens(), baseline_m=gcam.baseline, poses=rows)
    path.write_text(json.dumps(j))
    print(f"  poses saved to {path}")
    finish(j, _load(path)[1], Path(CALIB_FILE_GEMINI), json.loads(Path(CALIB_FILE_GEMINI).read_text()))


def selftest(seed=0):
    """Synthetic poses around the real geometry: a known camera error (2 deg, 15 mm), a 1.5 px disparity bias, the ball
    placed up to 8 mm off centre, pixel noise; the fit must recover heights within a few mm."""
    from albert.common import HOME, Kinematics
    rng = np.random.default_rng(seed)
    calib = json.loads((Path(__file__).parent / "camera_calibration_gemini.json").read_text())
    lens, B = calib["lens"], calib["baseline_m"]
    f, cx, cy = lens["fx"], lens["cx"], lens["cy"]
    true6 = np.asarray(calib["params"][:6], float)
    wrong6 = true6 + np.r_[rng.normal(0, np.radians(2) / np.sqrt(3), 3), rng.normal(0, 0.015 / np.sqrt(3), 3)]
    d_true = 1.5
    kin = Kinematics(); lo, hi = -np.inf * np.ones(5), np.inf * np.ones(5)
    q_home = np.asarray(HOME, float)
    kin.update(q_home, neck_yaw=-0.70, neck_pitch=-0.28); c_home = kin.blade_frame()[0].copy()
    Rt = Rotation.from_rotvec(true6[:3]).as_matrix(); tt = true6[3:]
    S = []
    for off in POSE_OFFSETS:
        q, err, tilt = blade_pose_ik(kin, q_home, c_home + np.asarray(off), (1, 0, 0, 0), 0.0, lo, hi)
        kin.update(q, neck_yaw=-0.70, neck_pitch=-0.28)
        (hp, hR), (bc, bR) = kin.head_pose(), kin.blade_frame()
        u, w = rng.uniform(-0.003, 0.003, 2)
        P = bc + bR @ np.array([u, w, BALL_H])
        pc = Rt.T @ (hR.T @ (P - hp) - tt)
        xl = f * pc[0] / pc[2] + cx + rng.normal(0, 0.3); yl = f * pc[1] / pc[2] + cy + rng.normal(0, 0.3)
        xr = f * (pc[0] - B) / pc[2] + cx + rng.normal(0, 0.3)
        d = xl - xr - d_true  # the stereo reads this much too little disparity
        Z = f * B / d; ps = np.array([(xl - cx) * Z / f, (yl - cy) * Z / f, Z])
        S.append(dict(offset=off, px=np.array([xl, yl]), p_cam=ps, hp=hp, hR=hR, bc=bc, bR=bR))
        print(f"  pose {np.round(100 * np.asarray(off))}: IK {1000 * err:.1f} mm, {tilt:.2f} deg; ball at ({xl:.0f}, {yl:.0f}) px, "
              f"{100 * Z:.1f} cm")
    before = heights(S, lens, B, wrong6, 0.0)
    p6, d0, uw, after = fit_poses(S, lens, B, wrong6)
    # what balancing uses: the left ray through the ball's pixel meets the blade plane -> (u, w); fitted vs true camera
    Rf = Rotation.from_rotvec(p6[:3]).as_matrix(); tf = p6[3:]
    lat = []
    for s in S:
        ray = Rf @ np.r_[(s["px"] - [cx, cy]) / f, 1.0]; o = s["hp"] + s["hR"] @ tf; dw = s["hR"] @ ray
        n = s["bR"][:, 2]; lam = (n @ (s["bc"] + n * BALL_H - o)) / (n @ dw); hit = o + lam * dw
        rayt = Rt @ np.r_[(s["px"] - [cx, cy]) / f, 1.0]; ot = s["hp"] + s["hR"] @ tt; dt_ = s["hR"] @ rayt
        lt = (n @ (s["bc"] + n * BALL_H - ot)) / (n @ dt_); lat.append(1000 * np.linalg.norm(hit - (ot + lt * dt_)))
    print(f"selftest: position on the blade from the image, fitted vs true camera: {np.round(lat, 1)} mm")
    print(f"selftest: heights before {np.round(before['height_mm'], 1)}")
    print(f"          after  {np.round(after['height_mm'], 1)} mm; disparity offset {d0:+.2f} (true {d_true}); camera "
          f"error left {np.degrees(np.linalg.norm((Rotation.from_rotvec(p6[:3]) * Rotation.from_rotvec(true6[:3]).inv()).as_rotvec())):.2f} deg, "
          f"{1000 * np.linalg.norm(p6[3:] - tt):.1f} mm")
    return np.max(np.abs(after["height_mm"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", help="a saved calibration_poses_gemini_*.json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        m = selftest()
        raise SystemExit(0 if m < 4.0 else f"selftest: heights still off by up to {m:.1f} mm")
    if a.refit:
        from albert.gemini_camera import CALIB_FILE_GEMINI
        j, S = _load(a.refit)
        finish(j, S, Path(CALIB_FILE_GEMINI), json.loads(Path(CALIB_FILE_GEMINI).read_text()))
