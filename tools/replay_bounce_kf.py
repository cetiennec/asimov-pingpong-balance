"""Replay a bounce run's 3D detections through the ball predictor (BallKF3D, as run_policy feeds it) offline, to see which
detections it rejects and why: the innovation (detection - prediction at its capture time) in the blade's axes and along /
across the camera ray, the gate distance, the predicted height, and the time since the last predicted impact.

Uses <run>.jsonl (joint states: the blade and the head at each control tick and capture time), <run>.csv (the control ticks)
and <run>_frames.csv (each frame's capture time and 3D detection). The detection covariance is rebuilt from the ray (as
ball_camera.ball_3d does, --det-noise 8 1.2). The replay restarts the predictor where run_policy did (at each catch's end).

    python -m tools.replay_bounce_kf logs/onboard/B10                     # summary + the rejected detections
    python -m tools.replay_bounce_kf logs/onboard/B10 --set restitution=0.8 gate=4.5 --offset 0.0
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json

import numpy as np

from albert.ball_camera import CameraModel
from albert.common import ARM_IDX, ARM_SIGN, NECK_PITCH_IDX, NECK_YAW_IDX, WAIST_IDX, BounceObsBuilder, Kinematics, fw_to_mjcf, load_calibration
from asimov_pp.estimator import KF3_PARAMS, BallKF3D
from asimov_pp.model import BALL_R, BLADE_HT, BLADE_R
from asimov_pp.env import DT


def load(run):
    states = {}
    with open(run + ".jsonl") as f:
        for line in f:
            if '"kind": "state"' not in line[:80]:
                continue
            d = json.loads(line)
            states[d["received_at"]] = (np.array([j["pos"] for j in d["joints"]]), np.array([j["vel"] or 0.0 for j in d["joints"]]),
                                        d.get("quat") or (1, 0, 0, 0))
    ticks = [float(r["t_state"]) for r in csv.DictReader(open(run + ".csv"))]
    frames = list(csv.DictReader(open(run + "_frames.csv")))
    return states, ticks, frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="logs/onboard/B10 (no extension)")
    p.add_argument("--set", nargs="*", default=[], help="BallKF3D parameters, e.g. restitution=0.8 gate=4.5")
    p.add_argument("--offset", type=float, default=None, help="shift every capture time by (this - the run's offset) s: "
                   "the run's t_capture already has its offset in; --offset is the change, e.g. 0.01 = 10 ms later")
    p.add_argument("--tilt", type=float, nargs=2, default=(0.0, 0.0), metavar=("ABOUT_U", "ABOUT_W"),
                   help="turn the arm model's blade by these angles (deg, about its own u and w axes) for the predictor: a flat "
                   "error of the arm model, to find the one that fits the detections best")
    p.add_argument("--det-noise", type=float, nargs=2, default=(8.0, 1.2))
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    states, ticks, frames = load(a.run)
    st_t = sorted(states)
    cam = CameraModel.from_json(load_calibration())
    fx = cam._intr(cam.p[6])[0]
    params = dict(KF3_PARAMS)
    for kv in a.set:
        k, v = kv.split("="); params[k] = float(v)
    obs = BounceObsBuilder(Kinematics())
    obs.kf = BallKF3D(dt=DT, **params)
    if any(a.tilt):  # the predictor sees the blade turned by the flat error (the camera geometry is unchanged)
        from scipy.spatial.transform import Rotation
        T = Rotation.from_rotvec(np.radians([a.tilt[0], a.tilt[1], 0.0])).as_matrix()  # in the blade's own axes
        bf = obs.kin.blade_frame
        obs.kin.blade_frame = lambda: (lambda c_R: (c_R[0], c_R[1] @ T))(bf())
    kin_cam = Kinematics()
    shift = a.offset or 0.0

    def state(t):
        return states[st_t[max(0, bisect.bisect_right(st_t, t) - 1)]]

    rows, ti, mode_prev, catch = [], 0, "wait", 0
    lost, span = {}, {}  # catch -> when run_policy's loss test would end it (replayed predictor); the run's own catch times
    for fr in frames:
        t_now = float(fr["t"])
        while ti < len(ticks) and ticks[ti] <= t_now:  # control ticks up to this frame's use
            q, qd, quat = state(ticks[ti])
            obs.tick(ticks[ti], fw_to_mjcf(q[ARM_IDX]), quat, q[WAIST_IDX], qd[ARM_IDX] / ARM_SIGN)
            ti += 1
        mode = fr["mode"]  # logged after this tick's decision: a catch that ends here was still on when this frame came in
        in_catch = mode_prev != "wait"
        if mode != "wait" and not in_catch:
            catch += 1
            span[catch] = t_now
        mode_prev = mode
        if in_catch and mode == "wait":
            def end(c=catch, t1=t_now):  # run_policy: the predictor starts again from the next drop
                obs.kf.reset(); span[c] = (span[c], t1)
        else:
            end = None
        if fr["det_z"] in ("", "nan"):
            if end: end()
            continue
        t_cap = float(fr["t_capture"]) + shift
        z = np.array([float(fr["det_x"]), float(fr["det_y"]), float(fr["det_z"])])
        q, _, quat = state(t_cap)
        kin_cam.update(fw_to_mjcf(q[ARM_IDX]), waist=q[WAIST_IDX], neck_yaw=q[NECK_YAW_IDX], neck_pitch=q[NECK_PITCH_IDX], base_quat=quat)
        o, _ = cam.ray((640.0, 360.0), *kin_cam.head_pose())
        rho = float(np.linalg.norm(z - o)); d = (z - o) / rho
        s_lat, s_rng = rho * a.det_noise[0] / fx, rho * rho * a.det_noise[1] / (fx * BALL_R)
        R3 = s_lat ** 2 * (np.eye(3) - np.outer(d, d)) + s_rng ** 2 * np.outer(d, d)
        prior = obs.kf.state_at(t_cap) if obs.kf.x is not None else None
        n_imp0 = obs.kf.n_impacts
        acc = obs.kf.measure(t_cap, z, R3)
        if in_catch and catch not in lost:  # run_policy's loss test, right after the measurement (the 0.5 s unseen one aside)
            x, hh = obs.ball(), obs.height()
            why = ("reset" if x is None else "off the blade" if (np.hypot(*x[:2]) > BLADE_R - 0.5 * BALL_R and hh[0] < 0.02)
                   else "below the blade" if hh[0] < -0.03 else "too high" if hh[0] > 0.4 else None)
            if why:
                lost[catch] = (t_now, why)
        if end: end()
        if not in_catch or prior is None:
            continue
        x, P = prior
        y = z - x[:3]
        _, R_b = kin_cam.blade_frame()
        S = P[:3, :3] + R3
        rows.append(dict(catch=catch, t=t_cap, acc=acc, log_acc=fr["accepted"] == "True", d2=float(y @ np.linalg.solve(S, y)),
                         y_blade=R_b.T @ y, y_ray=float(d @ y), y_lat=float(np.linalg.norm(y - (d @ y) * d)),
                         h=float(R_b[:, 2] @ (x[:3] - kin_cam.blade_frame()[0])) - BALL_R - BLADE_HT, vz=float(x[5]),
                         s_ray=float(np.sqrt(d @ S @ d))))
    acc = np.array([r["acc"] for r in rows]); log = np.array([r["log_acc"] for r in rows])
    resets, run_ = 0, 0  # 3 rejections in a row reset the predictor: run_policy then ends the catch (ball lost)
    for r in rows:
        run_ = 0 if r["acc"] else run_ + 1
        resets += run_ == params["reset_after"]
    print(f"{a.run}: {len(rows)} detections in catches, replay accepts {acc.sum()} ({100 * acc.mean():.0f} %), the run accepted "
          f"{log.sum()}; replay = run on {np.mean(acc == log) * 100:.0f} %; resets {resets}, accepted innovation rms "
          f"{100 * np.sqrt(np.mean([np.sum(r['y_blade'] ** 2) for r in rows if r['acc']])):.1f} cm; catches the loss test ends "
          f"before the run did: {sum(1 for c, (t0_, t1_) in span.items() if isinstance(span[c], tuple) and c in lost and lost[c][0] < t1_ - 0.06)}"
          f"/{sum(isinstance(v, tuple) for v in span.values())}"
          + "\n  loss test vs the run's catch end (s from the catch start: run / replay, - = never in the catch): " + " ".join(
              f"{t1_ - t0_:.2f}/{(lost[c][0] - t0_) if c in lost else float('nan'):.2f}{'' if c not in lost else ' ' + lost[c][1].split()[0]}" for c, v in span.items() if isinstance(v, tuple)
              for t0_, t1_ in [v]) + (f"  [{' '.join(a.set)} offset {shift:+.3f}]" if a.set or shift else ""))
    for name, m in (("accepted", acc), ("rejected", ~acc)):
        if m.sum():
            Y = np.array([r["y_blade"] for r in rows])[m] * 100
            print(f"  {name:8s}: innovation mean (u, w, n) {Y.mean(0).round(1)} cm, rms {np.sqrt((Y ** 2).mean(0)).round(1)} cm; "
                  f"along the ray {100 * np.mean([r['y_ray'] for r, k in zip(rows, m) if k]):+.1f} cm (rms "
                  f"{100 * np.sqrt(np.mean([r['y_ray'] ** 2 for r, k in zip(rows, m) if k])):.1f}), across "
                  f"{100 * np.mean([r['y_lat'] for r, k in zip(rows, m) if k]):.1f} cm; predicted h {100 * np.median([r['h'] for r, k in zip(rows, m) if k]):.1f} cm")
    if not a.quiet:
        print("  rejected: catch, t in catch, predicted h, vz, innovation u w n (cm), along ray / its sd (cm), gate distance")
        t0 = {}
        for r in rows:
            t0.setdefault(r["catch"], r["t"])
            if not r["acc"]:
                print(f"    {r['catch']:2d} {r['t'] - t0[r['catch']]:5.2f} s  h {100 * r['h']:5.1f}  vz {r['vz']:+5.2f}  "
                      f"{np.round(100 * r['y_blade'], 1)}  ray {100 * r['y_ray']:+5.1f} / {100 * r['s_ray']:.1f}  d {np.sqrt(r['d2']):.1f}")


if __name__ == "__main__":
    main()
