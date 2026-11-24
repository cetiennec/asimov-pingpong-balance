"""Bouncing MPC: keeps the ball bouncing on Albert's paddle to a target apex, in simulation. Drop-in for a bounce-stage
policy: BounceMPC(home, target)(obs) -> 5 actions in [-1, 1] (joint-target deltas x 0.03 rad) from the 43-value bounce
observation (asimov_pp/env.py: ball relative to the blade from the 3D predictor, height and normal speed, blade gravity,
IMU, joints, joint speeds, target apex).

Each control step (50 Hz):
1. Forward kinematics of the measured joints (body frame levelled by the accelerometer) gives the blade's centre c, its
   normal n, their Jacobians and the blade's angular velocity; the ball's relative state from the observation becomes a
   position and velocity in that frame (the observation's velocity is relative to the blade point under the ball: the
   blade's rotation, omega x r, is added back).
2. Hit plan. In flight the ball is ballistic: it meets the blade's nominal plane at t_i with velocity v_in at p_i. The
   impact (restitution e, tangential speed relative to the blade kept x k_t, both fitted on sim impacts) must send it up at
   sqrt(2 g H) for the target apex H, and sideways so that it lands back over the blade (x kappa of the offset per bounce)
   after the flight time. That fixes the blade's normal n* and its upward speed v_p* at t_i:
       a = v'_z - v_in_z,   n*_xy = (v'_xy - k_t v_in_xy) / a,   v_p* = (v'_z + e v_in_z) / (1 + e)  (+ an integral
   correction from the measured apexes). A ball lying on the blade gets a launch: an impact planned T_LAUNCH ahead.
3. Tracking: three channels (normal x, y and the centre's height), each a first-order lag after a 3-step command delay
   (fitted by ARX on random excitation through the IK). A QP per channel over 0.5 s holds the planned normal through the
   impact window and makes the centre rise at v_p* through the impact height at t_i (rows on the interpolated height and
   speed), with light costs elsewhere and on command changes, and box bounds per step. The first moves go to the joints
   through a box-constrained IK (normal and height strict, the centre's horizontal position loose: holding it hard makes the
   IK move joints against each other, and friction then breaks the response) with a slow pull back to the nominal position.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from albert.mpc import box_qp
from asimov_pp.env import DT
from asimov_pp.model import BALL_R, BLADE_HT, BLADE_R

G = 9.81
ACTION_SCALE = 0.03


@dataclass
class BounceParams:
    # impact model (fitted on 58 sim impacts: restitution 0.89, tangential speed relative to the blade kept x 0.84-0.92)
    e: float = 0.87
    k_t: float = 0.88
    kappa: float = 0.6             # fraction of the ball's offset from the aim point corrected per bounce
    aim_nom: float = 0.0           # aim point: the blade's current centre (0) .. its nominal position (1)
    tau_aim: float = 0.3           # s: low-pass of the aim point (the centre jiggles sideways with each stroke)
    n_max: float = 0.25            # blade tilt bound at impact (rad)
    t_launch: float = 0.12         # s: a resting ball gets an impact this far ahead
    vp_max: float = 0.35           # m/s: upward blade speed at impact, clipped
    k_energy: float = 1.0          # m/s of extra upward blade speed per m of apex shortfall, integrated over the apexes
    stroke: str = "sine"           # "sine": rhythmic stroke phase-locked to the impact; "hit": height/speed rows at t_i
    psi: float = 0.6               # rad: stroke phase at the impact (0: fastest upward, > 0: decelerating upstroke)
    a_max: float = 0.015           # m: stroke amplitude bound
    w_sine: float = 3e4            # weight of the stroke reference (every step)
    vp_bias_max: float = 0.2
    # arm, per channel (normal x, y; centre x, y, z): first-order lag after the delay (ARX fit, 2026-11-22 arm, sim)
    alpha: tuple = (0.31, 0.25, 0.3, 0.3, 0.16)
    gain: tuple = (1.0, 0.95, 0.9, 0.9, 0.95)
    delay: int = 4                 # command delay modelled (eval: 1-4 steps; 4 tuned slightly better than 3)
    # QP
    horizon: int = 25
    blocks: tuple = (1, 1, 1, 2, 2, 3, 3, 4, 4, 4)
    window: float = 0.06           # s: the normal's reference holds around the impact (+- window)
    w_imp_n: float = 1e4           # normal in the impact window (unit vector components)
    w_n: float = 30.0              # normal towards the planned one, before the window
    w_flat: float = 300.0          # normal towards level after the impact
    w_imp_z: float = 1e5           # centre height at the impact (m): nominal + z_hit
    z_hit: float = 0.003           # m: impact height above nominal (rising through it)
    w_imp_vz: float = 1e3          # centre upward speed at the impact (m/s)
    w_z: float = 300.0             # centre height towards nominal outside the impact window
    w_z_win: float = 0.0           # ... inside it (free to stroke)
    w_dn: float = 1e3              # command changes: normal
    w_dc: float = 3e4              #                  centre
    dn_max: float = 0.06
    dc_max: float = 0.012
    l_r: float = 0.15              # observer: settled-value correction (x innovation / alpha); 0.5 made the tracking ring
    # IK
    w_centre: float = 1.0          # IK weight of the centre height
    w_ik_xy: float = 0.1           # IK weight of the centre's horizontal position (loose)
    k_xy: float = 0.1              # per step: pull of the centre back to its nominal horizontal position
    bands: tuple = (0.01805, 0.0042, 0.00735, 0.00558, 0.00397)  # stiction band per joint, friction / kp (rad)
    band_weight: float = 3.0

    @classmethod
    def from_spec(cls, spec):
        if not spec:
            return cls()
        if isinstance(spec, dict):
            return cls(**spec)
        kw = {}
        for item in spec.split(","):
            k, v = item.split("=")
            d = getattr(cls(), k)
            kw[k] = tuple(type(d[0])(x) for x in v.split("/")) if isinstance(d, tuple) else type(d)(v)
        return cls(**kw)


class _LagModel:
    """One channel: x = [y, r, buffer (D)], y[k+1] = (1 - a) y + a r[k+1], r[k+1] = r + K b_1; input enters b_D."""

    def __init__(self, a, K, D, N, blocks):
        n = 2 + D
        A, B = np.zeros((n, n)), np.zeros(n)
        A[1, 1] = 1.0
        if D:
            A[1, 2] = K
            for i in range(D - 1):
                A[2 + i, 3 + i] = 1.0
            B[2 + D - 1] = 1.0
        else:
            B[1] = K
        A[0] = a * A[1]; A[0, 0] += 1 - a; B[0] = a * B[1]
        self.A, self.B, self.n, self.a = A, B, n, a
        P = [np.eye(n)]
        for _ in range(N):
            P.append(A @ P[-1])
        # y_k, k = 0..N (y_0 = now) as a function of x0 and the inputs u_0..u_{N-1}
        self.Phi = np.array([P[k][0] for k in range(N + 1)])
        Gam = np.zeros((N + 1, N))
        for k in range(1, N + 1):
            for j in range(k):
                Gam[k, j] = (P[k - 1 - j] @ B)[0]
        bl = list(blocks)
        while sum(bl) > N:
            bl.pop()
        T = np.zeros((N, len(bl)))
        i = 0
        for j, L in enumerate(bl):
            T[i:i + L, j] = 1.0; i += L
        self.Gb, self.T, self.N = Gam @ T, T, N

    def solve(self, x0, ref, w, rows, umax, w_du):
        """min sum_k w_k (y_k - ref_k)^2 + sum over rows wt (c . y - target)^2 + w_du |u|^2 within |u| <= umax; returns the
        first step's command change."""
        yfree = self.Phi @ x0
        H = self.Gb.T @ (w[:, None] * self.Gb) + w_du * (self.T.T @ self.T)
        f = self.Gb.T @ (w * (yfree - ref))
        for c, tgt, wt in rows:
            g = c @ self.Gb
            H += wt * np.outer(g, g)
            f += wt * g * (c @ yfree - tgt)
        U = box_qp(H, f, -umax, umax)
        return float(U[0])


class BounceMPC:
    def __init__(self, home, target, params=None, kin=None):
        from albert.common import Kinematics
        from asimov_pp.model import ARM_JOINTS
        self.p = params if isinstance(params, BounceParams) else BounceParams.from_spec(params)
        self.home, self.target = np.asarray(home, float), float(target)
        self.kin = kin if kin is not None else Kinematics()
        p = self.p
        self.ch = [_LagModel(p.alpha[i], p.gain[i], p.delay, p.horizon, p.blocks) for i in range(5)]
        self.W = np.diag(p.bands) * p.band_weight
        m = self.kin.m
        jr = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        self.q_lo, self.q_hi = jr[:, 0] * 0.97, jr[:, 1] * 0.97
        self.reset()

    def reset(self):
        self.x = None          # per channel lag-model states
        self.last_u = np.zeros(5)
        self.acc_lp = None
        self.nom = None        # nominal blade centre (first call)
        self.q_t = None
        self.plan = None
        self.aim = None
        self.vp_bias = 0.0     # integral correction of the upward blade speed from the measured apexes
        self._vz_prev = 0.0

    # --- kinematics ---
    def _fk(self, q, bq):
        self.kin.update(q, base_quat=bq)
        c, R = self.kin.blade_frame()
        return c, R

    @staticmethod
    def _base_quat(acc):
        u = np.asarray(acc, float); u = u / (np.linalg.norm(u) + 1e-9)
        ax = np.cross(u, [0, 0, 1.0]); s = np.linalg.norm(ax)
        if s < 1e-9:
            return np.array([1.0, 0, 0, 0])
        ang = np.arctan2(s, u[2]); ax = ax / s
        return np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]

    # --- the hit plan ---
    def _plan(self, pb, vb):
        """(t_i, n*_xy, v_p*). pb, vb: ball centre position / velocity in the levelled body frame."""
        p = self.p
        z_imp = self.nom[2] + BALL_R + BLADE_HT
        dz = pb[2] - z_imp
        vz_out = np.sqrt(2 * G * self.target)
        if dz > 0.002 or vb[2] > 0.05 or vb[2] < -0.15:  # in flight (or about to hit): next crossing of the impact plane
            disc = vb[2] ** 2 + 2 * G * max(dz, 0.0)
            t_i = (vb[2] + np.sqrt(disc)) / G
            v_in = np.r_[vb[:2], vb[2] - G * t_i]
        else:  # on the blade: launch
            t_i = p.t_launch
            v_in = np.r_[vb[:2], min(vb[2], 0.0)]
        p_i = pb[:2] + vb[:2] * t_i
        t_f = 2 * vz_out / G
        v_out_xy = -p.kappa * (p_i - self.aim) / t_f
        a = vz_out - v_in[2]
        n_xy = np.clip((v_out_xy - p.k_t * v_in[:2]) / max(a, 0.3), -p.n_max, p.n_max)
        v_p = float(np.clip((vz_out + p.e * v_in[2]) / (1 + p.e) + self.vp_bias, 0.0, p.vp_max))
        return t_i, n_xy, v_p

    def _sine_ref(self, tk, t_i, v_p):
        """Blade height reference: z0 + A sin(w (t - t_i) + psi), w the bounce frequency of the target apex. At the impact the
        blade rises at v_p = A w cos(psi) and decelerates (psi > 0: the passively stable part of the upstroke)."""
        p = self.p
        w = G / (2 * np.sqrt(2 * G * self.target)) * 2 * np.pi
        A = float(np.clip(v_p / (w * np.cos(p.psi)), 0.0, p.a_max))
        return self.nom[2] + A * np.sin(w * (tk - t_i) + p.psi)

    def __call__(self, obs):
        p, o = self.p, np.asarray(obs, np.float64)
        if o[27] > 0:  # the target apex is in the observation
            self.target = float(o[27] * 0.1)
        q, qd = o[13:18] * 0.3 + self.home, o[18:23] * 10.0
        acc = o[10:13]
        if self.acc_lp is None:
            self.acc_lp, self.q_t = acc.copy(), q.copy()
        self.acc_lp += (acc - self.acc_lp) * (DT / 0.3)
        bq = self._base_quat(self.acc_lp)
        c, R = self._fk(q, bq)
        eps = 1e-4
        Jn, Jc, Jw = np.zeros((2, 5)), np.zeros((3, 5)), np.zeros((3, 5))
        for j in range(5):
            dq = np.zeros(5); dq[j] = eps
            c1, R1 = self._fk(q + dq, bq)
            Jn[:, j] = (R1[:2, 2] - R[:2, 2]) / eps
            Jc[:, j] = (c1 - c) / eps
            S = (R1 - R) @ R.T / eps  # skew(angular velocity per joint speed)
            Jw[:, j] = 0.5 * np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])
        self._fk(q, bq)
        if self.nom is None:
            self.nom = c.copy()
        # ball in the levelled body frame; the observation's velocity is relative to the blade's material point under the
        # ball: add the blade's rotation (omega x r: ~0.2 m/s for a ball 10 cm above a blade turning at 2 rad/s)
        rel = np.array([o[0] * BLADE_R, o[1] * BLADE_R, o[25] * 0.1 + BALL_R + BLADE_HT])
        vrel = np.array([o[2] * 0.5, o[3] * 0.5, o[26] * 2.0])
        vc, om = Jc @ qd, Jw @ qd
        pb = c + R @ rel
        vb = vc + np.cross(om, pb - c) + R @ vrel
        # energy: at each apex (in flight), integrate the shortfall into the upward blade speed
        h = pb[2] - (self.nom[2] + BALL_R + BLADE_HT)
        if self._vz_prev > 0 >= vb[2] and h > 0.01:
            self.vp_bias = float(np.clip(self.vp_bias + p.k_energy * (self.target - h), -p.vp_bias_max, p.vp_bias_max))
        self._vz_prev = vb[2]
        # aim at where the blade is (it drifts sideways with the strokes), low-passed, optionally towards nominal
        tgt = (1 - p.aim_nom) * c[:2] + p.aim_nom * self.nom[:2]
        self.aim = tgt.copy() if self.aim is None else self.aim + (tgt - self.aim) * min(1.0, DT / p.tau_aim)
        t_i, n_star, v_p = self._plan(pb, vb)
        self.plan = (t_i, n_star, v_p)

        y = np.r_[R[:2, 2], c]  # channels: normal x, y; centre x, y, z
        if self.x is None:
            self.x = [np.r_[y[i], y[i], np.zeros(p.delay)] for i in range(5)]
        else:
            for i, m in enumerate(self.ch):
                xp = m.A @ self.x[i] + m.B * self.last_u[i]
                xp[1] += p.l_r * (y[i] - xp[0]) / m.a
                xp[0] = y[i]
                self.x[i] = xp

        N = p.horizon
        tk = np.arange(N + 1) * DT
        win = np.abs(tk - t_i) <= p.window
        before = tk <= t_i + p.window
        k_i = t_i / DT
        rows_imp = None
        if k_i < N - 1:
            k0 = int(np.floor(k_i)); f = k_i - k0
            ci = np.zeros(N + 1); ci[k0] = 1 - f; ci[k0 + 1] = f        # height at t_i
            cv = np.zeros(N + 1); cv[k0] = -1 / DT; cv[k0 + 1] = 1 / DT  # speed over the step containing t_i
            rows_imp = (ci, cv)
        u = np.zeros(5)
        for i, m in enumerate(self.ch):
            rows = []
            if i < 2:  # blade normal: the planned one through the impact window (and on the way there), level after
                ref = np.where(before, n_star[i], 0.0)
                w = np.where(win, p.w_imp_n, np.where(before, p.w_n, p.w_flat))
                umax, wdu = p.dn_max, p.w_dn
            elif i < 4:  # centre, horizontal: no QP, a slow pull in the IK below
                continue
            elif p.stroke == "sine":  # centre height: a sinusoid at the bounce frequency, phase-locked to the impact
                ref, w = self._sine_ref(tk, t_i, v_p), np.full(N + 1, p.w_sine)
                umax, wdu = p.dc_max, p.w_dc
            else:  # centre height: nominal, except that it rises at v_p through the impact height at t_i
                ref = np.full(N + 1, self.nom[2]); w = np.where(win, p.w_z_win, p.w_z)
                if rows_imp is not None:
                    ci, cv = rows_imp
                    rows = [(cv, v_p, p.w_imp_vz), (ci, self.nom[2] + p.z_hit, p.w_imp_z)]
                umax, wdu = p.dc_max, p.w_dc
            w = w.copy(); w[0] = 0.0
            u[i] = m.solve(self.x[i], ref, w, rows, umax, wdu)

        # Cartesian command change -> joints (box-constrained IK: normal and height strict, horizontal position loose)
        u[2:4] = np.clip(p.k_xy * (self.nom[:2] - c[:2]), -p.dc_max, p.dc_max)
        wc = np.array([p.w_ik_xy, p.w_ik_xy, p.w_centre])
        A = np.vstack([Jn, wc[:, None] * Jc])
        H = A.T @ A + self.W.T @ self.W
        f = -(Jn.T @ u[:2] + Jc.T @ (wc ** 2 * u[2:]))
        dq = box_qp(H, f, -ACTION_SCALE, ACTION_SCALE)
        self.last_u = np.r_[Jn @ dq, Jc @ dq]
        self.q_t = np.clip(self.q_t + dq, self.q_lo, self.q_hi)
        return (dq / ACTION_SCALE).astype(np.float32)

    def describe(self):
        return asdict(self.p)
