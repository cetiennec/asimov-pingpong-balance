"""Rhythmic bouncing: the paddle strokes up and down at the bounce frequency of the target apex on its own clock, so the ball's
timing locks to the stroke passively and the camera is needed only to steer the ball back to the centre.

Passive stability (Schaal & Atkeson 1993, Reist & D'Andrea 2012): a paddle moving as z = A sin(w t) that meets the ball on the
decelerating part of the upstroke (phase psi in (0, pi/2): upward speed A w cos(psi), acceleration -A w^2 sin(psi), between 0
and -2 g (1 + e^2) / (1 + e)^2) brings a perturbed apex back to the period-matched one by itself: a ball that comes down
late meets a slower paddle and goes up lower, and the next one comes down earlier. The stroke's speed at the impact sets the
energy put back: v_p = v_out (1 - e) / (1 + e) for an apex H (v_out = sqrt(2 g H)).

What the camera still does:
- start: the clock's first impact is put where the predictor says the dropped ball will land (once);
- phase (optional, k_phase): a slow pull of the clock towards the predicted impacts (a soft PLL), off by default;
- sideways: the blade is tilted at each impact so the ball comes back over the centre (the bouncing MPC's mirror law), from
  the predictor's state; with no fresh detections the predictor coasts and the tilt goes to level (n_decay).

Tracking, IK and the arm model are the bouncing MPC's (albert/bounce_mpc.py, stroke="sine"); only the hit plan's timing,
speed and tilt change. In tools/eval_bounce as 'rhythm' or 'rhythm:key=value,...'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from albert.bounce_mpc import G, BounceMPC, BounceParams
from asimov_pp.env import DT


@dataclass
class RhythmParams(BounceParams):
    stroke: str = "sine"
    psi: float = 0.7          # rad: stroke phase at the impact (decelerating upstroke)
    e: float = 0.8            # restitution assumed for the stroke speed
    vp_scale: float = 1.0     # x the stroke speed of the passive fixed point
    period_scale: float = 1.0  # x the period of the target apex's flight
    k_phase: float = 0.0      # per step: pull of the clock towards the predictor's impact time (0: free-running)
    phase_win: float = 0.08   # s: the PLL only uses predicted impacts this close to the clock's
    kappa: float = 0.5
    n_max: float = 0.15
    n_decay: float = 0.0      # per step towards level when the predictor has no fresh detection (unused: the obs has none)
    k_energy: float = 0.0     # apex integrator off: the stroke alone sets the energy
    a_max: float = 0.02


class RhythmBounce(BounceMPC):
    def __init__(self, home, target, params=None, kin=None):
        p = params if isinstance(params, RhythmParams) else RhythmParams.from_spec(params)
        super().__init__(home, target, p, kin)

    def reset(self):
        super().reset()
        self.k = 0
        self.t0 = None  # the clock's impact times are t0 + n T

    def _period(self):
        return self.p.period_scale * 2 * np.sqrt(2 * G * self.target) / G

    def _plan(self, pb, vb):
        p = self.p
        self.k += 1
        t = self.k * DT
        t_ball, _, _ = super()._plan(pb, vb)  # the predictor's next impact (or a launch for a resting ball)
        T = self._period()
        dz = pb[2] - (self.nom[2] + 0.02 + 0.0)  # rough: ball centre above the blade's impact plane
        falling = vb[2] < -0.2
        if self.t0 is None:
            if not falling:
                return super()._plan(pb, vb)  # until a drop is seen: the MPC's own plan
            self.t0 = t + t_ball
        t_i = (self.t0 - t) % T
        if p.k_phase and falling:  # soft PLL: the clock's impact towards the predictor's
            err = t_ball - t_i
            err = (err + T / 2) % T - T / 2
            if abs(err) < p.phase_win:
                self.t0 += p.k_phase * err
        # sideways: where the ball will be at the clock's impact, and the tilt that sends it back towards the aim point
        v_out = np.sqrt(2 * G * self.target)
        tt = t_i if falling or dz > 0 else 0.0
        p_i = pb[:2] + vb[:2] * tt
        v_in = np.r_[vb[:2], min(vb[2] - G * tt, -0.3)]
        t_f = 2 * v_out / G
        v_out_xy = -p.kappa * (p_i - self.aim) / t_f
        a = v_out - v_in[2]
        n_xy = np.clip((v_out_xy - p.k_t * v_in[:2]) / max(a, 0.3), -p.n_max, p.n_max)
        v_p = p.vp_scale * v_out * (1 - p.e) / (1 + p.e)
        return t_i, n_xy, float(np.clip(v_p, 0.0, p.vp_max))

    def _sine_ref(self, tk, t_i, v_p):
        w = 2 * np.pi / self._period()
        A = float(np.clip(v_p / (w * np.cos(self.p.psi)), 0.0, self.p.a_max))
        return self.nom[2] + A * np.sin(w * (tk - t_i) + self.p.psi)
