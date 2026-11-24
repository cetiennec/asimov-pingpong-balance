# Bouncing MPC (simulation only)

A model-based controller for the bounce stage, next to the PPO bounce policy: same 43-value observation, same output
(5 joint-target deltas x 0.03 rad, 50 Hz). Code: [`albert/bounce_mpc.py`](../albert/bounce_mpc.py). Never run on Albert.

```
python -m tools.eval_bounce outputs/albert_bounce_v2/best.pt bmpc --cameras ideal albert
python -m tools.eval_bounce bmpc:kappa=0.4,psi=0.3 --cameras ideal     # any BounceParams field
```

## How it works

| step | what |
|---|---|
| state | forward kinematics of the measured joints (body frame levelled by the accelerometer): blade centre, normal, Jacobians, angular velocity. The ball's relative state from the observation (3D predictor) becomes absolute; its velocity is relative to the blade point under the ball, so the blade's rotation (omega x r) is added back (without it: 0.2-0.3 m/s error sideways) |
| hit plan | ballistic flight to the blade's nominal plane: impact time t_i, point p_i, velocity v_in. Impact model fitted on 58 sim impacts: restitution 0.87-0.89, tangential speed relative to the blade kept x 0.88 (spin negligible). From the target apex and a landing point over the blade (kappa = 0.6 of the offset per bounce), the blade normal n* and upward speed v_p* at t_i follow in closed form; an integral term on the measured apexes corrects v_p* |
| stroke | the blade height tracks a sinusoid at the bounce frequency of the target apex, phase-locked to the predicted impact (rising and decelerating at it, psi = 0.6 rad), amplitude from v_p* |
| tracking | three channels (normal x, y; height), each a first-order lag after a 4-step delay, fitted by ARX on random excitation through the IK (normal: 0.25-0.31 per step, gain ~1; height: 0.16, gain 0.95). A box-constrained QP per channel over 0.5 s (10 move blocks) |
| IK | box QP: normal and height strict, the centre's horizontal position loose (weight 0.1) with a slow pull back, joints weighted by their stiction band, every joint <= 0.03 rad per step |

## What was learnt

* **A per-bounce hit planner is limited by the arm's vertical bandwidth.** The blade's height follows commands with a
  ~0.12 s time constant after the 40-80 ms command delay, while a 8 cm bounce flies 0.25 s: point targets on the blade's
  speed at the impact (re-planned after each bounce) were never met (blade speed at impact ~0 instead of the planned
  0.2-0.3 m/s), the bounces shrank, impacts came every 0.1 s and the tilt could no longer follow. A rhythmic stroke (a
  sinusoid at the bounce frequency, phase-locked to the impact: the classic juggling paddle) turns the arm's lag into a
  phase shift the QP can lead; it doubled the time kept.
* **Holding the blade centre still in 3D breaks the IK under friction** (as for the balancing MPC): a 1 cm upward command
  moved the blade down and tilted it. Height and normal strict, horizontal position loose fixed it, at the cost of the
  centre drifting sideways with each stroke (~1.4 cm per cm of stroke), so the ball is aimed at where the blade is.
* **Observer gain**: correcting the arm model's settled value too hard (0.5 / alpha x innovation) made the tracking ring;
  0.15 is used.
* **What is still wrong**: shoulder motions for the tilt change the gravity load on the PD-controlled arm, and the
  blade's height then sags by 1-2 cm in ways the kinematic channel model does not predict; the realized blade speed at
  impact stays far from the plan. A dynamic (torque-level) arm model, or a learnt residual, is the next step.

## Results (2026-11-23, `tools.eval_bounce`, 32 episodes of 20 s per row)

Robot-matched sim (2026-11-22 arm, 20-80 ms command delay). *ideal*: the true ball state; *albert*: Albert's head camera
(18-30 fps, 70-160 ms, noise, outliers, lost frames, flat error) through the 3D predictor. Time kept = mean time the ball
is kept bouncing (an episode also ends when the ball rests 0.5 s). Policy: `outputs/albert_bounce_v2/best.pt`.

| ball state | lean | target apex | policy: full 20 s / kept / apex | MPC: full 20 s / kept / apex | action change policy / MPC |
|---|---|---|---|---|---|
| ideal | gantry | 5 cm | 69 % / 15.5 s / 6.6 +- 1.0 cm | 3 % / 2.7 s / 2.9 +- 1.6 cm | 0.43 / 0.49 |
| ideal | gantry | 8 cm | 62 % / 15.1 s / 9.3 +- 2.1 cm | 12 % / 5.1 s / 6.0 +- 3.1 cm | 0.39 / 0.44 |
| ideal | gantry | 12 cm | 38 % / 10.3 s / 13.7 +- 3.5 cm | 16 % / 5.4 s / 9.7 +- 4.5 cm | 0.36 / 0.34 |
| ideal | free | 5 cm | 66 % / 15.5 s / 6.3 +- 1.7 cm | 3 % / 2.2 s / 3.0 +- 1.8 cm | 0.45 / 0.45 |
| ideal | free | 8 cm | 66 % / 14.5 s / 9.6 +- 1.8 cm | 19 % / 4.9 s / 7.1 +- 2.4 cm | 0.41 / 0.40 |
| ideal | free | 12 cm | 47 % / 12.4 s / 13.2 +- 3.1 cm | 19 % / 5.2 s / 9.2 +- 4.4 cm | 0.36 / 0.34 |
| albert | gantry | 5 cm | 3 % / 3.9 s / 5.3 +- 1.7 cm | 0 % / 1.0 s / 4.5 +- 3.6 cm | 0.48 / 0.55 |
| albert | gantry | 8 cm | 0 % / 2.8 s / 6.7 +- 2.7 cm | 0 % / 1.0 s / 5.1 +- 4.6 cm | 0.45 / 0.55 |
| albert | gantry | 12 cm | 3 % / 2.7 s / 10.9 +- 3.6 cm | 0 % / 1.2 s / 6.1 +- 4.4 cm | 0.40 / 0.53 |
| albert | free | 5 cm | 0 % / 2.8 s / 5.1 +- 1.9 cm | 0 % / 0.8 s / 5.5 +- 4.5 cm | 0.48 / 0.53 |
| albert | free | 8 cm | 6 % / 4.2 s / 6.7 +- 2.7 cm | 0 % / 0.8 s / 6.2 +- 4.3 cm | 0.45 / 0.55 |
| albert | free | 12 cm | 3 % / 2.7 s / 10.3 +- 4.0 cm | 0 % / 0.8 s / 5.8 +- 3.0 cm | 0.44 / 0.51 |

**The bouncing MPC is clearly worse than the PPO bounce policy**: with the true ball state it keeps the ball 2-5 s
(policy 10-15 s), its apexes fall short of the target and vary twice as much; with Albert's camera ~1 s (policy 3-4 s).
Unlike the balancing MPC (on par with v3_final), it is not worth trying on Albert. What would be needed first: a
dynamic model of the arm's vertical motion (the gravity load changes as the shoulders tilt the blade), or a learnt
residual on the stroke; and a predictor that copes with the impacts (the policy's own limit with the camera).
