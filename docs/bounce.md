# Bounce stage (simulation only)

Albert keeps the ping-pong ball **bouncing** on the paddle instead of balancing it. Trained in the same robot-matched MuJoCo
sim as `albert_v3_final`, warm-started from it. On Albert: one gantry run so far (B1, 2026-11-23, see below).

**Where it stands (2026-11-24).** The PPO bounce policy is well ahead of the bouncing MPC (below). In the whole simulated
pipeline (rendered camera, real detector, predictor, policy) the ball used to be kept 0.5 s per drop;
after the detector and predictor fixes of 2026-11-24 it is kept 27.5 s per drop on average for a 3 cm target (median 8.5 s;
84 of every 90 s bouncing) and 7.8 s for 5 cm (6 seeds, HF Jobs). On Albert, the next robot day must show the same detector working on real images (motion blur, the room).

## What changed

| | balance stage | bounce stage |
|---|---|---|
| ball / blade contact | soft, critically damped (`solref` 0.004, 1): a dropped ball does not rebound | direct spring-damper (`solref` -1e5, -25, blade has priority): **restitution 0.89 ± 0.02** over drops of 1-30 cm, contact 9-10 ms, 1.5-7 mm deep (`tests/test_ball_bounce.py`); randomized 0.83-0.90 per episode |
| air | none | quadratic drag (2.7 g, 40 mm ball, terminal speed 8.4 m/s), ±20 % |
| camera | ray through the ball's image centre intersected with the blade plane (ball assumed on the blade) | ball centre in **3D**: pixel centre gives the ray, apparent radius gives the distance (f R / r). Albert's calibrated head camera (1280 x 720, f = 761 px, at the balancing neck pose), 0.44 m from the blade. Calibration error per episode (±0.6°, 3 mm), 2.6 px centre jitter (= the 1.5 mm measured on Albert), 1.2 px radius noise (assumed), motion blur (10 ms exposure), outliers, dropped frames and gaps as in the balance stage. Frames where the ball is out of the image are lost (above ~20 cm over the blade) |
| predictor | `BallKF`: ball on the blade plane, rolls with the tilt | `BallKF3D`: 3D, hybrid: free flight (gravity + drag), **impact** with the blade (normal velocity relative to the blade reversed x restitution, uncertain), or riding on the blade and rolling; the blade pose and velocity come from the arm model, so a hit is in the prediction. Delayed frames replayed at their capture time, gating, Huber, restart from two detections. Median error of the ball *now* (robot-matched camera, paddle still, ball bouncing then rolling off): height 15 mm, normal speed 0.11 m/s, in-plane 10-13 mm (`tests/test_kf3.py`) |
| observation | 40 | 43: + height above the blade / 0.1 m, normal speed relative to the blade / 2 m/s, **target apex** / 0.1 m (inputs 25:28, before the action history; zero weights when warm-starting) |
| reward | ball centred, slow | ball centred (0.4) + its *energy height* E = h + v²/2g (the apex of the current flight) near the target apex (1.2 x a tent: 0 at rest, 1 at the target, 0 at twice the target; halved off-centre) + a bonus at each apex near the target (2.0, Gaussian ±25 %) − sideways ball speed − jerk − distance from the home pose |
| termination | ball off the blade, or > 10 cm above | ball off the disc near the blade plane, > 3 cm under it, > 40 cm above, or **at rest on the blade for 0.5 s** (−1) |

## Curriculum

Straight from the balancing policy to the robot-matched bounce sim, PPO stalls: the policy first learns to catch the ball and
balance it (holding the ball still pays), then, once a ball at rest for 0.5 s ends the episode, it keeps small bounces going
for ~2 s and loses the ball sideways (`outputs/diag_bounce_direct`: 2 % of 10 s episodes after 10 M steps). With the ideal
ball state and no command delay the same task is learnt in 2 M steps (`outputs/diag_bounce_truth`: 89 %). The perception
(camera rate, ~105 ms latency, noise) and the command delay are what make it hard, so the curriculum adds them in steps
(`train_bounce.sh`):

| stage | ball seen by | command delay | targets (apex above the blade) | from |
|---|---|---|---|---|
| `albert_bounce_a` | ideal state | 0 | 3-8 cm | `albert_v3_final` |
| `albert_bounce_b` | head camera + `BallKF3D`, 25-30 fps, 30-70 ms, clean | 0-20 ms | 3-8 cm | a |
| `albert_bounce_c` | Albert's camera: 18-30 fps, 70-160 ms, outliers, lost frames, flat error | 20-80 ms | 3-10 cm | b |
| **`albert_bounce`** | as c | as c | 4-15 cm | c |

Two reward details mattered: the energy-height term is a tent (0 for a ball at rest, 1 at the target, 0 at twice the target)
rather than a narrow Gaussian, so there is a gradient from balancing to bouncing; and a ball at rest for 0.5 s ends the episode.

## What the real robot would need

- **Camera field of view.** At the balancing neck pose (yaw -0.50, pitch -0.46) the ball leaves the top of the image about
  20 cm above the blade: apexes are limited to ~15 cm, or the neck must look higher (pitch up to +0.40 rad) and re-calibrate.
- **Detector region.** `albert/ball_camera.py` searches for the ball only on the red blade (grown by a ball radius): a ball
  in flight is outside that region. The search region must extend over the column above the blade (the predicted ball
  position from `BallKF3D` is the natural centre), and the red-ring test must be skipped for a ball seen against the room.
- **Ball distance from its apparent radius.** The sim assumes 1.2 px of radius noise (35 px radius at 0.44 m: 1.5 cm of
  distance noise). Not yet measured: log the detector's radius on Albert (ball resting on the blade at known distance)
  and set `CAM_RADIUS_PX` from it. Motion blur matters: at 1.5 m/s the ball moves 25 px during a 10 ms exposure; a short
  exposure (manual, <= 5 ms, with more light) helps both the centre and the radius.
- **Camera rate and latency.** ~22 fps gives 6 frames per 10 cm bounce (0.29 s flight); the 105 ms latency is a third of it.
  The predictor bridges it (it knows the paddle's hits), but imperfectly: in sim, 30 fps and 40-60 ms (a lower-resolution
  stream, or detection on the robot's Pi) doubles the time kept for 12 cm bounces (see results, `fast`). It is worth doing,
  but the predictor's impact model matters more.
- **Arm speed.** Small bounces need little: to keep a 10 cm bounce (impact 1.4 m/s) with restitution 0.87 the blade must meet
  the ball at (1-e)/(1+e) x 1.4 = 0.1 m/s upward. The policy's command rate limit (0.03 rad per 20 ms = 1.5 rad/s per joint)
  is the binding limit, not the motors (see the peak joint and blade speeds in the results table: what Albert's arm must
  track, with its identified 34 ms lag).
- **Paddle rubber.** The sim's restitution is 0.83-0.90; drop the ball on the real paddle (30 cm) and check it rebounds to
  21-24 cm, or adjust `BOUNCE_DAMPING`.
- **Flat error.** A bounce amplifies a tilt error: 1 deg sends a ball hit at 1 m/s sideways at ~3 cm/s per bounce. The
  arm model's flat error (`--tilt-bias 0.04`, ~2 deg) is in the training; the balance predictor's online flat estimate is
  not in `BallKF3D` yet.
- **Runner.** `albert/run_policy.py` needs the 43-input observation (`ObsBuilder` with `BallKF3D`, the blade velocity from
  the joint velocities, the target apex), `detection_to_3d` from the detector's (x, y, radius), and the same safety
  (watchdog, glide home, stand() then balance(), never damp). Not done: nothing here has run on Albert.

## Results (simulation, `tools/eval_bounce.py`)

`outputs/albert_bounce/best.pt`, 32 episodes of 20 s per row, robot-matched sim (identified arm with its 34 ms lag + 20-80 ms
command delay, Albert's lean on the gantry (7 deg) or free-standing (12 deg)). The episode ends when the ball leaves the blade
or rests on it for 0.5 s. *Kept*: mean time the ball is kept bouncing. *CV*: apex std / mean (regularity). The first apex
(the drop) is excluded.

**Albert's head camera** (18-30 fps, 70-160 ms latency, Albert-like noise, outliers, lost frames, flat error):

| lean | target apex | kept (of 20 s) | full 20 s | bounces/s | apex | CV | apexes within ±25 % | ball from centre |
|---|---|---|---|---|---|---|---|---|
| gantry | 5 cm | 4.0 s | 3 % | 4.1 | 5.8 ± 2.1 cm | 0.37 | 52 % | 2.9 cm |
| gantry | 8 cm | 3.4 s | 0 % | 3.7 | 7.3 ± 2.6 cm | 0.36 | 69 % | 3.4 cm |
| gantry | 12 cm | 3.5 s | 3 % | 3.3 | 9.1 ± 3.1 cm | 0.35 | 59 % | 3.4 cm |
| free-standing | 5 cm | 3.7 s | 0 % | 4.3 | 5.7 ± 2.3 cm | 0.41 | 41 % | 3.3 cm |
| free-standing | 8 cm | 3.9 s | 6 % | 3.9 | 6.6 ± 2.5 cm | 0.38 | 63 % | 3.3 cm |
| free-standing | 12 cm | 3.3 s | 6 % | 3.1 | 9.6 ± 2.6 cm | 0.27 | 65 % | 3.9 cm |

So with today's camera the policy keeps the ball bouncing for **3-4 s, 12-15 bounces**, at roughly the asked height (apexes
within ±25 % of the target 40-70 % of the time), then loses it sideways. Gantry and free-standing are alike.

**What limits it** (gantry, same policy, other camera assumptions; `--cameras ...`):

| camera | 5 cm | 8 cm | 12 cm | |
|---|---|---|---|---|
| Albert (above) | 4.0 s | 3.4 s | 3.5 s | |
| `fast`: 30 fps, 40-60 ms, same noise | 4.0 s | 4.3 s | 7.3 s | latency matters most for high bounces |
| `precise`: Albert's timing, half the centre noise, a third of the radius noise | 2.9 s | 4.3 s | 3.9 s | detection noise alone: no |
| `flat`: Albert's camera, exact arm-model flat | 3.1 s | 3.2 s | 4.2 s | flat error alone: no |
| `clean`: all of the above, no outliers or lost frames | 4.9 s (12 %) | 6.8 s (19 %) | 6.9 s (22 %) | |
| `ideal`: the true ball state | **14.3 s (66 %)** | **16.0 s (75 %)** | **14.6 s (66 %)** | apex CV 0.18-0.23 |

The arm and the reward are not the problem: with the true ball state the same policy keeps the ball bouncing for most of
the 20 s with regular apexes. No single camera imperfection explains the gap either; even a clean camera only reaches
5-7 s. **The predictor is the bottleneck**: `BallKF3D` gives the height to ~15 mm and the normal speed to ~0.1 m/s (median),
but its p90 errors (35 mm, 0.7-1 m/s) come at the impacts: when exactly the ball meets the blade, and the velocity after it
(restitution, spin, the blade's motion), predicted across 1-3 frames of latency. The next steps, in order:

1. a better impact model in `BallKF3D` (the contact is 10 ms long; restitution and tangential change estimated online), or
   a learnt predictor (a small network trained in sim on the camera stream, replacing the hand-written hybrid);
2. give the policy the predictor's uncertainty (or the time since the last accepted frame), so it hits softer when unsure;
3. train longer with the privileged critic (stage c improved slowly to the end; 14 M steps only).

What the arm must do is modest (all rows): peak joint speeds 1.3-1.9 rad/s, blade speed 0.5-0.6 m/s at the 99th percentile,
below Albert's arm's capability (the policy's command rate limit is 1.5 rad/s per joint).

Video: [`videos/6_albert_bounce_sim.mp4`](../videos/6_albert_bounce_sim.mp4), free-standing lean: 8 cm and 12 cm with Albert's
camera, then 8 cm with the true ball state. Each segment is the longest of 6 episodes (so better than the average above).

## Files

| | |
|---|---|
| `asimov_pp/model.py` | `build(bounce=True)`: lively blade contact (`BOUNCE_SOLREF`, `BOUNCE_DAMPING`) |
| `asimov_pp/env.py` | `bounce=(lo, hi)`: target apex range; 3D camera model (`CAM_*`, `_cam_detect`), drag, reward, rest/fall termination; `privileged=True` for the critic |
| `asimov_pp/estimator.py` | `BallKF3D`, `KF3_PARAMS`, `detection_to_3d` (pixel centre + radius -> 3D + covariance, for the robot as well) |
| `asimov_pp/ppo.py`, `train.py` | asymmetric actor-critic (`--privileged-critic`), `--stage bounce --bounce lo hi --estimator kf3`, warm start 40 -> 43 inputs |
| `train_bounce.sh` | the curriculum |
| `tools/eval_bounce.py` | the tables above, `--video` |
| `tests/test_ball_bounce.py`, `tests/test_kf3.py`, `tests/test_refine_ball.py` | restitution drop test; predictor error; silhouette fit and `state_at` (run as scripts or with pytest) |
| `tools/bounce_detect_eval.py` | the detector alone on rendered frames with known truth (`--refine`, `--calibrated`, `--save-crops`) |
| `outputs/albert_bounce` | the policy (43 inputs), `args.json`, `log.csv`, `train.log` (stages a-d and the evaluation) |

## On Albert: `run_policy --bounce` (2026-11-22)

```bash
python -m albert.run_policy --supported --gantry --bounce 0.025 0.03      # Albert on its gantry (rope taut)
python -m albert.run_policy --sim --bounce 0.03 0.03 --hand --cam-latency 0.105   # simulated Albert, rendered camera
python -m tools.mock_real --bounce -- albert.run_policy --supported --gantry --bounce 0.03 0.03 --duration 45 --yes
```

**Procedure.** Same set-up, prompts and safety as balancing: TiltGuard, Ctrl+C / STOP file / any error -> arm glides home ->
stand() -> balance(), never DAMP; gantry only (`--gantry` is required with `--bounce`). Then:
1. Put the ball on the paddle **at rest** for ~2 s: the detector calibrates the ball's apparent size (`r_scale` in the frame
   log, ~1.0). Its distance comes from that size.
2. Pick it up and **drop it onto the paddle centre from ~5 cm**. The policy cannot launch a ball at rest: in sim, today's
   arm (11-22 gains, 25 ms lag) brakes the blade slower than gravity even when commanded to reverse, so a resting ball never
   leaves it, and PPO did not find a launch either.
3. Once the 3D predictor has tracked the falling / bouncing ball for 3 detections over the blade, the policy takes over
   ("BOUNCE #n"). The catch ends when the ball is lost (no accepted detection for 0.5 s, off the blade near its plane) or
   rests on the blade for 1 s ("drop it again"). The arm glides back to home in between.

**What changed in the runner.**
- **Detector, ball in the air.** The detector looks for the ball only on the red blade, and its ring test wants red rubber
  around it. Above ~2-3 cm the ball is outside that region, with the room behind it, so it's rejected. Bounce mode adds a
  second search when the on-blade one finds nothing (`detect(on_blade=False)`, `air_roi`). It looks over the column above
  the blade (up to 25 cm), with no blade region and no ring test, but it must match the predicted size and lie near the
  predicted pixel (3 ball radii), or near the last detection (5 radii) when the predictor's guess misses.
- **Apparent radius.** In the rendered sim, the on-blade detector's radius varies 0.7-0.9x the true one (the blade mask
  clips the ball's shaded edge). The in-air search measures it steadily (0.87-0.94x), so bounce mode always measures the
  radius that way and scales it by the ratio measured on the resting ball.
- **3D detection** (`ball_camera.ball_3d`): pixel centre -> ray, radius -> distance, covariance as in training.
- **Predictor** (`common.BounceObsBuilder`): `BallKF3D`. It gets the blade's pose from the arm model and its velocity from
  the joint velocities (`Kinematics.blade_velocity`), and builds the 43-input observation with the target apex.
- **Logs.** The run CSV gets `ball_h, ball_vh, target` (+ `true_h` in sim). The frame CSV gets the 3D detection, its radius,
  in-air flag, radius scale, predictor's hint and height. At the end: bounces and apex regularity per catch.
- **Simulated robot.** `SimAlbert(bounce=True)` (or `SIM_BOUNCE=1`, which `mock_real --bounce` sets) has the lively blade and
  air drag, and renders the head camera at 1280 x 720 like Albert's stream. At 640 x 360 the ball is half as many pixels and
  its distance twice as noisy.

**Policy:** `outputs/albert_bounce_v2`. Fine-tuned from `albert_bounce` on today's arm and the 11-20 one (one per episode),
the onboard camera (18-22 fps, 90-140 ms), targets 2-8 cm (`train_bounce.sh`, `ONLY_V2=1`). Training env, today's arm,
20 fps / 115 ms camera, gantry, ball dropped (`tools/eval_bounce.py --cameras albert22`, 32 episodes of 20 s):

| policy | target | kept | bounces/s | apex | apexes within ±25 % |
|---|---|---|---|---|---|
| `albert_bounce` | 3 cm | 2.1 s | 4.3 | 3.9 ± 1.6 cm | 28 % |
| `albert_bounce` | 5 cm | 2.6 s | 4.1 | 5.9 ± 2.5 cm | 48 % |
| **`albert_bounce_v2`** | 3 cm | 2.5 s | 4.7 | 3.2 ± 1.5 cm | 35 % |
| **`albert_bounce_v2`** | 5 cm | 2.8 s | 4.6 | 4.7 ± 1.8 cm | 53 % |

**The whole pipeline in sim** (rendered head camera, the real detector, 3D, predictor, policy; 90 s, the simulated hand drops
the ball again after each loss):

| run | target | catches | per catch | bounces/s | apex (CV) | estimate error |
|---|---|---|---|---|---|---|
| `--sim`, v2 | 3 cm | 20 | 0.5 s, 1.3 bounces | 2.4 | 3.7 ± 1.9 cm (0.51) | 25 mm (height 17 mm median) |
| `--sim`, v2 | 5 cm | 20 | 0.6 s, 1.9 bounces | 3.2 | 3.4 ± 1.7 cm (0.49) | 22 mm (14 mm) |
| `--sim`, `albert_bounce` | 3 cm | 23 | 0.8 s, 3.0 bounces | 3.8 | 4.1 ± 1.9 cm (0.47) | 24 mm (14 mm) |
| `--sim`, `albert_bounce` | 5 cm | 22 | 0.6 s, 1.1 bounces | 2.0 | 4.5 ± 2.2 cm (0.49) | 25 mm (18 mm) |
| `mock_real` (real-robot code path), v2 | 3 cm | 3 | 0.6 s, 3.3 bounces | 6.0 | 3.0 ± 1.5 cm (0.49), estimated height | — |

The ball is kept for **about half a second, 1-3 bounces per drop**: a demonstration of the pipeline, not yet a skill.
That's well under the training env's 2.5-2.8 s. The gap is perception on real images: the predictor's position is
~2 cm off (training env: ~1 cm). In flight the detector finds the ball in 84 % of frames, but only 19 % come from the
in-air search, and 22 % of detections are rejected by the predictor's gate. Once the predictor drifts after a hit, its hint
points the in-air search to the wrong place, and the catch is lost.

## Policy or bouncing MPC?

The PPO policy. [`docs/bounce_mpc.md`](bounce_mpc.md) (2026-11-23, 32 episodes of 20 s per row): with the true ball state
the policy keeps the ball 10-15 s (38-69 % full episodes), the MPC 2-5 s (3-19 %), with apexes short of the target and twice
as irregular; with Albert's camera model 2.7-4.2 s against ~1 s. The MPC is limited by the arm's vertical bandwidth and the
gravity load the kinematic model ignores; it is not worth trying on Albert. Everything below uses `albert_bounce_v2`.

## 2026-11-24: closing the perception gap (sim)

The whole pipeline in sim (`run_policy --sim --bounce 0.03 0.03 --hand`, 90 s, seed 3, rendered 1280 x 720 camera) kept the
ball 0.5 s per drop against 2.5-2.8 s in the training env. To find out what the detector gets wrong, the simulated camera now
records the true ball with each frame (`SimAlbert._frame_truth`), and the frame log gets the detection against it at the
capture time (`cap_*` columns, sim only). Two diagnostics switch parts of the perception to the truth: `SIM_EXACT_CAM=1` (the
rendered camera instead of the sim's calibration of it), `SIM_TRUE_DET=1|both|centre|radius` (a perfect detection at the
capture time, with the camera's timing kept). `tools/bounce_detect_eval.py` renders still balls at known heights and runs
the detector alone.

**What was wrong**, in the order found:

| | effect (sim) | fix |
|---|---|---|
| The colour blob is a cap of the ball: lit from above, its lower part is below the brightness threshold | radius 0.97 x true on the blade, 0.88 x at 6-12 cm up: the ball 2.5-4.5 cm too far; centre up to 11 px too high | `ball_camera.refine_ball`: a circle fitted to the blob's silhouette at full resolution (threshold halved so the shaded side counts; refit in a narrowing band, so the terminator inside and pale clutter outside drop out) |
| A ball off the optical axis images ~1/cos larger (3-10 % here) | 1-3 cm of distance, varying with the ball's place in the image | `ball_3d(off_axis=True)` |
| The radius scale measured "at rest" took frames of the dropped ball still bouncing | scale 1.15-1.2: perfect detections 5 cm off | measured only on a ball at the same pixel (< 2 px) for 6 frames |
| `air_roi`: the box of the 25 cm column was dropped when its top was above the image | the in-air search covered the blade only: balls 4-8 cm up missed in half the frames | the column projected at 6 heights and clipped once |
| The in-air search's hint took the predictor's ball now back over the 105 ms latency in free flight | 40-200 px off across a bounce (a 3 cm bounce lasts 0.16 s) | `BallKF3D.state_at(t)`: the filter's own history at the capture time (10-20 px) |
| The predictor was told 2.6 px of centre noise | with the sim's calibration (13 mm, 2.5 deg off the rendered camera; reprojection 0.5 px) the detections carry a few-mm bias that changes with the arm's pose: the gate threw out 23-43 % of good frames near the blade | `--det-noise 8 1.2` (default in bounce mode): the predictor leans on its flight / impact model across frames |

Detector alone (`bounce_detect_eval`, exact camera, 200 still balls): 3D error 25-45 mm -> 2-5 mm up to 12 cm above the
blade (14 mm above that), pixel centre 3-11 px -> 0.5-1.7 px, ball found in 94-100 % of frames.

**Whole pipeline, 6 seeds** (HF Job `jobs/bounce-sweep-3ced5e5` in the train repo, 2026-11-25: 90 s sessions, seeds 3-8,
the simulated hand drops the ball from 6 cm after each loss; "before" is the code of 2026-11-22, 65a1eff; "kept per drop"
excludes the first, placed ball and is cut short by the end of the session, so the long-run means are lower bounds):

| setup | target | kept per drop: mean (median) | bouncing, of 90 s | bounces per drop | apex | estimate error |
|---|---|---|---|---|---|---|
| before | 3 cm | 0.5 s (0.4) | 14 s | 1.6 | 3.8 cm | 22 mm |
| before | 5 cm | 0.6 s (0.4) | 12 s | 1.8 | 4.3 cm | 26 mm |
| new detector, predictor told 2.6 px | 3 cm | 1.3 s (1.2) | 35 s | 5.5 | 3.8 cm | 11 mm |
| new detector, 2.6 px | 5 cm | 0.9 s (0.9) | 31 s | 2.9 | 5.3 cm | 14 mm |
| new detector, 6 px | 3 cm | 9.0 s (2.5) | 73 s | 43 | 3.8 cm | 5 mm |
| new detector, 6 px | 5 cm | 2.5 s (1.4) | 51 s | 10 | 5.2 cm | 7 mm |
| **new detector, 8 px (default)** | **3 cm** | **27.5 s (8.5)** | **84 s** | **111** | 4.0 cm | 4 mm |
| **new detector, 8 px (default)** | **5 cm** | **7.8 s (2.1)** | **72 s** | **22** | 5.2 cm | 5 mm |
| 8 px, exact camera | 3 cm | 52 s (56) | 85 s | 185 | 3.5 cm | 4 mm |
| 8 px, exact camera | 5 cm | 56 s (77) | 85 s | 200 | 5.9 cm | 5 mm |

The single runs of 2026-11-24 (seed 3: the whole session after the first drop) were the lucky end: the 6-seed mean is
27.5 s per drop at 3 cm, 7.8 s at 5 cm. The rest of the gap to the exact camera is the camera calibration's error.
Video: [`videos/7_albert_bounce_v2_pipeline_sim.mp4`](../videos/7_albert_bounce_v2_pipeline_sim.mp4) (3 cm, 40 s, one
drop kept 33.9 s, 195 bounces).

Single runs on the way (seed 3, 3 cm; they located the causes):

| detector | predictor told | camera model | kept per drop | bounces |
|---|---|---|---|---|
| before | 2.6 px | sim's calibration | 0.5 s | 1.3 |
| before | 8 px | sim's calibration | 1.1 s | 5.1 |
| perfect (truth at capture) | 2 mm (tight) / 8 px | | 5.7 s / 84 s | 29 / 459 |
| old pixel centre, true radius | 2.6 px | exact | 1.5 s | 6.1 |

Both halves are needed: the old detector with the 8 px predictor keeps 1.1 s, the new detector with 2.6 px 1.4-2.1 s.
The 8 px setting relies on the predictor's model of flight and impacts, which is exact in sim (same restitution, drag, no
spin): on Albert it is only as good as the real paddle's restitution and the arm model. `mock_real --bounce` (the real-robot
code path, threads) runs clean (no DAMP prompt, no detector errors); it renders the sim camera but uses Albert's calibration,
so its time kept is not comparable.

## What Albert showed (B1, 2026-11-23, gantry, `logs/onboard/B1_bounce*`)

45 s, 8 catches of 0.3-1.2 s (0.6 s mean), the old detector. The camera recording (halved, compressed) shows:
- **Most catches started on a ball held by a hand** (pressed on the paddle, or carried down), not on a drop: the start test
  ("tracked for 3 frames, moving or above 1 cm") fires on a hand-held ball. Only one catch (frames 362-375) looks like a drop.
- **A ball resting on the paddle was estimated 1-6 cm above it** (`kf_h`), so it looked "in the air" to that test. The radius
  scale (0.98 median) was measured with the old rule (no stillness check).
- **Radius noise on a resting ball: 1.5-1.8 px (3-4 %, ~1.2 cm of distance)** in the online in-air measure, against 1.2 px
  assumed. An upper bound: the paddle was moving a little.
- **The real camera blurs a ball in flight into a streak** (the sim renders none): a circle fit on a streak over-estimates
  the radius. And the grey carpet and people's clothes pass the halved brightness threshold of `refine_ball`; a hand next
  to the ball merged with it in one stretch (frames 556-560). On the recording `refine_ball` is not better than the online
  radius (2-5 % noise), but the recording is halved and compressed: it needs full-resolution frames (`--ball-crops`).

## Next robot day (gantry only, `--bounce 0.025 0.03`, stop if the arm moves more than in balancing)

1. **Restitution:** arm at home, no policy, drop the ball on the still paddle from 30 cm (a ruler behind), a few times: the
   rebound should be 21-24 cm (sim 0.83-0.90). If it is lower, `BOUNCE_DAMPING` (sim) and `BallKF3D(restitution)` change.
2. **Drops with the new detector, full-resolution crops:** `--bounce 0.025 0.03 --ball-crops logs/B2_crops` (the frame log
   gets `det_air`, `r_scale`, `accepted`). First the ball **at rest** on the paddle for 2-3 s, hands away (the radius scale
   needs it still), then **drop it from ~5 cm onto the centre, hands away at once**. 5-10 drops. Not a held ball.
3. The same with `--no-refine` (the old radius) and with `--det-noise 2.6 1.2`, a few drops each, to compare on Albert.
4. Copy back `logs/onboard/B2*` and the crops: offline, `refine_ball` vs the online radius on full-resolution frames,
   in-air detections against the room, motion blur.

**Next in sim:** motion blur in the rendered camera (the real one streaks a falling ball) and a blur-aware radius (the
streak's width, not its length); a start test that needs a free fall (descending, above 2 cm) rather than any motion;
then retrain with the predictor told 8 px; a small network on crops if the real crops show blur or clutter defeating
the colour detector.

## 2026-12-01 robot day (B2-B8, gantry, `logs/onboard/B*`)

**Before bouncing, balancing was broken and had to be fixed:** the Pi held another branch's newer code (onboard.sh
synced newer-wins; it now always sends this checkout's code), and the paddle was no longer flat at home (arm zero offsets
moved 8-10 deg since 11-24). `teach_flat` twice (with a phone level the second time), then `calibrate_camera` (4.6 mm
mean, accepted). MPC balance came back; the bounce runs below are after that.

| Run | Setup | Catches | Per catch | Notes |
|---|---|---|---|---|
| B2 | `--ball-crops` | 13+ | 0.5-1.7 s | 12 fps (crops on the Pi slow the loop); radius scale never measured |
| B4 | no crops, armed start | 2 | 0.1-1.0 s | first multi-bounce catch on Albert (4 bounces); detector 37 ms/frame |
| B5 | `--no-refine` | 0 | - | resting ball read 1-2.5 cm high: never armed; detector 56 ms (no faster) |
| B6, B7 | armed start | 0 | - | never armed (ball read 4 cm off centre before the camera calibration; >1 cm high after) |
| **B8** | **any drop (`--no-arm-rest`, now the default)** | **18** | **0.8 s, 5.4 bounces** | best 13 bounces in 1.5 s; 6.6 bounces/s; detector 52 ms/frame, 16.9 fps |

B8's catches end two ways: 5/18 the ball drifts off the edge (to u-, w+), ~10/18 the predictor loses the ball in the air
(last estimate 4-9 cm above the centre: not seen for 0.5 s). Paddle tilt rms 1.9-2.5 deg.

**What Albert's perception really is in bounce mode** (B4/B8, the Pi): 17 fps, ~165 ms capture to use (sim: 22 fps, 105 ms),
the detector 35-55 ms per frame (Mac 5 ms), and the ball above 2 cm found or accepted in about half the frames. In sim
(`SIM_CAM_FPS=17 SIM_AIR_MISS=0.5 --cam-latency 0.165`, 2 seeds x 60 s, `--hand`) the policy stops bouncing and mostly
holds the ball (1.2 bounces per catch, against 6-11 with the nominal camera): the sim degrades the right way, and the
detector's speed on the Pi is the main thing to fix.

### Next tests
1. **Detector speed on the Pi, offline (no joint control):** record ~20 s of full-resolution frames with the ball bounced
   by hand on the paddle (`albert.record_frames`), profile `find_ball` on the Pi, cut it to < 20 ms (likely: the in-air
   search ROI at a coarser step, refine only in the air, no re-measure). Goal: 21 fps, ~140 ms.
   **Done in code (12-01, not yet measured on the Pi):** the camera rotation cached, the in-air search region projected in
   one go, the blade region grown with one distance transform (was ~9 dilations), the silhouette fit without the hue and
   with a one-pass hole fill: Mac 4.1 -> 2.2 ms per frame (-47 %) on 60 rendered frames, outputs identical; in the whole
   sim pipeline (which also converts each frame) 5.2 -> 4.1 ms (-21 %). On the Pi that is 52 -> ~28-41 ms: maybe not yet
   21 fps. Check with the "detector: ... ms per frame" line of the next run. Checked after the change (12-01): sim bounce
   (nominal and robot-like camera), sim balance (44 s of 60), mock_real --bounce (4 catches, no errors, no DAMP).
2. **B9 = B8 with the faster detector**, 5-10 drops: compare catch length, bounces per catch, how catches end.
3. **Restitution** (still not done): drop from 30 cm on the still paddle, rebound expected 21-24 cm.
4. **Sim, then HF Jobs (ask first):** a few seeds with the robot-like camera to rank fixes (fps vs latency vs misses), then
   retrain `albert_bounce_v2` with them (17-22 fps, 105-170 ms, in-air misses) so it keeps bouncing when frames are missing.
5. Balance first, then bounce (asked on 12-01): needs a launch move (a short upward flick) and the hand-over to the bounce
   policy mid-flight; build and check it in sim first.

### 2026-12-01: v3 fine-tune for Albert's camera (HF Job 6b0efd2254072e8b7175058a, `jobs/bounce-v3-ad81161`)
`albert_bounce_v3` = v2 fine-tuned 500 iterations (38 min) with 15-22 fps, 120-180 ms, up to 60 % of in-air detections lost,
the predictor told 8 px, leans up to 16 deg, apex 2.5-5 cm. Whole sim pipeline, 6 seeds x 60 s, target 3 cm ("robot":
`SIM_CAM_FPS=17 SIM_AIR_MISS=0.5 --cam-latency 0.165`):

| Policy | Camera | Kept per drop (mean, median) | Bouncing of 60 s | Bounces per drop | Estimate error |
|---|---|---|---|---|---|
| v2 | nominal | 25.8 s, 24.2 | 52.8 s | 132 | 4.2 mm |
| v2 | robot | 1.6 s, 1.1 | 7.6 s | 3.7 | 16.9 mm |
| v3 | nominal | 9.2 s, 5.1 | 45.9 s | 44 | 4.7 mm |
| v3 | robot | 1.6 s, 0.9 | 10.2 s | 3.9 | 15.5 mm |

**v3 is no better with the robot's camera and worse with a good one: keep v2.** With the robot-like camera the ball
estimate is 4x worse (16 vs 4 mm) and both policies keep the ball ~1-1.5 s per drop, like Albert in B8 (0.8 s, 5.4
bounces): the sim now reproduces the robot, and the limit is the perception, not the policy. Next: rank fps vs latency vs
in-air misses in sim (which one costs most), then fix that one on the Pi (detector speed, in-air detection).

## 2026-12-02: which part of Albert's camera costs most

v2 in the whole sim pipeline, 60 s x 6 seeds, target 3 cm (HF job `jobs/bounce-camsweep-7aa33ea/`). Robot = 17 fps, 165 ms
capture-to-use, half the in-air detections lost (B8); nominal = 22 fps, 105 ms, none lost.

| Setup | Kept per drop (mean, median) | Bouncing of 60 s | Bounces per drop | Est error |
|---|---|---|---|---|
| nominal | 25.8 s, 24.2 s | 52.8 s | 132 | 4.2 mm |
| nominal, 17 fps | 9.7 s, 3.5 s | 45.9 s | 30 | 4.9 mm |
| nominal, 165 ms | **1.5 s, 0.8 s** | 19.3 s | 3.5 | 12.8 mm |
| nominal, 50% in-air lost | 10.3 s, 3.6 s | 47.5 s | 19 | 5.6 mm |
| robot | 2.1 s, 1.2 s | 11.5 s | 1.9 | 14.2 mm |
| robot, 22 fps | 2.1 s, 1.0 s | 16.7 s | 5.9 | 12.8 mm |
| robot, 105 ms | **4.7 s, 1.3 s** | 34.9 s | 8.7 | 6.9 mm |
| robot, none lost | 2.4 s, 1.2 s | 20.5 s | 3.5 | 12.9 mm |

**Latency is the cost.** The extra 60 ms alone brings the nominal camera down to Albert's level (1.5 s per drop, estimate 3x
worse), while the frame rate or the in-air misses alone cost much less. From robot, only cutting the latency helps a lot
(bouncing 11.5 → 34.9 s of 60). Next: measure where the 165 ms goes on the Pi (exposure and transfer, queue, detector ~52 →
~30 ms after the speed-up, loop), cut it, and check that the predictor extrapolates by the real frame age.

### Where the 165 ms goes (from B4-B7 logs and the code)

Capture to use (frames log, `t - t_capture`): B4 166 ms median (p10-p90 146-224), B6 158, B7 193, balance-mode B2_mpc 140.

| Stage | ms | Source |
|---|---|---|
| Camera to Python: exposure, encode, LiveKit SFU, jitter buffer, decode, I420 → RGB | ~115 (assumed fixed) | `camera_latency.json` (measure_latency, 20 fps) |
| Wait for the detector, then detect | ~35-55 (bounce), ~1 (balance) | detector log line |
| Wait for the next 50 Hz control step | 0-20 | loop |

- Even on the Pi, `connect("hybrid")` takes the camera over **LiveKit** (WebRTC: encode, SFU, jitter buffer, decode, RGB
  conversion in the SDK's `_to_frame`). That fixed ~115 ms is most of the delay; a local raw-frame path from Asimov Edge
  (shared memory, or UDP on 127.0.0.1) would remove most of it. That is a question for Menlo / Asimov Edge.
- The detector cost and the control step come on top (~50 ms in bounce mode); the detector speed-up should save ~15-20 ms.
- The ~80 ms p10-p90 spread of `t - t_capture` is all after reception (detector wait, detection, control step): the
  predictor already handles it exactly, since `BallKF3D.measure(t_cap, ...)` goes back to its state at each frame's own
  capture time and replays forward. What it does not know is how much the ~115 ms camera-to-Python part varies frame to
  frame (`t_capture` = received - one fixed latency). The SDK's `Frame.timestamp_ns` (the edge capture stamp from LiveKit's
  frame event) is ignored today: if it is a real capture time on the Pi's clock, using it per frame removes that error.
- Sim and training can now model that unknown variation: `SIM_CAM_JITTER=<sd s>` (run_policy --sim) and
  `train --cam-lat-jitter <max sd s>` give each frame its own delay while the estimator keeps assuming the fixed one.
  First single 20 s runs (nominal camera, seed 1): 0 ms 0.7 s per catch, est 17.7 mm; 10 ms 2.2 s, 21.4 mm; 30 ms
  0.7 s, 26.1 mm. Too short and noisy to conclude: needs the 6-seed sweep.
- `run_policy` now writes `<log>_timing.csv` on Albert (sequence, edge stamp, received, the frame's age when the detector
  picks it up and when it is done, wall clock) and prints a `camera timing:` line: B9 will show each part, and whether
  the edge stamp can be used.

## 2026-12-02: Albert's camera read directly

Albert's head camera is a USB UVC camera (292A-AR0230, `/dev/video0`, MJPEG 1280x720 at 30 fps). Asimov Edge decodes it in
Python, converts it to RGBA, LiveKit re-encodes it in software (the Pi 5 has no video encoder), and the SDK decodes it again:
21 fps, ~115 ms, and the SDK's `Frame.timestamp_ns` is stamped on reception (it comes ~4 ms after our own reading time,
+-2 ms), so no capture time. Read directly (`albert/direct_camera.py`, linuxpy + simplejpeg like Edge; Edge started with
`--no-camera` through asimovctl):

| | Edge + LiveKit | Direct |
|---|---|---|
| Frame rate | 21 fps | 31 fps |
| Kernel stamp (first USB packet) -> frame in Python | - | 28 ms (+-2) |
| -> decoded | - | 36 ms (+-3); decode 6 ms |
| Capture -> decoded | ~115 ms (measured, motion) | ~55-70 ms (estimated: stamp offset 20-35 ms) |
| Capture time per frame | none | kernel stamp - offset |

The offset (stamp - what the frame shows) is estimated at 25 ms without motion (`camera_latency_direct.json`); measure it
with `albert.measure_latency --direct-camera`, or fit it from a run's predictor residuals. A fixed short exposure
(`auto_exposure` manual, e.g. 5-10 ms) would make it constant and also cut the motion blur on the ball in the air.
`run_policy --direct-camera` and `measure_latency --direct-camera` connect over UDP only (Edge publishes no camera then).
While Edge's camera is off there is no live view; run recordings still work.

## 2026-12-04: the detector in Rust (`--rust-detector`)

`rust/ball_detect` ports `ball_camera._detect` (colour masks, blade region, blobs, ring test, brightness split) and
`refine_ball` to Rust, called through ctypes (`albert/ball_detect_rs.py`; build with `cargo build --release` in
`rust/ball_detect`). On 120 recorded sim frames (`tools/profile_detector.py record`, then `compare`) all 197 calls give the
same result (refine within 3e-11 px); per frame on the Mac 3.78 -> 0.64 ms mean, 7.5 -> 1.05 ms p90 (5.9x). In the whole sim
run (`run_policy --sim --bounce 0.03 0.03 --hand --duration 90`, seed 3) the detector line goes 4.8 -> 1.3 ms median and
11.0 -> 2.0 ms p95, and every catch, bounce and estimate is identical (the sim's camera delay is modelled, not the detector's
real time, so the sim cannot show the gain). The Pi (~10x slower in Python: 35-55 ms) is where it should matter: not yet
built or measured there (`cargo` on the Pi, then `tools/profile_detector.py compare` and a run with `--rust-detector`).

## 2026-12-04: delay jitter the predictor does not know about (HF Job, `jobs/bounce-jitter-f8780ce`)

`SIM_CAM_JITTER` = sd of a per-frame delay the estimator is not told about, `albert_bounce_v2`, 6 seeds x 60 s, 3 cm:

| setup | jitter | kept per drop | bouncing of 60 s | est mm |
|---|---|---|---|---|
| nominal (22 fps, 105 ms) | 0 | 14.5 s | 51.8 s | 4.6 |
| nominal | 15 ms | 10.1 s | 48.7 s | 4.9 |
| nominal | 30 ms | 7.2 s | 42.6 s | 5.6 |
| robot (17 fps, 165 ms, half the in-air frames lost) | 0 / 15 / 30 ms | 2.2 / 2.5 / 3.6 s | 15.6 / 14.7 / 21.6 s | 12-15 |

Unknown jitter costs a little with a good camera (30 ms: -18 % bouncing) and nothing visible under the robot's delay (noise
of 6 seeds). The direct camera's kernel stamps leave only the exposure's variation unknown (a few ms).

## 2026-12-04: `albert_bounce_v4`, trained for the direct camera (HF Jobs, `jobs/bounce-v4-ec9e82c`)

v3's recipe, started from v2, camera randomised to what `--direct-camera` should give: 25-31 fps, 60-100 ms latency, 10 ms
jitter (500 it, 8.7M steps, 66.5 min on cpu-xl, best training score 0.425). Eval at the direct camera's expected numbers
(31 fps, 78 ms, 5 ms unknown jitter), 6 seeds x 60 s, 3 cm:

| policy | in-air frames lost | kept per drop | bouncing of 60 s | bounces/drop | est mm |
|---|---|---|---|---|---|
| v2 | 0 | 3.7 s | 41.5 s (31.8-50.9) | 8.2 | 6.8 |
| v2 | half | 7.0 s | 46.6 s (40.5-50.8) | 7.0 | 5.7 |
| v3 | 0 | 2.1 s | 33.4 s (27.9-41.8) | 6.5 | 8.9 |
| v3 | half | 3.2 s | 35.2 s (27.3-40.5) | 10.0 | 8.8 |
| v4 | 0 | 3.2 s | 40.1 s (33.3-48.8) | 13.3 | 6.9 |
| v4 | half | 2.1 s | 31.0 s (24.0-40.6) | 8.9 | 9.0 |

v4 is not better than v2 (within the spread of 6 seeds with no frames lost, worse with half lost), and v3 is worse than both:
training on the faster camera did not help. On the robot with `--direct-camera --rust-detector`, keep `albert_bounce_v2`.
v4's checkpoints stay in the training repo (`jobs/bounce-v4-ec9e82c/albert_bounce_v4.tgz`), not in outputs/.

## 2026-12-06: the MPC's hit plan as policy inputs (`albert_bounce_v5`, HF Jobs, `jobs/bounce-v5plan-fade7bc`)

Is the bounce a planning problem the policy struggles to solve? v5 = v4's recipe and seed exactly, plus four inputs computed
from the observation's own ball inputs (`train.py --plan-obs`, `env.plan_features`: the bouncing MPC's hit plan, i.e. time to
the next impact, the blade tilt and upward speed wanted at it). Initialised from v2 with those inputs at zero weight. Training:
best score 0.428 (v4 0.425), same curve. Same eval as v4's (31 fps, 78 ms, 5 ms jitter, 6 seeds x 60 s, 3 cm):

| policy | in-air frames lost | kept per drop | bouncing of 60 s | est mm |
|---|---|---|---|---|
| v2 | 0 | 3.7 s | 41.5 s (31.8-50.9) | 6.8 |
| v2 | half | 8.9 s | 47.3 s (30.7-54.4) | 5.9 |
| v4 | 0 | 3.2 s | 40.1 s (33.3-48.8) | 7.1 |
| v4 | half | 3.0 s | 38.4 s (23.9-47.4) | 7.9 |
| v5 (plan) | 0 | 3.4 s | 40.4 s (34.4-45.9) | 6.5 |
| v5 (plan) | half | 3.1 s | 38.2 s (33.5-44.4) | 7.8 |

The plan changes nothing: v5 = v4 within the spread. The policy already gets the plan from its inputs; what limits it is the
ball estimate (bouncing time follows the estimate's error) and the arm, not the planning. The rows with half the frames lost
are not repeatable run to run (v2 46.6 -> 47.3 s, v4 31.0 -> 38.4 s against the 2026-12-04 eval; the dropped frames are random
and not seeded), so the v4 vs v2 gap there is mostly noise; the rows with none lost repeat exactly. Keep `albert_bounce_v2`.

## 2026-12-07: on Albert's Pi (no joint control)

* **Rust detector on the Pi** (cross-built on the Mac: `rust/ball_detect/build_pi.sh`; the Pi has no Rust toolchain;
  `albert/onboard.sh` copies the library). `tools.profile_detector compare` on the 120 recorded sim frames: all 197 calls
  identical; per frame 9.62 -> 1.79 ms mean, 18.3 -> 2.9 ms p90 (5.4x). On 60 live 1280 x 720 camera frames, whole-frame
  `detect`: step 4 17.6 -> 4.5 ms median, step 2 90.7 -> 18.0 ms, outputs identical on every frame.
* **Camera:** MJPEG at most 30 fps at every size (1920x1080, 1280x720, 640x480, 640x360, 320x240): no 60 fps mode. Exposure
  is automatic (aperture priority, 15.6 ms default; `exposure_time_absolute` in 100 us, 1-5000, settable with
  `auto_exposure=1`); a fixed shorter exposure is not tried yet (darker image: the detector's `min_val` would need checking).
* **Direct camera** (Edge runs with `--no-camera`): 31.2 fps by kernel stamp, none skipped; kernel stamp -> dequeued 28.2 ms
  median, -> decoded 37.7 ms (decode 7.8 ms). As on 12-02.
* Not done (needs the gantry, the E-Stop and the user): B9 = bounce with `--direct-camera --rust-detector`, `albert_bounce_v2`.

## 2026-12-07: B9 on the gantry (`--direct-camera --rust-detector`, `albert_bounce_v2`, 60 s, `logs/onboard/B9*`)

| Run | Camera | Detector | Catches | Per catch | Bouncing |
|---|---|---|---|---|---|
| B8 | Edge/LiveKit, 16.9 fps, ~165 ms | Python, 52 ms/frame | 18 | 0.8 s, 5.4 bounces | - |
| **B9** | **direct, 31 fps, 74 ms capture -> use (p90 82)** | **Rust, 4.3 ms/frame (p95 6.4)** | **13** | **0.5 s, 1.8 bounces** | **6.3 s of 60** |

The perception is now fast (no frame skipped, the detector took every frame) and the ball is seen: 171 of the 189
bouncing frames have a detection, 50 of 56 with the predictor at 2-5 cm, 22 of 30 above 5 cm. But the predictor
**rejects** them more the higher the ball: accepted 37/42 on the blade, 42/57 at 0.5-2 cm, 29/50 at 2-5 cm, 7/22 above 5 cm.
11 of 13 catches end the same way: the last detections are there and rejected, the predictor puts the ball 4-6 cm up (apexes
estimated up to 7.8 cm for a 3 cm target) and declares it lost. A gate that rejects more as the ball moves faster points at
the timing: the capture time is the kernel stamp - 25 ms, an estimate (camera_latency_direct.json), never measured; 30 ms
wrong is 3 cm at 1 m/s. Next: `albert.measure_latency --supported --direct-camera` (wrist wiggle on the gantry, 6 s) for
the real offset, then B10.

## 2026-12-07: direct camera offset measured, B10

`albert.measure_latency --supported --direct-camera` (wrist wiggle, 113 frames, correlation 0.92): **-15 ms**, i.e. the
image matches the joint reading stamped 15 ms *after* the frame's kernel stamp (the joint readings arrive late; what counts is
the camera against those readings, which also give the predictor the blade). The 25 ms estimate was 40 ms off (4 cm at
1 m/s). B10 = B9 with it:

| Run | Catches | Per catch | Bouncing of 60 s | Apex (target 3 cm) | Accepted: all / 0.5-2 cm / 2-5 cm / > 5 cm |
|---|---|---|---|---|---|
| B9 (+25 ms) | 13 | 0.5 s, 1.8 bounces | 6.3 s | 3.4 +- 2.0 cm | 67 % / 74 % / 58 % / 7 of 22 |
| B10 (-15 ms) | 14 | 0.6 s, 2.8 bounces | 8.4 s | 2.8 +- 1.5 cm | 78 % / 84 % / 69 % / 2 of 10 |

Better (apexes near the target for the first time), still short of B8's 5.4 bounces per catch. 12 of 14 catches end the
same way: two detections accepted, then two rejected, then lost. The frame log's det_u/w is the camera ray met with the blade
plane (balancing's measurement), not the 3D detection, so it cannot be compared with the predictor's 3D ball for a ball in
the air; the next step is offline: replay B10's 3D detections through BallKF3D with the logged blade poses and look at the
rejected innovations (which axis, before or after an impact, the depth from the radius) and the gate.

## 2026-12-07: why B9/B10's catches end (offline replay, `tools/replay_bounce_kf.py`)

The replay feeds a run's 3D detections (`_frames.csv`) and blade poses (`.jsonl` joint states at each control tick) through
BallKF3D as run_policy does, and applies run_policy's loss test after each measurement. On B10 it reproduces the run
exactly: every accept / reject decision, and every catch's end at the same moment.

**13 of B10's 14 catches (and 11 of B9's 13) end on the predictor's own reset:** three detections in a row outside its gate
(3.5 sd) reset it, and run_policy takes the empty predictor for a lost ball. The ball was still in view and on the paddle.
Two causes of the rejections:
* **The real paddle returns the ball lower than the predictor's restitution 0.87 (the sim's):** after a hit the detections are
  1.5-3 cm below the predicted ball, which is still rising to 3-7 cm. The accepted detections' bias along the normal
  goes -0.6 cm (e = 0.87), -0.4 (0.75), -0.2 (0.65).
* **Depth outliers early in a catch** (catches 3-5 of B10, 0.1-0.4 s): the detection is 6-10 cm nearer the camera along the
  ray than predicted (sd ~1 cm), the hand probably still near the ball.

Replayed (open loop: the arm did what it did; a catch counts as kept if the predictor is still on at the run's end):

| predictor | B10 accepted | B10 resets in catches | B10 catches kept | B9 accepted | B9 catches kept |
|---|---|---|---|---|---|
| as run (e 0.87, gate 3.5, reset after 3) | 78 % | 13 | 0 / 14 | 66 % | 1 / 13 |
| e 0.75, gate 4.5 | 87 % | 4 | 9 / 14 | 88 % | 11 / 13 |
| reset after 5 | 77 % | 1 | 13 / 14 | 73 % | 12 / 13 |
| e 0.75, gate 4.5, reset after 5 | 87 % | 0 | 12 / 14 | 92 % | 12 / 13 |

`run_policy --kf3 restitution=0.75 gate=4.5 reset_after=5` sets these for a run (the training keeps KF3_PARAMS: the sim's
ball has 0.87). Next on the gantry: B11 = B10 + that. Still to do: measure the paddle's restitution (drop test, open since
11-30) and look at the early depth outliers in B10's camera video.

## 2026-12-07: is there a paddle flat error? (logs B2, B9-B11)

* **Balancing runs of 12-01** (BallKF's online flat-error states, logged as bias_u/w): (-0.3, +1.2), (-0.9, +1.7), (-0.5, +0.2),
  (+0.9, -0.8) deg on the gantry, (-1.1, -1.35) free-standing: no common value.
* **Rolling while waiting (B9-B11):** only 3 clean stretches (the ball is mostly in the hand): not enough.
* **Bounces (B9-B11 replayed with the blade turned by a trial flat error, `replay_bounce_kf --tilt`, B11's --kf3):** the fit
  is flat within +-3 deg (innovation rms 1.8-2.2 cm, accepted 80-88 %, catches kept 22-28 of 32); with no tilt, the accepted
  detections' mean error is ~1 mm sideways. The predictor's blade is right within ~1 deg.
* The user may have moved the paddle in its holder between runs: a fixed calibration would not hold anyway.

So the steady drift of the ball to (u-, w+) in B8-B11 (mean -1.5, +1.8 cm in catches, the edge it leaves by) is tracked
correctly by the predictor and comes from the policy not centring it: an offset between the tilt the policy believes it
commands and the one it gets. Options: an online estimate of that offset (the slow mean of the ball's position, or BallKF-style
bias states) fed back as a correction of the policy's blade-gravity input, a few seconds of balancing first to start it.

## 2026-12-07: B12, and an online flat-error correction (`run_policy --tilt-adapt`)

**B12** (= B11, 90 s, paddle untouched): 12 catches, 0.88 s per catch (median 0.91), 5.9 apexes per catch (max 16), 10.6 s
bouncing: the most on Albert so far (B10 0.58 s / 4.4; B11's 1.22 s was 5 catches). The ball sat to (u-, w+) in 10 of 12
catches, (-1.6, +2.1) cm on average, steady through the session; 6 catches ended off that edge, 3 on a predictor reset.

**`--tilt-adapt GAIN`:** while bouncing, the policy's in-plane blade gravity gets a correction that integrates the predictor's
ball position (GAIN unit g per s per blade radius, bounded by `--tilt-adapt-max`, 0.06 g = 3.4 deg), kept across catches: a
steady offset of the ball becomes the tilt the policy then leans against. `SIM_ARM_OFFSET` (sim_robot) gives the sim arm an
encoder zero offset; "0 0 -0.0225 0 0.02" tilts the blade ~1.15 deg per axis towards u-, w+ like Albert's drift.
Sim, direct camera (31 fps, 78 ms, 5 ms jitter), 3 seeds x 60 s:

| setup | bouncing of 60 s (seeds 3, 4, 5) | mean | bounces per catch | correction learnt (u, w) |
|---|---|---|---|---|
| no offset, no correction | 24.2, 41.2, 38.8 s | 34.7 s | 4.2, 2.2, 6.6 | - |
| 1.15 deg offset, no correction | 19.0, 21.4, 16.8 s | 19.1 s | 3.1, 3.9, 3.4 | - |
| offset + `--tilt-adapt 0.03` | 41.0, 42.8, 46.8 s | 43.5 s | 20.9, 38.2, 32.6 | (-1.3..-2.0, +0.9..+1.7) deg |
| no offset + `--tilt-adapt 0.03` | 43.2, 52.7, 44.8 s | 46.9 s | 19.1, 16.7, 3.4 | (-1.0..+0.2, +0.5..+2.2) deg |

A 1.15 deg flat error costs 45 % of the bouncing; the correction recovers all of it and more: even with no offset it finds
0.5-2 deg (the policy's own centring bias in the sim) and bounces longer. Next: B13 = B12 + `--tilt-adapt 0.03`.

## 2026-12-07: B13 = B12 + `--tilt-adapt 0.03` (90 s)

17 catches, 1.20 s per catch (median 1.04), 20.4 s bouncing of 90 (B12: 10.6 of 60), 7.1 apexes per catch, best catches
3.9 s / 26 and 3.8 s / 18. The correction grew towards (u-, w+) as in sim, but reached its bound (3.44 deg per axis, 0.06 g)
by catch 10 and stayed there; the ball still sat at (-1.6, +1.5) cm on average: on Albert the policy leans less against a
given correction than in sim (sim settled at 1-2 deg). Next: a higher bound (--tilt-adapt-max 0.1).

**"It does not see the ball on the paddle and does not start"** (the user): the long stretches without detection while
waiting are the ball in the hand or away (camera video). One real miss: the ball resting at the blade's far edge, found in
73 % of the frames around it: the on-blade test wants red rubber around 35 % of the ball's ring (`min_red_ring`), and at the
edge half of it is carpet. Also by design a catch starts only on a falling ball (dropped from a few cm), not on one put down
and left: a resting ball needs the launch move (not built yet).

**Higher apex with v2 (sim, direct camera, `--tilt-adapt 0.03`, 3 seeds x 60 s):** target 3 cm 43.2 / 52.7 / 44.8 s bouncing,
16.7-19.1 bounces per catch on two seeds; target 5 cm (the top of v2's training range, 2.5-5 cm) 39.7 / 35.1 / 34.8 s, 2.9-5.8
bounces per catch, more holding than bouncing (0.9-3.0 bounces/s). v2 is best near 3 cm; a medium bounce (8-15 cm: 9-12
frames per flight against ~5 at 3 cm, more time for the arm per hit) needs a policy trained for it.

## 2026-12-07: B14 = B13 with `--tilt-adapt-max 0.1` (90 s)

18 catches, 1.34 s per catch (median 1.08), 24.0 s bouncing of 90 = 16.0 s per minute (B12 10.6, B13 13.6), 8.1 apexes per
catch, best 3.1 s / 22 and 3.5 s / 18. With room to grow, the correction pulls the ball back towards the centre as it learns:
catches 1-9 sat at (-2.3, +2.5) cm on average (unweighted mean of the catches), 0.82 s and 4.6 apexes each; catches 10-18 at (-0.4, +1.0) cm, 1.87 s and
11.6 apexes. (The correction's value is printed by the run, not logged: add it to the log.)

**The correction is now kept between runs and logged** (`run_policy`, 12-07): written to `albert/tilt_correction.json`
(`_sim.json` in sim; not in git, synced back by onboard.sh like the calibrations) at each catch's end and at the session's
end, and the next `--tilt-adapt` run starts from it (`--tilt-adapt-init zero` after moving the paddle in its holder). The
control log has `corr_u`, `corr_w` (unit g). Sim check, 1.15 deg offset, two 20 s runs in a row: the second started at
(-1.6, +2.4) deg and bounced 13.0 s against 7.4. It kept growing, to (-2.9, +4.1) deg, past the offset: the integrator has no
leak, so it also takes up the policy's own centring bias; if it sits at the bound on Albert, a leak or a lower gain is next.

## v6: medium bounces (8–15 cm), sim result

HF job 6b16847ddccc34da945cd495, 800 iterations from v2, 13.9 M steps. Eval: 6 runs of 60 s per row.

| policy | target | bouncing of 60 s | kept per drop | apex reached |
|---|---|---|---|---|
| v2 | 3 cm | 41.5 s | 3.7 s | 4.0 cm |
| v6 | 10 cm | 20.5 s | 0.9 s | 8.1 cm |
| v6 | 13 cm | 16.3 s | 0.8 s | 8.1 cm |

v6 is worse than v2: it holds the ball half as long and never reaches its target apex (8 cm whatever the target). Medium bounces are not easier for this setup. v2 at 3 cm stays the robot policy; v6 is not synced to Albert.

## B15: the correction saved between runs, first run from zero

Same as B14 (`--tilt-adapt 0.03 --tilt-adapt-max 0.1`), started from zero. 26 catches, 27.6 s bouncing in 90 s (18.4 s per minute; B14 16.0), 5.5 bounces per catch, apex 3.3 ± 1.7 cm.

The correction grew steadily and never settled: (−0.6, +1.4)° at 22 s, (−1.9, +2.9)° at 45 s, (−4.6, +3.8)° at 68 s, (−5.0, +5.0)° at the end. It touched the 0.1 g bound (5.7°) 4 % of the time. Catches got longer as it grew: the first half of the run bounced 9.3 s, the second 18.2 s, and the last three catches (correction about 5°) lasted 3.0, 2.3 and 2.2 s with 15–20 bounces each. Saved (−5.0, +5.0)° for B16.

## B16: from the saved correction, bound 0.15 g

Started from B15's (−5.0, +5.0)°. 28 catches, 26.4 s bouncing in 90 s (17.6 s per minute, B15 18.4), 0.9 s and 4.6 bounces per catch. The correction kept drifting, to (−7.7, +6.8)° at most and (−6.5, +6.5)° at the end, without longer catches: it is no longer the limit.

Why catches end (replay of the loss test, B15 / B16): off the blade 7 / 9, predictor reset 11 / 8, ball unseen for 0.5 s 9 / 12. Perception in catches: 32 / 36 % of frames have no detection, and the predictor rejects 25 % of the rest (rejected detections sit about 4 cm nearer the camera along the ray and 2 cm higher than predicted). About half the frames during a catch are usable, i.e. 2–3 per 0.16 s bounce at 3 cm.

## 2026-12-08: step back. Is it the controller or the perception? (sim, `tools/eval_bounce.py`, 18 x 20 s, gantry)

**Rhythmic bouncing (`albert/rhythm_bounce.py`, `eval_bounce rhythm`).** The paddle strokes up and down on its own clock at
the target apex's bounce frequency, meeting the ball on the decelerating upstroke so the bounce height corrects itself, with
the camera used only to start the clock and to tilt the ball back to the centre (the bouncing MPC's tracking and IK). Even
with the true ball state it keeps the ball 1.4 s at 3 cm and 1.6 s at 10 cm, against v2's 10.4 / 15.4 s. The bounce height
does lock to the stroke, but the arm follows a 3.5–6 Hz stroke poorly (the blade sags up to 3 cm) and the ball walks off
sideways. A dead end on this arm. Kept as code for the record.

**v2 down a perception ladder (time kept per drop):**

| perception in sim | 3 cm | 6 cm |
|---|---|---|
| true ball state (`ideal`) | 10.4 s (44 % full 20 s) | 15.4 s |
| perfect detector, 30 fps, 40–60 ms: the predictor's error only (`clean`) | 4.4 s | 7.9 s |
| 30 fps, 40–60 ms, the noise, outliers and drops of `REALISTIC` (`fast`) | 2.3 s | |
| Albert's older camera timing (`albert`) | 1.5 s | |
| B15/B16's measured misses: drops and outliers up to 50 % (`measured`) | 1.0 s | |

Albert in B15/B16 keeps the ball about 1 s per catch, so the `measured` sim reproduces the robot. The policy is not the limit:
each step of worse perception roughly halves the time, 10x in all. With good perception a higher apex is better (6 cm beats
3 cm), the reverse of what the noisy camera showed.

**Where the detector misses on Albert (B16, frames in catches).** No detection: 20 % with the ball on the blade (predicted
height < 0.5 cm), 28 % at 0.5–1.5 cm, 39 % at 1.5–3 cm, 50 % at 3–6 cm; 30 % in the blade's middle, 60 % beyond 5 cm from the
centre. Misses come in runs (many of 5–15 frames, 0.17–0.5 s, enough for the 0.5 s unseen test). The silhouette fit
(`refine_ball`) threw away 379 of 1413 coarse detections (27 %), so it alone makes most of the gaps. Detections the
predictor rejects sit about 4 cm nearer the camera along the ray: an apparent radius too large, which is the silhouette
fit's or the blob's size.

Next: record full-resolution crops of every frame on Albert (`--ball-crops`) and fix the detector offline on them: why the
silhouette fit fails, the in-air search, and the blade's edge.

## 2026-12-08: three controller changes

1. **`run_policy --recover S`.** When the predictor loses the ball (a reset after rejections, or unseen for 0.5 s) but last had it over the blade, the blade goes back to level and the predictor restarts from the next two consistent detections; the policy resumes if the ball is found over the blade within S s, otherwise the catch ends as before. A ball off the blade, below it or too high still ends the catch at once. In B15/B16 about two thirds of the catches ended on a reset or unseen ball. The whole-pipeline sim (`run_policy --sim`, `SIM_DROP` added: frames lost at any height) was no test of it: there the ball ends up resting on the blade for most of the run. To be judged on Albert.
2. **`albert_bounce_v7` (HF Job 6b1814b3126924c4c8502d8c, `jobs/bounce-v7-unc-4f206c5`).** v2 fine-tuned with the predictor's confidence as two more inputs (`train.py --unc-obs`: time since the last accepted detection / 0.5 s, position sd / 3 cm, `BallKF3D.confidence`) on the camera measured in B15/B16 (up to half the frames dropped, up to half the rest outliers, 60 % in-air misses, 28–31 fps, 50–100 ms), target apex 2.5–6 cm, 800 iterations. The job then runs `eval_bounce` for v2 and v7 on the measured, fast, clean and ideal cameras at 3 and 6 cm.
3. **Relaunching a ball at rest: not built.** The arm brakes slower than gravity (sim, the policy cannot launch a resting ball either), so an upward stroke cannot throw the ball off the blade. A ball at rest still needs a drop by hand.

**Faster camera, same detector (sim, v2, time kept per drop, 3 / 6 cm):** 30 fps (`fast`) 2.3 / 3.2 s; 60 fps with the same noise, outliers and drops (`cam60`) 1.9 / 2.3 s; 120 fps global shutter with low noise (`gs120`) 3.4 / 4.6 s; a perfect detector at 30 fps (`clean`) 4.4 / 7.9 s. Frame rate alone buys nothing; clean detections (no misses, no outliers, accurate size) are what count.
