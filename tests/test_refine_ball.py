"""Bounce mode detector: refine_ball recovers the centre and radius of a ball lit from above (its lower part in shade, below
the colour threshold), where the colour blob's area gives a short radius and a high centre; BallKF3D.state_at follows the
filter's history through a bounce. Run: python tests/test_refine_ball.py (or pytest)."""
import numpy as np

from albert.ball_camera import BALL_WHITE, detect, refine_ball
from asimov_pp.estimator import KF3_PARAMS, BallKF3D


def shaded_ball(cx=200.3, cy=150.7, r=26.0, shade_from=-0.1, size=(300, 400)):
    """A white ball on a saturated blue background: full brightness at the top, darkening to 0.2 below `shade_from` (a
    fraction of the radius below the centre), anti-aliased edge."""
    h, w = size
    Y, X = np.mgrid[:h, :w].astype(float)
    d = np.hypot(X - cx, Y - cy)
    cover = np.clip(r + 0.5 - d, 0, 1)
    below = np.clip(((Y - cy) / r - shade_from) / (1 - shade_from), 0, 1)
    v = 0.95 - 0.75 * below
    img = np.zeros((h, w, 3))
    img[...] = [0.25, 0.4, 0.75]  # blue floor
    ball = np.stack([v, v, 0.98 * v], -1)
    img = img * (1 - cover[..., None]) + ball * cover[..., None]
    return (255 * img).astype(np.uint8), (cx, cy, r)


def test_refine_shaded_ball():
    img, (cx, cy, r) = shaded_ball()
    coarse = detect(img, BALL_WHITE, step=4, min_red_ring=0.0, on_blade=False, r_px=r, expect=(cx, cy))
    assert coarse is not None
    assert coarse[2] < 0.95 * r  # the shaded part is not in the colour blob
    ref = refine_ball(img, coarse, BALL_WHITE)
    assert ref is not None
    assert abs(ref[0] - cx) < 0.7 and abs(ref[1] - cy) < 0.7, ref
    assert abs(ref[2] / r - 1) < 0.03, ref


def test_state_at_through_a_bounce():
    kf = BallKF3D(dt=0.02, **KF3_PARAMS)
    blade = (np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3))
    z0 = 0.02 + 0.005
    t, p, v = 0.0, np.array([0.0, 0.0, z0 + 0.05]), np.zeros(3)
    kf.step(t, blade)
    kf.measure(t, p, np.eye(3) * 1e-6)
    t += 0.02  # the filter starts from two consistent detections
    kf.step(t, blade)
    assert kf.measure(t, p + np.array([0, 0, -0.5 * 9.81 * 0.02 ** 2]), np.eye(3) * 1e-6)
    for _ in range(25):  # free fall onto the blade (0.1 s to impact) and back up
        t += 0.02
        kf.step(t, blade)
    x_now = kf.state()
    past = kf.state_at(t - 0.105)
    assert past is not None
    # back in free flight from now would put the ball below the blade; the history has it above it
    back = x_now[:3] - x_now[3:] * 0.105 + 0.5 * np.array([0, 0, -9.81]) * 0.105 ** 2
    assert past[0][2] > z0 - 0.003, past[0]
    assert back[2] < past[0][2] or x_now[5] < 0


if __name__ == "__main__":
    test_refine_shaded_ball()
    test_state_at_through_a_bounce()
    print("ok")
