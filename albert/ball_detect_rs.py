"""ball_camera._detect and refine_ball in Rust (rust/ball_detect, built with `cargo build --release` there), through ctypes. Experimental: same
blobs as the Python version on the recorded sim calls (tools/profile_detector.py compare).

    import albert.ball_detect_rs as rs; rs.install()   # ball_camera.detect() / detect_roi() / refine_ball() then use Rust
                                                       # (run_policy --rust-detector)
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

_LIB = Path(__file__).resolve().parents[1] / "rust/ball_detect/target/release" / (
    "libball_detect.dylib" if sys.platform == "darwin" else "libball_detect.so")
_lib = ctypes.CDLL(str(_LIB))
_d, _z, _i = ctypes.c_double, ctypes.c_size_t, ctypes.c_int
_lib.bd_detect.restype = _z
_lib.bd_detect.argtypes = [ctypes.c_void_p, _z, _z, ctypes.c_ssize_t, ctypes.c_ssize_t, _z, _i, _d, _d, _d, _d, _d, _d, _d, _d,
                           _d, _d, _i, ctypes.c_void_p, _z]
_lib.bd_refine.restype = _i
_lib.bd_refine.argtypes = [ctypes.c_void_p, _z, _z, ctypes.c_ssize_t, ctypes.c_ssize_t, _d, _d, _d, _i, _d, _d, _d, _d, _d, _d,
                           _d, _i, _d, _d, ctypes.c_void_p]


def _u8(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.strides[2] != 1:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    return rgb


def _ball_args(ball):
    hue = ball.get("hue", (0.0, 0.0))
    return int(ball["color"] == "white"), ball.get("max_sat", 0.0), ball["min_val"], hue[0], hue[1], ball.get("min_sat", 0.0)


def _detect(rgb, ball, min_area, step, min_red_ring, r_px, size_lim=(0.5, 1.7), on_blade=True):
    rgb = _u8(rgb)
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return []
    out = np.empty(4 * 64)
    n = _lib.bd_detect(rgb.ctypes.data, h, w, rgb.strides[0], rgb.strides[1], step, *_ball_args(ball), float(min_area),
                       float(min_red_ring), float("nan") if r_px is None else float(r_px), size_lim[0], size_lim[1],
                       int(on_blade), out.ctypes.data, 64)
    return [(float(x), float(y), float(r), float(a)) for x, y, r, a in out[:4 * min(n, 64)].reshape(-1, 4)]


def refine_ball(rgb, det, ball=None, inside_px=1.0, outside_px=2.0, iters=5, shade=0.5, r_hint=None):
    from albert.ball_camera import BALL_WHITE
    rgb, ball = _u8(rgb), ball or BALL_WHITE
    out = np.empty(3)
    ok = _lib.bd_refine(rgb.ctypes.data, rgb.shape[0], rgb.shape[1], rgb.strides[0], rgb.strides[1], float(det[0]),
                        float(det[1]), float(det[2]), *_ball_args(ball), inside_px, outside_px, iters, shade,
                        float("nan") if r_hint is None else float(r_hint), out.ctypes.data)
    return (float(out[0]), float(out[1]), float(out[2])) if ok else None


def install():
    import albert.ball_camera as bc
    bc._detect, bc.refine_ball = _detect, refine_ball
    rp = sys.modules.get("albert.run_policy")
    if rp is not None:  # it imported refine_ball by name
        rp.refine_ball = refine_ball
