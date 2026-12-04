"""ball_camera._detect in Rust (rust/ball_detect, built with `cargo build --release` there), through ctypes. Experimental: same
blobs as the Python version on the recorded sim calls (tools/profile_detector.py compare).

    import albert.ball_detect_rs as rs; rs.install()   # ball_camera.detect() / detect_roi() then use the Rust core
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
_out = np.zeros(4 * 256)


def _detect(rgb, ball, min_area, step, min_red_ring, r_px, size_lim=(0.5, 1.7), on_blade=True):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.strides[2] != 1:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return []
    white = ball["color"] == "white"
    hue = ball.get("hue", (0.0, 0.0))
    n = _lib.bd_detect(rgb.ctypes.data, h, w, rgb.strides[0], rgb.strides[1], step, int(white), ball.get("max_sat", 0.0),
                       ball["min_val"], hue[0], hue[1], ball.get("min_sat", 0.0), float(min_area), float(min_red_ring),
                       float("nan") if r_px is None else float(r_px), size_lim[0], size_lim[1], int(on_blade),
                       _out.ctypes.data, 256)
    return [(float(x), float(y), float(r), float(a)) for x, y, r, a in _out[:4 * min(n, 256)].reshape(-1, 4)]


def install():
    import albert.ball_camera as bc
    bc._detect = _detect
