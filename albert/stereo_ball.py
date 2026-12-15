"""The ball in the Gemini 335's infrared pair (albert/gemini_camera.py): found in the left image, matched on the same row of the
right one, triangulated. Height then comes from the disparity, not from the ball's apparent size (the head camera's ~4 cm
error along the line of sight, docs/bounce.md).

Detection is a bright (or dark) round blob against its surroundings: the image minus a grey opening (a "top hat") bigger than
the ball, so slow shading and the paddle's own brightness drop out, thresholded at several times the noise. The ball has to
have about the expected size (from the camera model: f * BALL_R / depth) and be round. It works at half resolution, then
re-centres at full resolution with the contrast as weight (sub-pixel centres: the disparity's precision is the depth's).

In the right image only the same rows are searched (the pair is rectified), over the disparities of 0.15-1.0 m, and the match
must agree with the left blob in size and with the depth the blob's size gives (within a factor ~1.7: a wrong pairing with
another bright spot on the row is off in depth by tens of cm, reBot's 20 % failure mode).

At 0.45 m (f = 376 px, B = 50.4 mm): disparity 42 px; 0.3 px of centre noise -> 3 mm across, ~4 mm along the line of sight.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

BALL_R = 0.020
CENTRE_PX_STD = 0.35   # per image, after re-centring (assumed; to be measured on Albert with the ball at rest)
CALIB_STD = 0.003      # the camera pose in the head, the arm model: a floor on every axis (m)


def _load_rs():
    """rust/ball_detect's sb_blobs / sb_disc_peaks (src/stereo.rs), or None: not built, or STEREO_BALL_PY=1."""
    if os.environ.get("STEREO_BALL_PY"):
        return None
    lib = Path(__file__).resolve().parents[1] / "rust/ball_detect/target/release" / (
        "libball_detect.dylib" if sys.platform == "darwin" else "libball_detect.so")
    try:
        L = ctypes.CDLL(str(lib))
        L.sb_blobs, L.sb_disc_peaks  # an older build without them
    except (OSError, AttributeError):
        return None
    z, ss, d, i, p = ctypes.c_size_t, ctypes.c_ssize_t, ctypes.c_double, ctypes.c_int, ctypes.c_void_p
    L.sb_blobs.restype = z
    L.sb_blobs.argtypes = [p, z, z, ss, ss, ss, ss, ss, d, i, d, d, d, d, z, p, z]
    L.sb_disc_peaks.restype = z
    L.sb_disc_peaks.argtypes = [p, z, z, ss, ss, ss, ss, ss, d, d, z, p]
    return L


_RS = _load_rs()
RUST = _RS is not None   # blobs() / disc_peaks() run in Rust on uint8 images (the same results: tests/test_stereo_ball.py)


def _rs_img(img):
    img = np.asarray(img)
    if img.dtype != np.uint8 or img.ndim != 2:
        return None
    return img if img.strides[1] == 1 else np.ascontiguousarray(img)


def _rs_roi(img, roi):
    H, W = img.shape
    return (0, 0, W, H) if roi is None else tuple(int(v) for v in roi)


def blobs(img, roi=None, r_px=None, polarity=1, min_contrast=10.0, k_noise=6.0, size_lim=(0.5, 1.7), step=2):
    u8 = _rs_img(img) if RUST else None
    if u8 is None:
        return _blobs_py(img, roi, r_px, polarity, min_contrast, k_noise, size_lim, step)
    out = np.empty(4 * 32)
    n = _RS.sb_blobs(u8.ctypes.data, u8.shape[0], u8.shape[1], u8.strides[0], *_rs_roi(u8, roi),
                     float("nan") if not r_px else float(r_px), 1 if polarity > 0 else -1, float(min_contrast),
                     float(k_noise), float(size_lim[0]), float(size_lim[1]), int(step), out.ctypes.data, 32)
    return [tuple(float(v) for v in b) for b in out[:4 * min(n, 32)].reshape(-1, 4)]


def _blobs_py(img, roi=None, r_px=None, polarity=1, min_contrast=10.0, k_noise=6.0, size_lim=(0.5, 1.7), step=2):
    """Round blobs brighter (polarity 1) or darker (-1) than their surroundings in img[roi] (x0, y0, x1, y1).
    Returns [(x, y, r, contrast)] in full-resolution pixels, best first (size closest to r_px, then contrast)."""
    H, W = img.shape
    x0, y0, x1, y1 = (0, 0, W, H) if roi is None else (max(0, int(roi[0])), max(0, int(roi[1])), min(W, int(roi[2])), min(H, int(roi[3])))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    sub = img[y0:y1:step, x0:x1:step].astype(np.float32)
    rs = (r_px if r_px else 20.0) / step
    k = int(2.6 * rs) | 1
    if polarity > 0:
        th = sub - ndimage.grey_opening(sub, size=(k, k))
    else:
        th = ndimage.grey_closing(sub, size=(k, k)) - sub
    med = np.median(th)
    noise = 1.4826 * np.median(np.abs(th - med)) + 0.5
    thr = max(min_contrast, med + k_noise * noise)
    lab, n = ndimage.label(th > 0.5 * thr)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    peak = ndimage.maximum(th, lab, idx)
    area = ndimage.sum_labels(np.ones_like(th), lab, idx)
    out = []
    slices = ndimage.find_objects(lab)
    for i in np.nonzero((peak > thr) & (area >= 4))[0]:
        sy, sx = slices[i]
        ys, xs = np.nonzero(lab[sy, sx] == i + 1)
        ys, xs = ys + sy.start, xs + sx.start
        bh, bw = sy.stop - sy.start, sx.stop - sx.start
        r = np.sqrt(area[i] / np.pi)
        if not (0.6 < bw / bh < 1.6 and area[i] / (bw * bh) > 0.5):
            continue  # not round: a stripe, an edge, a hand
        if r_px and not (size_lim[0] * rs <= r <= size_lim[1] * rs):
            continue
        if not r_px and not (2.0 <= r * step <= 80.0):
            continue
        out.append((x0 + step * xs.mean(), y0 + step * ys.mean(), step * r, float(peak[i])))
    if not out:
        return []
    out = [refine(img, b, polarity) or b for b in out]
    key = (lambda b: (abs(b[2] / r_px - 1.0), -b[3])) if r_px else (lambda b: -b[3] * b[2])
    return sorted(out, key=key)


def refine(img, blob, polarity=1):
    """Full-resolution centre and radius of a blob: contrast-weighted centroid in a window of 2 radii, the blob as the pixels
    above half its contrast. None if the window leaves the image."""
    x, y, r, c = blob
    H, W = img.shape
    R = int(np.ceil(2.0 * r)) + 2
    xa, ya, xb, yb = int(x) - R, int(y) - R, int(x) + R + 1, int(y) + R + 1
    if xa < 0 or ya < 0 or xb > W or yb > H:
        return None
    win = img[ya:yb, xa:xb].astype(np.float32) * polarity
    ring = np.ones_like(win, bool); ring[2:-2, 2:-2] = False
    bg = np.median(win[ring])
    v = win - bg
    pk = np.percentile(v, 99)
    if pk <= 0:
        return None
    m = v > 0.5 * pk
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    cy, cx = R, R  # the component under the coarse centre (or the biggest)
    li = lab[cy, cx] if lab[cy, cx] else 1 + int(np.argmax(ndimage.sum_labels(m, lab, np.arange(1, n + 1))))
    sel = lab == li
    w = v * sel
    tot = w.sum()
    if tot <= 0:
        return None
    ys, xs = np.mgrid[ya:yb, xa:xb]
    return (float((w * xs).sum() / tot), float((w * ys).sum() / tot), float(np.sqrt(sel.sum() / np.pi)), float(pk))


def match_right(R_img, left, f, baseline, z_range=(0.15, 1.0), polarity=1, expect_d=None):
    """The left blob (x, y, r, c) in the right image: same rows, disparity for z_range. Returns (x_right, r) or None."""
    xl, yl, rl, _ = left
    dmin, dmax = f * baseline / z_range[1], f * baseline / z_range[0]
    roi = (xl - dmax - 2 * rl - 4, yl - 2 * rl - 4, xl - dmin + 2 * rl + 5, yl + 2 * rl + 5)
    best, best_cost = None, np.inf
    z_r = f * BALL_R / rl  # the depth the blob's size gives
    for xr, yr, rr, _ in blobs(R_img, roi, r_px=rl, polarity=polarity, size_lim=(0.6, 1.5)):
        d = xl - xr
        if not dmin <= d <= dmax or abs(yr - yl) > max(2.0, 0.2 * rl):
            continue
        z_d = f * baseline / d
        if not 0.6 < z_d / z_r < 1.7:
            continue  # paired with another bright spot on the row: the depth disagrees with the ball's size
        cost = abs(yr - yl) + 3.0 * abs(rr / rl - 1.0) * rl + (0.5 * abs(d - expect_d) if expect_d is not None else 0.0)
        if cost < best_cost:
            best, best_cost = (xr, rr), cost
    return best


def refine_xr(L, R, xl, yl, r, xr0, f, baseline, rows=1):
    """The ball's x in the right image by normalised correlation of its left patch (a 1.6 r box) along the same rows, sub-pixel
    (parabola), over the disparities from xr0 +-6 px and the ball's size (0.7-1.4x). A peak match can sit on another bright
    spot of the row: on Albert's bright infrared paddle the disparity was off by up to 6 px (4 cm, 2026-12-15 poses).
    Returns xr or None (no clear peak)."""
    h = int(np.ceil(1.6 * r)); xi, yi = int(round(xl)), int(round(yl))
    H, W = L.shape
    if xi - h < 0 or yi - h - rows < 0 or xi + h + 1 > W or yi + h + rows + 1 > H:
        return None
    tpl = L[yi - h:yi + h + 1, xi - h:xi + h + 1].astype(np.float32)
    tpl = tpl - tpl.mean(); tn = float(np.sqrt((tpl * tpl).sum()))
    if tn < 1e-3:
        return None
    d_size = baseline * r / BALL_R  # f B / (f R / r)
    d_lo = int(np.floor(min(xl - xr0 - 6, 0.7 * d_size))); d_hi = int(np.ceil(max(xl - xr0 + 6, 1.4 * d_size)))
    best = (-2.0, None, None)
    for dy in range(-rows, rows + 1):
        y0 = yi + dy - h
        x_lo, x_hi = max(xi - d_hi - h, 0), min(xi - d_lo + h + 1, W)
        if x_hi - x_lo < 2 * h + 3:
            continue
        strip = R[y0:y0 + 2 * h + 1, x_lo:x_hi].astype(np.float32)
        win = np.lib.stride_tricks.sliding_window_view(strip, tpl.shape)[0]  # (n, 2h+1, 2h+1)
        wm = win - win.mean(axis=(1, 2), keepdims=True)
        ncc = (wm * tpl).sum(axis=(1, 2)) / (np.sqrt((wm * wm).sum(axis=(1, 2))) * tn + 1e-6)
        k = int(np.argmax(ncc))
        if ncc[k] > best[0]:
            best = (float(ncc[k]), ncc, k + x_lo + h)
    score, ncc, xc = best
    if ncc is None or score < 0.6:
        return None
    k = int(np.argmax(ncc))
    sub = 0.0
    if 0 < k < len(ncc) - 1:
        a, b, c = ncc[k - 1], ncc[k], ncc[k + 1]
        den = a - 2 * b + c
        sub = 0.5 * (a - c) / den if den < 0 else 0.0
    return float(xc + sub + (xl - xi))  # the left patch was centred on the rounded pixel


def _disc_score(sub, r):
    """Mean brightness inside the ball (a 1.2 r square) minus the 40th percentile of 16 points on a ring at 1.5 r: high for a bright disc of
    radius r even when fingers cover part of its surroundings (a top hat / roundness test merges the ball with the hand)."""
    m_in = ndimage.uniform_filter(sub, size=max(3, int(1.2 * r) | 1), mode="nearest")  # a square inside the ball
    sm = ndimage.uniform_filter(sub, 3)
    ring = np.stack([np.roll(sm, (-int(round(1.5 * r * np.sin(a))), -int(round(1.5 * r * np.cos(a)))), (0, 1))
                     for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
    score = m_in - np.partition(ring, 6, axis=0)[6]  # ~40th percentile of the ring
    b = int(1.6 * r) + 1
    score[:b] = score[-b:] = 0; score[:, :b] = score[:, -b:] = 0
    return score


def disc_peaks(img, roi, r_px, min_score=12.0, n=3):
    u8 = _rs_img(img) if RUST else None
    if u8 is None:
        return _disc_peaks_py(img, roi, r_px, min_score, n)
    out = np.empty(4 * n)
    k = _RS.sb_disc_peaks(u8.ctypes.data, u8.shape[0], u8.shape[1], u8.strides[0], *_rs_roi(u8, roi), float(r_px),
                          float(min_score), int(n), out.ctypes.data)
    return [tuple(float(v) for v in b) for b in out[:4 * k].reshape(-1, 4)]


def _disc_peaks_py(img, roi, r_px, min_score=12.0, n=3):
    """Bright discs of radius ~r_px in img[roi], hand-tolerant (_disc_score): [(x, y, r_px, score)] best first, the centre
    sub-pixel from the score's peak at full resolution (not a centroid, which a touching hand would pull)."""
    H, W = img.shape
    x0, y0 = max(0, int(roi[0])), max(0, int(roi[1]))
    x1, y1 = min(W, int(roi[2])), min(H, int(roi[3]))
    if x1 - x0 < 4 * r_px or y1 - y0 < 4 * r_px:
        return []
    sc = _disc_score(img[y0:y1:2, x0:x1:2].astype(np.float32), r_px / 2)
    out = []
    for _ in range(n):
        k = np.unravel_index(int(sc.argmax()), sc.shape)
        if sc[k] < min_score:
            break
        cy, cx = y0 + 2 * k[0], x0 + 2 * k[1]
        m = int(2.2 * r_px)
        fy0, fx0 = max(0, cy - m), max(0, cx - m)
        fine = _disc_score(img[fy0:min(H, cy + m + 1), fx0:min(W, cx + m + 1)].astype(np.float32), r_px)
        j = np.unravel_index(int(fine.argmax()), fine.shape)
        dy = dx = 0.0
        if 0 < j[0] < fine.shape[0] - 1 and 0 < j[1] < fine.shape[1] - 1:  # parabola through the peak and its neighbours
            a, b_, c = fine[j[0] - 1, j[1]], fine[j], fine[j[0] + 1, j[1]]
            dy = 0.5 * (a - c) / (a - 2 * b_ + c) if a - 2 * b_ + c < 0 else 0.0
            a, c = fine[j[0], j[1] - 1], fine[j[0], j[1] + 1]
            dx = 0.5 * (a - c) / (a - 2 * b_ + c) if a - 2 * b_ + c < 0 else 0.0
        out.append((fx0 + j[1] + dx, fy0 + j[0] + dy, float(r_px), float(sc[k])))
        rr = int(1.5 * r_px / 2) + 1
        sc[max(0, k[0] - rr):k[0] + rr + 1, max(0, k[1] - rr):k[1] + rr + 1] = 0
    return out


def detect_disc(frame, cam, baseline, roi, r_px, expect=None, gate_px=None, z_range=(0.15, 1.0)):
    """detect_stereo's hand-tolerant variant for a ball at rest (calibration: fingers may still touch it): disc_peaks in the
    left image, then on the same rows of the right one, the score and depth agreeing. Returns the same dict (no z3) or None."""
    lens = cam.lens
    f = lens["fx"]
    cands = disc_peaks(frame.L, roi, r_px)
    if expect is not None:
        cands = sorted((c for c in cands if gate_px is None or np.hypot(c[0] - expect[0], c[1] - expect[1]) <= gate_px),
                       key=lambda c: np.hypot(c[0] - expect[0], c[1] - expect[1]) - 2.0 * c[3])
    dmin, dmax = f * baseline / z_range[1], f * baseline / z_range[0]
    for xl, yl, _, sl in cands[:2]:
        band = (xl - dmax - 2 * r_px, yl - 2 * r_px - 2, xl - dmin + 2 * r_px, yl + 2 * r_px + 3)
        for xr, yr, _, sr in disc_peaks(frame.R, band, r_px):
            d = xl - xr
            if dmin <= d <= dmax and abs(yr - yl) <= 2.5 and 0.6 < sr / sl < 1.6 and 0.6 < (f * baseline / d) / (f * BALL_R / r_px) < 1.7:
                xr = refine_xr(frame.L, frame.R, xl, yl, r_px, xr, f, baseline) or xr
                p, C = triangulate(xl, yl, xr, lens, baseline)
                if p is not None:
                    return dict(det=(xl, yl, r_px), xr=xr, p_cam=p, C_cam=C, z3=None, R3=None)
    return None


def triangulate(xl, yl, xr, lens, baseline, centre_px_std=CENTRE_PX_STD, calib_std=CALIB_STD):
    """Left / right pixel centres -> ball centre in the left camera's frame (x right, y down, z forward) and its 3x3
    covariance: lateral error Z / f * s, depth error Z^2 / (f B) * sqrt(2) s, plus a calibration floor."""
    fx, fy, cx, cy = lens["fx"], lens["fy"], lens["cx"], lens["cy"]
    d = xl - xr + lens.get("disp_offset", 0.0)  # the stereo's own disparity bias, px (calibrate_camera --gemini --poses)
    if d <= 0.5:
        return None, None
    Z = fx * baseline / d
    p = np.array([(xl - cx) * Z / fx, (yl - cy) * Z / fy, Z])
    s_lat = Z / fx * centre_px_std
    s_z = Z * Z / (fx * baseline) * np.sqrt(2.0) * centre_px_std
    u = p / np.linalg.norm(p)
    C = s_lat ** 2 * np.eye(3) + (s_z ** 2 - s_lat ** 2) * np.outer(u, u) + calib_std ** 2 * np.eye(3)
    return p, C


def detect_stereo(frame, cam, baseline, roi, r_px=None, expect=None, gate_px=None, polarity=1, head_pose=None, bg=None):
    """One GeminiFrame -> dict(det=(x, y, r) in the left image, xr, p_cam, C_cam, z3, R3 (world, if head_pose)) or None.
    cam: the left camera's CameraModel (pose in the head + lens). expect: the pixel where the predictor puts the ball; then
    the nearest candidate within gate_px wins. bg: (L, R) of the same view without the ball (a still camera and scene):
    the ball is searched in |frame - bg|, so it shows even on a background as bright as itself in infrared."""
    L, R = frame.L, frame.R
    if bg is not None:
        L = np.abs(L.astype(np.float32) - bg[0]); R = np.abs(R.astype(np.float32) - bg[1]); polarity = 1
    cands = blobs(L, roi, r_px=r_px, polarity=polarity)
    if expect is not None and cands:
        dist = [np.hypot(b[0] - expect[0], b[1] - expect[1]) for b in cands]
        order = np.argsort(dist)
        cands = [cands[i] for i in order if gate_px is None or dist[i] <= gate_px]
    lens = cam.lens
    for left in cands[:3]:
        m = match_right(R, left, lens["fx"], baseline, polarity=polarity)
        if m is None:
            continue
        if bg is None:  # the correlation needs the raw images
            m = (refine_xr(frame.L, frame.R, left[0], left[1], left[2], m[0], lens["fx"], baseline) or m[0], m[1])
        p, C = triangulate(left[0], left[1], m[0], lens, baseline)
        if p is None:
            continue
        out = dict(det=left[:3], xr=m[0], p_cam=p, C_cam=C, z3=None, R3=None)
        if head_pose is not None:
            hp, hR = head_pose
            Rc, t, _ = cam._cam()
            Rw = hR @ Rc
            out["z3"], out["R3"] = hp + hR @ t + Rw @ p, Rw @ C @ Rw.T
        return out
    return None
