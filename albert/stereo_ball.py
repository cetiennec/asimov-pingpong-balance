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

import numpy as np
from scipy import ndimage

BALL_R = 0.020
CENTRE_PX_STD = 0.35   # per image, after re-centring (assumed; to be measured on Albert with the ball at rest)
CALIB_STD = 0.003      # the camera pose in the head, the arm model: a floor on every axis (m)


def blobs(img, roi=None, r_px=None, polarity=1, min_contrast=10.0, k_noise=6.0, size_lim=(0.5, 1.7), step=2):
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


def triangulate(xl, yl, xr, lens, baseline, centre_px_std=CENTRE_PX_STD, calib_std=CALIB_STD):
    """Left / right pixel centres -> ball centre in the left camera's frame (x right, y down, z forward) and its 3x3
    covariance: lateral error Z / f * s, depth error Z^2 / (f B) * sqrt(2) s, plus a calibration floor."""
    fx, fy, cx, cy = lens["fx"], lens["fy"], lens["cx"], lens["cy"]
    d = xl - xr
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
