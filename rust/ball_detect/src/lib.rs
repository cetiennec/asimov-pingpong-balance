//! albert/ball_camera.py's `_detect` (colour masks, blade region, ball-like blobs, brightness split) in Rust, called through
//! ctypes (albert/ball_detect_rs.py). Same steps and thresholds, written to give the same blobs; no allocation-heavy passes
//! over the whole image: one pass for colour, then work on the step grid.

use std::f64::consts::PI;

mod stereo;

struct Grid {
    h: usize,
    w: usize,
}

fn erode(m: &[bool], g: &Grid) -> Vec<bool> {
    // scipy binary_erosion, 3x3 cross, border_value 0
    let (h, w) = (g.h, g.w);
    let mut o = vec![false; h * w];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            o[i] = m[i] && m[i - 1] && m[i + 1] && m[i - w] && m[i + w];
        }
    }
    o
}

fn dilate(m: &[bool], g: &Grid) -> Vec<bool> {
    let (h, w) = (g.h, g.w);
    let mut o = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            o[i] = m[i]
                || (x > 0 && m[i - 1])
                || (x + 1 < w && m[i + 1])
                || (y > 0 && m[i - w])
                || (y + 1 < h && m[i + w]);
        }
    }
    o
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// scipy ndimage.label (4-connectivity), labels numbered by first pixel in raster order. -> (labels, n)
fn label4(m: &[bool], g: &Grid) -> (Vec<u32>, usize) {
    let (h, w) = (g.h, g.w);
    let mut lab = vec![0u32; h * w];
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !m[i] {
                continue;
            }
            let up = if y > 0 { lab[i - w] } else { 0 };
            let left = if x > 0 { lab[i - 1] } else { 0 };
            lab[i] = match (up, left) {
                (0, 0) => {
                    let n = parent.len() as u32;
                    parent.push(n);
                    n
                }
                (a, 0) | (0, a) => a,
                (a, b) => {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    let r = ra.min(rb);
                    parent[ra as usize] = r;
                    parent[rb as usize] = r;
                    r
                }
            };
        }
    }
    let mut map = vec![0u32; parent.len()];
    let mut n = 0u32;
    for i in 0..h * w {
        if lab[i] != 0 {
            let r = find(&mut parent, lab[i]);
            if map[r as usize] == 0 {
                n += 1;
                map[r as usize] = n;
            }
            lab[i] = map[r as usize];
        }
    }
    (lab, n as usize)
}

/// One component: its pixels (raster order) and bounding box.
struct Blob {
    pix: Vec<usize>,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
}

fn blobs(lab: &[u32], n: usize, g: &Grid) -> Vec<Blob> {
    let mut b: Vec<Blob> = (0..n).map(|_| Blob { pix: vec![], y0: usize::MAX, y1: 0, x0: usize::MAX, x1: 0 }).collect();
    for (i, &l) in lab.iter().enumerate() {
        if l != 0 {
            let (y, x) = (i / g.w, i % g.w);
            let o = &mut b[l as usize - 1];
            o.pix.push(i);
            o.y0 = o.y0.min(y);
            o.y1 = o.y1.max(y);
            o.x0 = o.x0.min(x);
            o.x1 = o.x1.max(x);
        }
    }
    b
}

struct Params {
    step: usize,
    min_area: f64,
    min_red_ring: f64,
    r_px: Option<f64>,
    lim: (f64, f64),
}

/// _ball_like on a list of pixels of the step grid -> (x, y, r, area) full resolution
fn ball_like(pix: &[usize], red: &[bool], g: &Grid, p: &Params) -> Option<[f64; 4]> {
    let area = pix.len() as f64;
    let s = p.step as f64;
    if area * s * s < p.min_area || pix.is_empty() {
        return None;
    }
    let (mut ymin, mut ymax, mut xmin, mut xmax, mut sy, mut sx) = (usize::MAX, 0, usize::MAX, 0, 0u64, 0u64);
    for &i in pix {
        let (y, x) = (i / g.w, i % g.w);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        sy += y as u64;
        sx += x as u64;
    }
    let (hh, ww) = ((ymax - ymin + 1) as f64, (xmax - xmin + 1) as f64);
    if !(0.5 < hh / ww && hh / ww < 2.0) || area / (hh * ww) < 0.5 {
        return None;
    }
    let (cy, cx) = (sy as f64 / area, sx as f64 / area);
    let rr = (area / PI).sqrt().max(1.5);
    if let Some(r_px) = p.r_px {
        let q = rr * s / r_px;
        if !(p.lim.0 <= q && q <= p.lim.1) {
            return None;
        }
    }
    let rad = (2.2 * rr).ceil() as i64 + 1;
    let (icy, icx) = (cy as i64, cx as i64);
    let y0 = (icy - rad).max(0) as usize;
    let y1 = ((icy + rad + 1) as usize).min(g.h);
    let x0 = (icx - rad).max(0) as usize;
    let x1 = ((icx + rad + 1) as usize).min(g.w);
    let (lo, hi) = ((1.4 * rr) * (1.4 * rr), (2.2 * rr) * (2.2 * rr));
    let (mut cnt, mut nred) = (0u32, 0u32);
    for y in y0..y1 {
        for x in x0..x1 {
            let d2 = (y as f64 - cy).powi(2) + (x as f64 - cx).powi(2);
            if d2 >= lo && d2 <= hi {
                cnt += 1;
                nred += red[y * g.w + x] as u32;
            }
        }
    }
    if cnt > 0 && (nred as f64 / cnt as f64) < p.min_red_ring {
        return None;
    }
    Some([cx * s + s / 2.0, cy * s + s / 2.0, rr * s, area])
}

/// numpy.histogram(v, 32, range=(min, max + 1e-6)) then _otsu's threshold
fn otsu(v: &[f32]) -> f64 {
    const B: usize = 32;
    let first = v.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
    let last = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64 + 1e-6;
    let st = (last - first) / B as f64;
    let mut edges = [0f64; B + 1];
    for (i, e) in edges.iter_mut().enumerate() {
        *e = i as f64 * st + first;
    }
    edges[B] = last;
    let norm = B as f64 / (last - first);
    let mut hist = [0i64; B];
    for &x in v {
        let x = x as f64;
        let mut k = ((x - first) * norm) as usize;
        if k == B {
            k -= 1;
        }
        if x < edges[k] {
            k -= 1;
        }
        if x >= edges[k + 1] && k != B - 1 {
            k += 1;
        }
        hist[k] += 1;
    }
    let (mut w, mut mu) = ([0f64; B], [0f64; B]);
    let (mut cw, mut cm) = (0f64, 0f64);
    for i in 0..B {
        cw += hist[i] as f64;
        cm += hist[i] as f64 * ((edges[i] + edges[i + 1]) / 2.0);
        w[i] = cw;
        mu[i] = cm;
    }
    let (tot, mt) = (w[B - 1], mu[B - 1]);
    let (mut best, mut arg) = (f64::NEG_INFINITY, 0);
    for i in 0..B {
        let w1 = tot - w[i];
        let b = if w[i] > 0.0 && w1 > 0.0 { (mt * w[i] / tot - mu[i]).powi(2) / (w[i] * w1).max(1e-9) } else { 0.0 };
        if b > best {
            best = b;
            arg = i;
        }
    }
    edges[arg + 1]
}

/// Opening + labelling restricted to a bounding box (1 px margin; outside it the mask is empty) -> blobs in full-grid indices.
fn open_label_box(m_full: &dyn Fn(usize) -> bool, g: &Grid, y0: usize, y1: usize, x0: usize, x1: usize) -> Vec<Vec<usize>> {
    let (by0, bx0) = (y0.saturating_sub(1), x0.saturating_sub(1));
    let (by1, bx1) = ((y1 + 2).min(g.h), (x1 + 2).min(g.w));
    let sub = Grid { h: by1 - by0, w: bx1 - bx0 };
    let mut m = vec![false; sub.h * sub.w];
    for y in by0..by1 {
        for x in bx0..bx1 {
            m[(y - by0) * sub.w + (x - bx0)] = m_full(y * g.w + x);
        }
    }
    // erosion with border 0: in the box, its edge is the image's edge or an empty margin row/column: same result
    let mut e = erode(&m, &sub);
    // the box edge that is also the image edge: erode() above zeroes its edge cells, which scipy does too (border_value 0)
    let o = dilate(&e, &sub);
    e.clear();
    let (lab, n) = label4(&o, &sub);
    blobs(&lab, n, &sub)
        .into_iter()
        .map(|b| b.pix.into_iter().map(|i| (i / sub.w + by0) * g.w + (i % sub.w + bx0)).collect())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn detect(
    rgb: *const u8, h: usize, w: usize, rs: isize, ps: isize, step: usize, white: bool, max_sat: f32, min_val: f32,
    hue0: f32, hue1: f32, min_sat: f32, p: &Params, on_blade: bool,
) -> Vec<[f64; 4]> {
    let g = Grid { h: h.div_ceil(step), w: w.div_ceil(step) };
    let n = g.h * g.w;
    let (mut red, mut col, mut val) = (vec![false; n], vec![false; n], vec![0f32; n]);
    for y in 0..g.h {
        for x in 0..g.w {
            let i = y * g.w + x;
            let q = unsafe { rgb.offset((y * step) as isize * rs + (x * step) as isize * ps) };
            let (r, gg, b) = unsafe { (*q as f32 / 255.0, *q.add(1) as f32 / 255.0, *q.add(2) as f32 / 255.0) };
            let mx = r.max(gg).max(b);
            let mn = r.min(gg).min(b);
            let c = (mx - mn).max(1e-6);
            let sat = if mx > 0.0 { (mx - mn) / mx.max(1e-6) } else { 0.0 };
            let hue = if mx == r {
                let m = (60.0 * (gg - b) / c) % 360.0;
                if m < 0.0 { m + 360.0 } else { m }
            } else if mx == gg {
                60.0 * (b - r) / c + 120.0
            } else {
                60.0 * (r - gg) / c + 240.0
            };
            red[i] = (hue <= 15.0 || hue >= 330.0) && sat >= 0.45 && mx >= 0.15;
            col[i] = if white {
                sat <= max_sat && mx >= min_val
            } else {
                hue >= hue0 && hue <= hue1 && sat >= min_sat && mx >= min_val
            };
            val[i] = mx;
        }
    }
    let region: Vec<bool> = if !on_blade {
        vec![true; n]
    } else {
        let (lab, nl) = label4(&red, &g);
        if nl == 0 {
            vec![false; n]
        } else {
            let mut cnt = vec![0u32; nl + 1];
            for &l in &lab {
                cnt[l as usize] += 1;
            }
            let k = (1..=nl).fold(1, |a, j| if cnt[j] > cnt[a] { j } else { a }) as u32;
            let mut bl: Vec<bool> = lab.iter().map(|&l| l == k).collect();
            for _ in 0..3 {
                bl = dilate(&bl, &g);
            }
            for _ in 0..3 {
                bl = erode(&bl, &g);
            }
            // fill holes: background not 4-connected to the border
            let mut outside = vec![false; n];
            let mut stack: Vec<usize> = vec![];
            for y in 0..g.h {
                for x in 0..g.w {
                    if (y == 0 || x == 0 || y + 1 == g.h || x + 1 == g.w) && !bl[y * g.w + x] {
                        outside[y * g.w + x] = true;
                        stack.push(y * g.w + x);
                    }
                }
            }
            while let Some(i) = stack.pop() {
                let (y, x) = (i / g.w, i % g.w);
                let mut go = |j: usize| {
                    if !bl[j] && !outside[j] {
                        outside[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 { go(i - 1); }
                if x + 1 < g.w { go(i + 1); }
                if y > 0 { go(i - g.w); }
                if y + 1 < g.h { go(i + g.w); }
            }
            let blade: Vec<bool> = outside.iter().map(|&o| !o).collect();
            let (mut xmin, mut xmax, mut any) = (usize::MAX, 0usize, false);
            for (i, &b) in blade.iter().enumerate() {
                if b {
                    any = true;
                    xmin = xmin.min(i % g.w);
                    xmax = xmax.max(i % g.w);
                }
            }
            if !any {
                vec![false; n]
            } else {
                let grow = 2.max((0.15 * (xmax - xmin + 1) as f64) as i64) as u32;
                // taxicab distance to the blade (two passes), <= grow
                let inf = u32::MAX / 2;
                let mut d: Vec<u32> = blade.iter().map(|&b| if b { 0 } else { inf }).collect();
                for y in 0..g.h {
                    for x in 0..g.w {
                        let i = y * g.w + x;
                        if y > 0 { d[i] = d[i].min(d[i - g.w] + 1); }
                        if x > 0 { d[i] = d[i].min(d[i - 1] + 1); }
                    }
                }
                for y in (0..g.h).rev() {
                    for x in (0..g.w).rev() {
                        let i = y * g.w + x;
                        if y + 1 < g.h { d[i] = d[i].min(d[i + g.w] + 1); }
                        if x + 1 < g.w { d[i] = d[i].min(d[i + 1] + 1); }
                    }
                }
                d.iter().map(|&v| v <= grow).collect()
            }
        }
    };
    let cand: Vec<bool> = col.iter().zip(&region).map(|(&a, &b)| a && b).collect();
    let cand = dilate(&erode(&cand, &g), &g);
    let (lab, nl) = label4(&cand, &g);
    let mut found = vec![];
    let s2 = (step * step) as f64;
    for b in blobs(&lab, nl, &g) {
        if let Some(hit) = ball_like(&b.pix, &red, &g, p) {
            found.push(hit);
            continue;
        }
        let v: Vec<f32> = b.pix.iter().map(|&i| val[i]).collect();
        let (vmin, vmax) = v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, c), &x| (a.min(x), c.max(x)));
        if (v.len() as f64) * s2 < 4.0 * p.min_area || vmax - vmin < 0.2 {
            continue;
        }
        let thr = otsu(&v);
        let (mut sh, mut nh, mut sl, mut nlo) = (0f64, 0u32, 0f64, 0u32);
        for &x in &v {
            if x as f64 >= thr { sh += x as f64; nh += 1; } else { sl += x as f64; nlo += 1; }
        }
        if sh / (nh as f64) - sl / (nlo as f64) < 0.15 {
            continue;
        }
        let inb: std::collections::HashSet<usize> = b.pix.iter().cloned().collect();
        for low in [true, false] {
            let f = |i: usize| inb.contains(&i) && ((val[i] as f64) < thr) == low;
            for part in open_label_box(&f, &g, b.y0, b.y1, b.x0, b.x1) {
                if let Some(hit) = ball_like(&part, &red, &g, p) {
                    found.push(hit);
                }
            }
        }
    }
    found
}

/// C entry point. rgb: first pixel of the (possibly strided) H x W x >=3 uint8 image; rs, ps: row and pixel strides in bytes.
/// r_px: NaN for none. Writes up to max_out (x, y, r, area) into out; returns how many were found (may exceed max_out).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn bd_detect(
    rgb: *const u8, h: usize, w: usize, rs: isize, ps: isize, step: usize, white: i32, max_sat: f64, min_val: f64,
    hue0: f64, hue1: f64, min_sat: f64, min_area: f64, min_red_ring: f64, r_px: f64, lim0: f64, lim1: f64,
    on_blade: i32, out: *mut f64, max_out: usize,
) -> usize {
    let p = Params { step, min_area, min_red_ring, r_px: if r_px.is_nan() { None } else { Some(r_px) }, lim: (lim0, lim1) };
    let found = detect(rgb, h, w, rs, ps, step, white != 0, max_sat as f32, min_val as f32, hue0 as f32, hue1 as f32,
                       min_sat as f32, &p, on_blade != 0);
    for (k, f) in found.iter().take(max_out).enumerate() {
        for j in 0..4 {
            unsafe { *out.add(4 * k + j) = f[j] };
        }
    }
    found.len()
}

#[inline]
fn hsv(q: *const u8) -> (f32, f32, f32) {
    // ball_camera._hsv for one pixel: (hue deg, saturation, value)
    let (r, g, b) = unsafe { (*q as f32 / 255.0, *q.add(1) as f32 / 255.0, *q.add(2) as f32 / 255.0) };
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let c = (mx - mn).max(1e-6);
    let sat = if mx > 0.0 { (mx - mn) / mx.max(1e-6) } else { 0.0 };
    let hue = if mx == r {
        let m = (60.0 * (g - b) / c) % 360.0;
        if m < 0.0 { m + 360.0 } else { m }
    } else if mx == g {
        60.0 * (b - r) / c + 120.0
    } else {
        60.0 * (r - g) / c + 240.0
    };
    (hue, sat, mx)
}

/// Least-squares circle through points (ball_camera._circle_fit, Kasa): centred coordinates, 3x3 normal equations.
fn circle_fit(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let mut a = [[0f64; 4]; 3];
    for (&xi, &yi) in x.iter().zip(y) {
        let (u, v) = (xi - mx, yi - my);
        let row = [u, v, 1.0];
        let rhs = u * u + v * v;
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += row[i] * row[j];
            }
            a[i][3] += row[i] * rhs;
        }
    }
    for c in 0..3 {
        let p = (c..3).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        a.swap(c, p);
        if a[c][c].abs() < 1e-12 {
            return None;
        }
        for i in 0..3 {
            if i != c {
                let f = a[i][c] / a[c][c];
                for j in c..4 {
                    a[i][j] -= f * a[c][j];
                }
            }
        }
    }
    let (p, q, c) = (a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]);
    let (cx, cy) = (p / 2.0, q / 2.0);
    Some((cx + mx, cy + my, (c + cx * cx + cy * cy).max(1e-9).sqrt()))
}

/// ball_camera.refine_ball. Returns 1 and (x, y, r) in out, or 0 (None).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn bd_refine(
    rgb: *const u8, h: usize, w: usize, rs: isize, ps: isize, x0: f64, y0: f64, r0: f64, white: i32, max_sat: f64,
    min_val: f64, hue0: f64, hue1: f64, min_sat: f64, inside_px: f64, outside_px: f64, iters: i32, shade: f64, r_hint: f64,
    out: *mut f64,
) -> i32 {
    let mut r0 = r0;
    if r_hint.is_finite() {
        r0 = r0.max(0.9 * r_hint);
    }
    let rr = (2.5 * r0).ceil() as i64 + 3;
    let (xa, ya) = ((x0 as i64 - rr).max(0), (y0 as i64 - rr).max(0));
    let (xb, yb) = ((x0 as i64 + rr + 1).min(w as i64), (y0 as i64 + rr + 1).min(h as i64));
    if xb - xa < 8 || yb - ya < 8 {
        return 0;
    }
    let g = Grid { h: (yb - ya) as usize, w: (xb - xa) as usize };
    let (xa, ya) = (xa as usize, ya as usize);
    let n = g.h * g.w;
    let min_val = (min_val * shade) as f32;
    let (max_sat, hue0, hue1, min_sat) = (max_sat as f32, hue0 as f32, hue1 as f32, min_sat as f32);
    let mut col = vec![false; n];
    for y in 0..g.h {
        for x in 0..g.w {
            let q = unsafe { rgb.offset((y + ya) as isize * rs + (x + xa) as isize * ps) };
            col[y * g.w + x] = if white != 0 {
                let (r, gg, b) = unsafe { (*q, *q.add(1), *q.add(2)) };
                let (mx, mn) = (r.max(gg).max(b) as f32, r.min(gg).min(b) as f32);
                let (val, sat) = (mx / 255.0, (mx - mn) / mx.max(1e-3));
                sat <= max_sat && val >= min_val
            } else {
                let (hue, sat, val) = hsv(q);
                hue >= hue0 && hue <= hue1 && sat >= min_sat && val >= min_val
            };
        }
    }
    let col = dilate(&erode(&col, &g), &g);
    let (lab, nl) = label4(&col, &g);
    if nl == 0 {
        return 0;
    }
    let (cx, cy) = (x0 - xa as f64, y0 - ya as f64);
    let lim = (0.6 * r0) * (0.6 * r0);
    let mut counts = vec![0u32; nl + 1];
    for y in 0..g.h {
        for x in 0..g.w {
            let i = y * g.w + x;
            if col[i] && (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) <= lim {
                counts[lab[i] as usize] += 1;
            }
        }
    }
    counts[0] = 0;
    let k = (0..=nl).fold(0, |a, j| if counts[j] > counts[a] { j } else { a });
    if counts[k] == 0 {
        return 0;
    }
    // the blob, holes filled (background not 4-connected to the crop's border)
    let m: Vec<bool> = lab.iter().map(|&l| l as usize == k).collect();
    let mut outside = vec![false; n];
    let mut stack: Vec<usize> = vec![];
    for y in 0..g.h {
        for x in 0..g.w {
            let i = y * g.w + x;
            if (y == 0 || x == 0 || y + 1 == g.h || x + 1 == g.w) && !m[i] {
                outside[i] = true;
                stack.push(i);
            }
        }
    }
    while let Some(i) = stack.pop() {
        let (y, x) = (i / g.w, i % g.w);
        for (ok, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < g.w, i + 1), (y > 0, i.wrapping_sub(g.w)), (y + 1 < g.h, i + g.w)] {
            if ok && !m[j] && !outside[j] {
                outside[j] = true;
                stack.push(j);
            }
        }
    }
    let blob: Vec<bool> = outside.iter().map(|&o| !o).collect();
    let er = erode(&blob, &g);
    let (mut xs, mut ys) = (vec![], vec![]);
    let (mut sbx, mut sby, mut nb) = (0f64, 0f64, 0usize);
    for y in 0..g.h {
        for x in 0..g.w {
            let i = y * g.w + x;
            if blob[i] {
                sbx += x as f64;
                sby += y as f64;
                nb += 1;
                if !er[i] && y > 0 && x > 0 && y + 1 < g.h && x + 1 < g.w {
                    xs.push(x as f64);
                    ys.push(y as f64);
                }
            }
        }
    }
    if xs.len() < 12 {
        return 0;
    }
    let mut fr = (nb as f64 / PI).sqrt();
    let (mut fx, mut fy);
    if fr < 1.5 * r0 {
        fx = sbx / nb as f64;
        fy = sby / nb as f64;
        fr *= 1.05;
    } else {
        fx = cx;
        fy = cy;
        fr = 1.08 * r0;
    }
    let (mut kx, mut ky) = (Vec::with_capacity(xs.len()), Vec::with_capacity(xs.len()));
    for it in 0..iters {
        let band = 0.4 * r0 * 0.5f64.powi(it);
        let (lo, hi) = (-inside_px.max(band), outside_px.max(band));
        kx.clear();
        ky.clear();
        for (&x, &y) in xs.iter().zip(&ys) {
            let d = (x - fx).hypot(y - fy) - fr;
            if d > lo && d < hi {
                kx.push(x);
                ky.push(y);
            }
        }
        if kx.len() < 12 {
            return 0;
        }
        match circle_fit(&kx, &ky) {
            Some((a, b, c)) => {
                fx = a;
                fy = b;
                fr = c;
            }
            None => return 0,
        }
    }
    fr += 0.5;
    if !(0.8 * r0 <= fr && fr <= 1.6 * r0) || (fx - cx).hypot(fy - cy) > 0.8 * r0 {
        return 0;
    }
    unsafe {
        *out = fx + xa as f64;
        *out.add(1) = fy + ya as f64;
        *out.add(2) = fr;
    }
    1
}
