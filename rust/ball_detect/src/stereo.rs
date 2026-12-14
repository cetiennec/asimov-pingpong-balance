//! albert/stereo_ball.py's image work in Rust: `blobs` (top hat, noise threshold, round blobs, `refine`) and `disc_peaks`
//! (the hand-tolerant disc-vs-ring score), on one 8-bit infrared image of the Gemini 335. Same steps and thresholds as the
//! Python (tests/test_stereo_ball_rs.py compares them); the matching and triangulation stay in Python (a few flops).

use super::{label4, Grid};

/// scipy "reflect" border (d c b a | a b c d | d c b a) for an index in [-n, 2n).
#[inline]
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut i = i;
    loop {
        if i < 0 {
            i = -i - 1;
        } else if i >= n {
            i = 2 * n - i - 1;
        } else {
            return i as usize;
        }
    }
}

#[inline]
fn nearest(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// 1-D running min (or max) of size k (odd), reflect border: van Herk / Gil-Werman, ~3 comparisons per sample.
fn minmax_line(src: &[f32], dst: &mut [f32], k: usize, is_max: bool, pad: &mut Vec<f32>, g: &mut Vec<f32>, hh: &mut Vec<f32>) {
    let n = src.len();
    let r = k / 2;
    let m = n + 2 * r;
    pad.clear();
    pad.extend((0..m).map(|j| src[reflect(j as isize - r as isize, n)]));
    let op = |a: f32, b: f32| if is_max { a.max(b) } else { a.min(b) };
    g.clear();
    g.resize(m, 0.0);
    hh.clear();
    hh.resize(m, 0.0);
    for j in 0..m {
        g[j] = if j % k == 0 { pad[j] } else { op(g[j - 1], pad[j]) };
    }
    for j in (0..m).rev() {
        hh[j] = if j == m - 1 || (j + 1) % k == 0 { pad[j] } else { op(hh[j + 1], pad[j]) };
    }
    for (i, d) in dst.iter_mut().enumerate() {
        *d = op(hh[i], g[i + k - 1]);
    }
}

/// scipy minimum_filter / maximum_filter, size (k, k), reflect border: rows (axis 0) first, then columns.
fn minmax2(img: &[f32], h: usize, w: usize, k: usize, is_max: bool) -> Vec<f32> {
    let (mut pad, mut g, mut hh) = (Vec::new(), Vec::new(), Vec::new());
    let mut tmp = vec![0f32; h * w];
    let mut col = vec![0f32; h];
    let mut colo = vec![0f32; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = img[y * w + x];
        }
        minmax_line(&col, &mut colo, k, is_max, &mut pad, &mut g, &mut hh);
        for y in 0..h {
            tmp[y * w + x] = colo[y];
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        minmax_line(&tmp[y * w..(y + 1) * w], &mut out[y * w..(y + 1) * w], k, is_max, &mut pad, &mut g, &mut hh);
    }
    out
}

/// np.median (the mean of the two middle values for an even count).
fn median(v: &mut [f32]) -> f64 {
    let n = v.len();
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap();
    let (_, &mut hi, _) = v.select_nth_unstable_by(n / 2, cmp);
    if n % 2 == 1 {
        hi as f64
    } else {
        let lo = v[..n / 2].iter().cloned().fold(f32::MIN, f32::max);
        0.5 * (lo as f64 + hi as f64)
    }
}

/// np.percentile, linear interpolation.
fn percentile(v: &mut [f32], q: f64) -> f64 {
    let n = v.len();
    let pos = q / 100.0 * (n - 1) as f64;
    let i = pos.floor() as usize;
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap();
    let (_, &mut a, rest) = v.select_nth_unstable_by(i, cmp);
    if i + 1 >= n {
        return a as f64;
    }
    let b = rest.iter().cloned().fold(f32::MAX, f32::min);
    a as f64 + (pos - i as f64) * (b as f64 - a as f64)
}

/// Raw image access: rs = row stride in bytes (pixels are 1 byte, contiguous in a row).
struct Img {
    p: *const u8,
    h: usize,
    w: usize,
    rs: isize,
}

impl Img {
    #[inline]
    fn at(&self, y: usize, x: usize) -> f32 {
        unsafe { *self.p.offset(y as isize * self.rs + x as isize) as f32 }
    }
}

/// stereo_ball.refine: contrast-weighted centroid of the component under the coarse centre. -> (x, y, r, pk)
fn refine(img: &Img, b: [f64; 4], polarity: f32) -> Option<[f64; 4]> {
    let (x, y, r) = (b[0], b[1], b[2]);
    let rr = (2.0 * r).ceil() as isize + 2;
    let (xa, ya) = (x as isize - rr, y as isize - rr);
    let (xb, yb) = (x as isize + rr + 1, y as isize + rr + 1);
    if xa < 0 || ya < 0 || xb > img.w as isize || yb > img.h as isize {
        return None;
    }
    let (wh, ww) = ((yb - ya) as usize, (xb - xa) as usize);
    let mut win = vec![0f32; wh * ww];
    for j in 0..wh {
        for i in 0..ww {
            win[j * ww + i] = img.at(ya as usize + j, xa as usize + i) * polarity;
        }
    }
    let mut ring: Vec<f32> = Vec::with_capacity(4 * (wh + ww));
    for j in 0..wh {
        for i in 0..ww {
            if j < 2 || j >= wh - 2 || i < 2 || i >= ww - 2 {
                ring.push(win[j * ww + i]);
            }
        }
    }
    let bg = median(&mut ring) as f32;
    let v: Vec<f32> = win.iter().map(|&a| a - bg).collect();
    let pk = percentile(&mut v.clone(), 99.0);
    if pk <= 0.0 {
        return None;
    }
    let m: Vec<bool> = v.iter().map(|&a| a as f64 > 0.5 * pk).collect();
    let g = Grid { h: wh, w: ww };
    let (lab, n) = label4(&m, &g);
    if n == 0 {
        return None;
    }
    let c = lab[rr as usize * ww + rr as usize];
    let li = if c != 0 {
        c
    } else {
        let mut cnt = vec![0usize; n + 1];
        for &l in &lab {
            cnt[l as usize] += 1;
        }
        let mut best = 1;
        for l in 1..=n {
            if cnt[l] > cnt[best] {
                best = l;
            }
        }
        best as u32
    };
    let (mut tot, mut sx, mut sy, mut cnt) = (0f64, 0f64, 0f64, 0usize);
    for j in 0..wh {
        for i in 0..ww {
            if lab[j * ww + i] == li {
                let a = v[j * ww + i] as f64;
                tot += a;
                sx += a * (xa + i as isize) as f64;
                sy += a * (ya + j as isize) as f64;
                cnt += 1;
            }
        }
    }
    if tot <= 0.0 {
        return None;
    }
    Some([sx / tot, sy / tot, (cnt as f64 / std::f64::consts::PI).sqrt(), pk])
}

#[allow(clippy::too_many_arguments)]
fn blobs(img: &Img, roi: [isize; 4], r_px: Option<f64>, polarity: f32, min_contrast: f64, k_noise: f64, lim: (f64, f64),
         step: usize) -> Vec<[f64; 4]> {
    let x0 = roi[0].max(0) as usize;
    let y0 = roi[1].max(0) as usize;
    let x1 = (roi[2].min(img.w as isize)).max(0) as usize;
    let y1 = (roi[3].min(img.h as isize)).max(0) as usize;
    if x1 < x0 + 8 || y1 < y0 + 8 {
        return vec![];
    }
    let (sh, sw) = ((y1 - y0).div_ceil(step), (x1 - x0).div_ceil(step));
    let mut sub = vec![0f32; sh * sw];
    for j in 0..sh {
        for i in 0..sw {
            sub[j * sw + i] = img.at(y0 + j * step, x0 + i * step);
        }
    }
    let rs = r_px.unwrap_or(20.0) / step as f64;
    let k = ((2.6 * rs) as usize) | 1;
    let th: Vec<f32> = if polarity > 0.0 {
        let o = minmax2(&minmax2(&sub, sh, sw, k, false), sh, sw, k, true);
        sub.iter().zip(&o).map(|(a, b)| a - b).collect()
    } else {
        let c = minmax2(&minmax2(&sub, sh, sw, k, true), sh, sw, k, false);
        sub.iter().zip(&c).map(|(a, b)| b - a).collect()
    };
    let med = median(&mut th.clone());
    let mut dev: Vec<f32> = th.iter().map(|&a| (a as f64 - med).abs() as f32).collect();
    let noise = 1.4826 * median(&mut dev) + 0.5;
    let thr = min_contrast.max(med + k_noise * noise);
    let m: Vec<bool> = th.iter().map(|&a| a as f64 > 0.5 * thr).collect();
    let g = Grid { h: sh, w: sw };
    let (lab, n) = label4(&m, &g);
    if n == 0 {
        return vec![];
    }
    // per label: peak, area, bbox, coordinate sums
    let mut peak = vec![f32::MIN; n];
    let mut area = vec![0usize; n];
    let mut bb = vec![[usize::MAX, 0usize, usize::MAX, 0usize]; n];
    let mut sxy = vec![[0f64; 2]; n];
    for y in 0..sh {
        for x in 0..sw {
            let l = lab[y * sw + x] as usize;
            if l == 0 {
                continue;
            }
            let l = l - 1;
            peak[l] = peak[l].max(th[y * sw + x]);
            area[l] += 1;
            bb[l] = [bb[l][0].min(y), bb[l][1].max(y), bb[l][2].min(x), bb[l][3].max(x)];
            sxy[l][0] += x as f64;
            sxy[l][1] += y as f64;
        }
    }
    let mut out = Vec::new();
    for l in 0..n {
        if !((peak[l] as f64) > thr && area[l] >= 4) {
            continue;
        }
        let (bh, bw) = ((bb[l][1] - bb[l][0] + 1) as f64, (bb[l][3] - bb[l][2] + 1) as f64);
        let a = area[l] as f64;
        let r = (a / std::f64::consts::PI).sqrt();
        if !(0.6 < bw / bh && bw / bh < 1.6 && a / (bw * bh) > 0.5) {
            continue;
        }
        match r_px {
            Some(_) if !(lim.0 * rs <= r && r <= lim.1 * rs) => continue,
            None if !(2.0 <= r * step as f64 && r * step as f64 <= 80.0) => continue,
            _ => {}
        }
        let s = step as f64;
        out.push([x0 as f64 + s * sxy[l][0] / a, y0 as f64 + s * sxy[l][1] / a, s * r, peak[l] as f64]);
    }
    let mut out: Vec<[f64; 4]> = out.into_iter().map(|b| refine(img, b, polarity).unwrap_or(b)).collect();
    match r_px {
        Some(rp) => out.sort_by(|a, b| {
            ((a[2] / rp - 1.0).abs(), -a[3]).partial_cmp(&((b[2] / rp - 1.0).abs(), -b[3])).unwrap()
        }),
        None => out.sort_by(|a, b| (-a[3] * a[2]).partial_cmp(&(-b[3] * b[2])).unwrap()),
    }
    out
}

/// scipy uniform_filter1d along both axes (rows first), float32 between passes, mean in f64.
fn uniform2(img: &[f32], h: usize, w: usize, k: usize, near: bool) -> Vec<f32> {
    let r = (k / 2) as isize;
    let idx = |i: isize, n: usize| if near { nearest(i, n) } else { reflect(i, n) };
    let mut tmp = vec![0f32; h * w];
    for x in 0..w {
        let mut s: f64 = (-r..=r).map(|d| img[idx(d, h) * w + x] as f64).sum();
        for y in 0..h {
            tmp[y * w + x] = (s / k as f64) as f32;
            let yi = y as isize;
            s += img[idx(yi + r + 1, h) * w + x] as f64 - img[idx(yi - r, h) * w + x] as f64;
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        let row = &tmp[y * w..(y + 1) * w];
        let mut s: f64 = (-r..=r).map(|d| row[idx(d, w)] as f64).sum();
        for x in 0..w {
            out[y * w + x] = (s / k as f64) as f32;
            let xi = x as isize;
            s += row[idx(xi + r + 1, w)] as f64 - row[idx(xi - r, w)] as f64;
        }
    }
    out
}

/// stereo_ball._disc_score: mean inside a 1.2 r square minus the 7th lowest of 16 ring points at 1.5 r.
fn disc_score(sub: &[f32], h: usize, w: usize, r: f64) -> Vec<f32> {
    let s = 3usize.max(((1.2 * r) as usize) | 1);
    let m_in = uniform2(sub, h, w, s, true);
    let sm = uniform2(sub, h, w, 3, false);
    let offs: Vec<(isize, isize)> = (0..16)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 16.0;
            ((1.5 * r * a.sin()).round_ties_even() as isize, (1.5 * r * a.cos()).round_ties_even() as isize)
        })
        .collect();
    let b = (1.6 * r) as usize + 1;
    let mut score = vec![0f32; h * w];
    let mut ring = [0f32; 16];
    for y in b..h.saturating_sub(b) {
        for x in b..w.saturating_sub(b) {
            for (k, &(dy, dx)) in offs.iter().enumerate() {
                let yy = (y as isize + dy).rem_euclid(h as isize) as usize;
                let xx = (x as isize + dx).rem_euclid(w as isize) as usize;
                ring[k] = sm[yy * w + xx];
            }
            ring.select_nth_unstable_by(6, |a, c| a.partial_cmp(c).unwrap());
            score[y * w + x] = m_in[y * w + x] - ring[6];
        }
    }
    score
}

fn argmax(v: &[f32]) -> usize {
    let mut k = 0;
    for (i, &a) in v.iter().enumerate() {
        if a > v[k] {
            k = i;
        }
    }
    k
}

fn disc_peaks(img: &Img, roi: [isize; 4], r_px: f64, min_score: f64, n: usize) -> Vec<[f64; 4]> {
    let (hh, ww) = (img.h, img.w);
    let x0 = roi[0].max(0) as usize;
    let y0 = roi[1].max(0) as usize;
    let x1 = (roi[2].min(ww as isize)).max(0) as usize;
    let y1 = (roi[3].min(hh as isize)).max(0) as usize;
    if ((x1 as f64) - (x0 as f64)) < 4.0 * r_px || ((y1 as f64) - (y0 as f64)) < 4.0 * r_px {
        return vec![];
    }
    let (sh, sw) = ((y1 - y0).div_ceil(2), (x1 - x0).div_ceil(2));
    let mut sub = vec![0f32; sh * sw];
    for j in 0..sh {
        for i in 0..sw {
            sub[j * sw + i] = img.at(y0 + 2 * j, x0 + 2 * i);
        }
    }
    let mut sc = disc_score(&sub, sh, sw, r_px / 2.0);
    let mut out = Vec::new();
    for _ in 0..n {
        let k = argmax(&sc);
        if (sc[k] as f64) < min_score {
            break;
        }
        let (k0, k1) = (k / sw, k % sw);
        let (cy, cx) = (y0 + 2 * k0, x0 + 2 * k1);
        let m = (2.2 * r_px) as usize;
        let (fy0, fx0) = (cy.saturating_sub(m), cx.saturating_sub(m));
        let (fy1, fx1) = (hh.min(cy + m + 1), ww.min(cx + m + 1));
        let (fh, fw) = (fy1 - fy0, fx1 - fx0);
        let mut win = vec![0f32; fh * fw];
        for j in 0..fh {
            for i in 0..fw {
                win[j * fw + i] = img.at(fy0 + j, fx0 + i);
            }
        }
        let fine = disc_score(&win, fh, fw, r_px);
        let j = argmax(&fine);
        let (j0, j1) = (j / fw, j % fw);
        let (mut dy, mut dx) = (0f64, 0f64);
        if j0 > 0 && j0 + 1 < fh && j1 > 0 && j1 + 1 < fw {
            let at = |y: usize, x: usize| fine[y * fw + x] as f64;
            let (a, b, c) = (at(j0 - 1, j1), at(j0, j1), at(j0 + 1, j1));
            if a - 2.0 * b + c < 0.0 {
                dy = 0.5 * (a - c) / (a - 2.0 * b + c);
            }
            let (a, c) = (at(j0, j1 - 1), at(j0, j1 + 1));
            if a - 2.0 * b + c < 0.0 {
                dx = 0.5 * (a - c) / (a - 2.0 * b + c);
            }
        }
        out.push([(fx0 + j1) as f64 + dx, (fy0 + j0) as f64 + dy, r_px, sc[k] as f64]);
        let rr = (1.5 * r_px / 2.0) as usize + 1;
        for y in k0.saturating_sub(rr)..sh.min(k0 + rr + 1) {
            for x in k1.saturating_sub(rr)..sw.min(k1 + rr + 1) {
                sc[y * sw + x] = 0.0;
            }
        }
    }
    out
}

fn write(found: &[[f64; 4]], out: *mut f64, max_out: usize) -> usize {
    for (k, f) in found.iter().take(max_out).enumerate() {
        for j in 0..4 {
            unsafe { *out.add(4 * k + j) = f[j] };
        }
    }
    found.len()
}

/// stereo_ball.blobs on an H x W uint8 image (row stride rs bytes). roi: x0, y0, x1, y1. r_px NaN = none.
/// Writes up to max_out (x, y, r, contrast), best first; returns how many were found.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn sb_blobs(img: *const u8, h: usize, w: usize, rs: isize, x0: isize, y0: isize, x1: isize, y1: isize,
                           r_px: f64, polarity: i32, min_contrast: f64, k_noise: f64, lim0: f64, lim1: f64, step: usize,
                           out: *mut f64, max_out: usize) -> usize {
    let im = Img { p: img, h, w, rs };
    let rp = if r_px.is_nan() { None } else { Some(r_px) };
    let pol = if polarity > 0 { 1.0 } else { -1.0 };
    write(&blobs(&im, [x0, y0, x1, y1], rp, pol, min_contrast, k_noise, (lim0, lim1), step.max(1)), out, max_out)
}

/// stereo_ball.disc_peaks. Writes up to n (x, y, r_px, score); returns how many.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn sb_disc_peaks(img: *const u8, h: usize, w: usize, rs: isize, x0: isize, y0: isize, x1: isize, y1: isize,
                                r_px: f64, min_score: f64, n: usize, out: *mut f64) -> usize {
    let im = Img { p: img, h, w, rs };
    write(&disc_peaks(&im, [x0, y0, x1, y1], r_px, min_score, n), out, n)
}
