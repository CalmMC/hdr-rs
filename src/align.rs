//! Alignment of the frames of a bracket: the perspective map (homography) from one exposure to the next, found by
//! fitting log brightness where both frames record it. A bracket that did not move is left exactly as it is.
//! The fit runs on a small copy on the processor; the full frames are warped on the GPU (merge.wgsl).

use crate::img::{resize_area, Plane, Rgb};
use rayon::prelude::*;

/// Maps reference to frame, in coordinates centred on the picture and scaled by half its width.
pub type Map = [f64; 9];
pub const IDENTITY: Map = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const WIDTH: usize = 960; // of the copy the fit works on
const WORTH: f64 = 0.35; // pixels of movement at full size below which a frame counts as still
const MOST: f64 = 0.08; // movement beyond this share of the width is a failed fit, not a bumped tripod

/// A frame made small for fitting: log brightness, and where it was neither too dark nor clipped.
pub struct Small {
    log: Plane,
    valid: Plane,
}

pub fn small(frame: &Rgb, gain: f32) -> Small {
    let (w, h) = (frame[0].w, frame[0].h);
    let top = Plane::from_fn(w, h, |x, y| frame.iter().map(|p| p.d[y * w + x]).fold(0.0, f32::max));
    let lum = Plane::from_fn(w, h, |x, y| frame.iter().map(|p| p.d[y * w + x]).sum::<f32>() / 3.0);
    let sw = WIDTH.min(w);
    let sh = (h * sw / w).max(1);
    let (top, lum) = (resize_area(&top, sw, sh), resize_area(&lum, sw, sh));
    Small { log: lum.map(|v| (v * gain + 1e-4).ln()), valid: top.map(|v| (v > 0.02 && v < 0.9) as u8 as f32) }
}

fn sample(p: &Plane, x: f64, y: f64) -> (f64, f64, f64) {
    let (x0, y0) = (x as usize, y as usize);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let at = |dx: usize, dy: usize| p.d[(y0 + dy) * p.w + x0 + dx] as f64;
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    let value = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
    (value, (b - a) * (1.0 - fy) + (d - c) * fy, (c - a) * (1.0 - fx) + (d - b) * fx)
}

fn apply(m: &Map, u: f64, v: f64) -> (f64, f64, f64) {
    let z = m[6] * u + m[7] * v + m[8];
    ((m[0] * u + m[1] * v + m[2]) / z, (m[3] * u + m[4] * v + m[5]) / z, z)
}

pub fn then(first: &Map, second: &Map) -> Map {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = (0..3).map(|k| second[r * 3 + k] * first[k * 3 + c]).sum();
        }
    }
    let n = out[8];
    out.map(|v| v / n)
}

/// Largest movement of a corner, in pixels of a `w` by `h` picture.
pub fn movement(m: &Map, w: usize, h: usize) -> f64 {
    let half = w as f64 / 2.0;
    let y = h as f64 / w as f64;
    [(-1.0, -y), (1.0, -y), (-1.0, y), (1.0, y)]
        .iter()
        .map(|&(u, v)| {
            let (a, b, _) = apply(m, u, v);
            (a - u).hypot(b - v) * half
        })
        .fold(0.0, f64::max)
}

const N: usize = 9; // eight of the map and one for brightness

#[derive(Clone, Copy)]
struct Sums {
    h: [[f64; N]; N],
    g: [f64; N],
    error: f64,
    count: f64,
}

impl Sums {
    const ZERO: Sums = Sums { h: [[0.0; N]; N], g: [0.0; N], error: 0.0, count: 0.0 };
    fn plus(mut self, o: Sums) -> Sums {
        for i in 0..N {
            for j in 0..N {
                self.h[i][j] += o.h[i][j];
            }
            self.g[i] += o.g[i];
        }
        self.error += o.error;
        self.count += o.count;
        self
    }
}

fn gather(reference: &Small, frame: &Small, m: &Map, bias: f64) -> Sums {
    let (w, h) = (reference.log.w, reference.log.h);
    let half = w as f64 / 2.0;
    let (cx, cy) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0);
    (1..h - 1)
        .into_par_iter()
        .map(|y| {
            let mut s = Sums::ZERO;
            for x in 1..w - 1 {
                if reference.valid.d[y * w + x] < 0.999 {
                    continue;
                }
                let (u, v) = ((x as f64 - cx) / half, (y as f64 - cy) / half);
                let (a, b, z) = apply(m, u, v);
                let (px, py) = (a * half + cx, b * half + cy);
                if px < 0.0 || py < 0.0 || px >= (w - 1) as f64 || py >= (h - 1) as f64 || sample(&frame.valid, px, py).0 < 0.999 {
                    continue;
                }
                let (value, gx, gy) = sample(&frame.log, px, py);
                let r = value - bias - reference.log.d[y * w + x] as f64;
                let weight = if r.abs() < 0.1 { 1.0 } else { 0.1 / r.abs() };
                let (gu, gv) = (gx * half / z, gy * half / z);
                let across = -(gu * a + gv * b);
                let j = [gu * u, gu * v, gu, gv * u, gv * v, gv, across * u, across * v, -1.0];
                for i in 0..N {
                    for k in i..N {
                        s.h[i][k] += weight * j[i] * j[k];
                    }
                    s.g[i] += weight * j[i] * r;
                }
                s.error += r.abs().min(0.5);
                s.count += 1.0;
            }
            s
        })
        .reduce(|| Sums::ZERO, Sums::plus)
}

fn solve(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for c in 0..N {
        let p = (c..N).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..N {
            let f = a[r][c] / a[c][c];
            for k in c..N {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; N];
    for c in (0..N).rev() {
        x[c] = (b[c] - (c + 1..N).map(|k| a[c][k] * x[k]).sum::<f64>()) / a[c][c];
    }
    Some(x)
}

/// The map from `reference` to `frame`, or nothing when the frame has not moved (or no trustworthy fit is found).
/// `full` is the width and height of the frames themselves.
pub fn between(reference: &Small, frame: &Small, full: (usize, usize)) -> Option<Map> {
    let _t = crate::prof::span("stage align");
    let level = |s: &Small, k: usize| {
        let (w, h) = (s.log.w / k, s.log.h / k);
        Small { log: resize_area(&s.log, w, h), valid: resize_area(&s.valid, w, h) }
    };
    let (mut m, mut bias) = (IDENTITY, 0.0);
    for k in [4, 2, 1] {
        let (a, b) = (level(reference, k), level(frame, k));
        if a.log.w < 32 || a.log.h < 32 {
            continue;
        }
        for _ in 0..30 {
            let s = gather(&a, &b, &m, bias);
            if s.count < (a.log.w * a.log.h) as f64 * 0.05 {
                return None; // too little seen by both
            }
            let mut h = s.h;
            for i in 0..N {
                for j in 0..i {
                    h[i][j] = h[j][i];
                }
                h[i][i] *= 1.001;
                h[i][i] += 1e-9;
            }
            let step = solve(h, s.g)?;
            for i in 0..8 {
                m[i] -= step[i];
            }
            bias -= step[8];
            if step[..8].iter().all(|v| v.abs() < 2e-5) {
                break;
            }
        }
    }
    let moved = movement(&m, full.0, full.1);
    if !(WORTH..=MOST * full.0 as f64).contains(&moved) {
        return None;
    }
    // only a clearly better match counts as movement: noise alone must not move a tripod bracket
    let (after, before) = (gather(reference, frame, &m, bias), gather(reference, frame, &IDENTITY, bias));
    (after.count > 0.0 && before.count > 0.0 && after.error / after.count < 0.92 * before.error / before.count).then_some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Textured picture seen through a known map, at an exposure.
    fn frame(m: &Map, gain: f32) -> Rgb {
        let (w, h) = (960, 640);
        let scene = |u: f64, v: f64| {
            let wave = (u * 23.0).sin() * (v * 17.0).cos() + (u * 7.0 + v * 11.0).sin() + if ((u * 5.0).floor() + (v * 5.0).floor()) as i64 % 2 == 0 { 0.8 } else { -0.8 };
            0.25 * (0.45 * wave).exp()
        };
        let p = Plane::from_fn(w, h, |x, y| {
            let (u, v) = ((x as f64 - 479.5) / 480.0, (y as f64 - 319.5) / 480.0);
            (scene_at(m, u, v, &scene) as f32 * gain).min(1.0)
        });
        [p.clone(), p.clone(), p]
    }

    /// The scene point that frame pixel (u, v) shows, when `m` maps reference to frame.
    fn scene_at(m: &Map, u: f64, v: f64, scene: &dyn Fn(f64, f64) -> f64) -> f64 {
        // small maps: invert by iterating
        let (mut a, mut b) = (u, v);
        for _ in 0..20 {
            let (x, y, _) = apply(m, a, b);
            (a, b) = (a + u - x, b + v - y);
        }
        scene(a, b)
    }

    #[test]
    fn a_known_shift_and_turn_is_found_across_exposures() {
        let (s, c) = 0.004f64.sin_cos();
        let truth: Map = [c, -s, 0.012, s, c, -0.007, 0.0, 0.0, 1.0];
        let found = between(&small(&frame(&IDENTITY, 1.0), 1.0), &small(&frame(&truth, 0.5), 2.0), (960, 640)).expect("movement not seen");
        for (u, v) in [(-0.9, -0.6), (0.9, 0.6), (0.0, 0.0)] {
            let (a, b, _) = apply(&truth, u, v);
            let (x, y, _) = apply(&found, u, v);
            assert!((a - x).hypot(b - y) * 480.0 < 0.3, "off by {} px", (a - x).hypot(b - y) * 480.0);
        }
    }

    #[test]
    fn a_still_bracket_is_left_alone() {
        assert!(between(&small(&frame(&IDENTITY, 1.0), 1.0), &small(&frame(&IDENTITY, 0.25), 4.0), (960, 640)).is_none());
    }
}
