//! Automatic vertical / roll correction from near-vertical edges, together with the lens's own distortion curve.

use crate::color::lum;
use crate::gpu::Gpu;
use crate::img::*;
use anyhow::Result;

#[derive(Clone, Copy, Debug, Default)]
pub struct Geometry {
    pub pitch: f32,
    pub roll: f32,
    pub zoom: f32,
    pub lines: usize,
}

/// Rotation from destination rays to source rays: transpose of Rz(roll) * Rx(pitch), row major.
fn rotation(pitch: f32, roll: f32) -> [[f32; 3]; 3] {
    let (cp, sp, cr, sr) = (pitch.cos(), pitch.sin(), roll.cos(), roll.sin());
    let m = [[cr, -sr * cp, sr * sp], [sr, cr * cp, -cr * sp], [0.0, sp, cp]];
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]))
}

fn source_point(x: f32, y: f32, w: usize, h: usize, f: f32, rot: &[[f32; 3]; 3], zoom: f32, lens: &[f32]) -> (f32, f32) {
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (x, y) = ((x - cx) / (f * zoom), (y - cy) / (f * zoom));
    let d: [f32; 3] = std::array::from_fn(|r| rot[r][0] * x + rot[r][1] * y + rot[r][2]);
    let (mut px, mut py) = (d[0] / d[2] * f, d[1] / d[2] * f);
    if lens.len() > 1 {
        let s = 1.0 + crate::interp(lens, px.hypot(py) / cx.hypot(cy)) / 16384.0;
        px *= s;
        py *= s;
    }
    (px + cx, py + cy)
}

/// Straight near-vertical edge segments (x0, y0, x1, y1): pixels with a mostly horizontal gradient of the same sign are
/// grouped and fitted with a line; short or thick groups are dropped.
fn vertical_segments(g: &Plane, min_len: f32) -> Vec<[f32; 4]> {
    let (w, h) = (g.w, g.h);
    let mut mark = vec![0i8; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |dx: usize, dy: usize| g.d[(y + dy - 1) * w + x + dx - 1];
            let gx = at(2, 0) + 2.0 * at(2, 1) + at(2, 2) - at(0, 0) - 2.0 * at(0, 1) - at(0, 2);
            let gy = at(0, 2) + 2.0 * at(1, 2) + at(2, 2) - at(0, 0) - 2.0 * at(1, 0) - at(2, 0);
            // within about 22 degrees of vertical, and clearly an edge
            if gx.abs() > 24.0 && gy.abs() < 0.42 * gx.abs() {
                mark[y * w + x] = if gx > 0.0 { 1 } else { -1 };
            }
        }
    }
    // thin to the strongest column so that each edge is one pixel wide
    let strength = sobel_mag(g);
    let thin: Vec<i8> = (0..w * h)
        .map(|i| {
            if mark[i] == 0 {
                return 0;
            }
            if strength.d[i] >= strength.d[i - 1] && strength.d[i] > strength.d[i + 1] { mark[i] } else { 0 }
        })
        .collect();
    let mut out = Vec::new();
    for sign in [1i8, -1] {
        let p = Plane::from_vec(w, h, thin.iter().map(|&m| (m == sign) as u8 as f32).collect());
        let (lab, st) = components(&p);
        let mut sums = vec![(0.0f64, 0.0f64); st.len()]; // (sum of dy*dx, sum of dy*dy)
        for (i, &l) in lab.iter().enumerate() {
            if l > 0 {
                let s = &st[l as usize];
                let (dx, dy) = ((i % w) as f64 - s.cx as f64, (i / w) as f64 - s.cy as f64);
                sums[l as usize].0 += dx * dy;
                sums[l as usize].1 += dy * dy;
            }
        }
        for (s, (xy, yy)) in st.iter().zip(sums).skip(1) {
            if (s.h as f32) < min_len || s.area as f32 > 1.6 * s.h as f32 {
                continue;
            }
            let slope = (xy / yy.max(1e-9)) as f32;
            let half = s.h as f32 / 2.0;
            let mid_y = s.y as f32 + half;
            let x_at = |y: f32| s.cx + slope * (y - s.cy);
            out.push([x_at(mid_y - half), mid_y - half, x_at(mid_y + half), mid_y + half]);
        }
    }
    out
}

/// Minimise a two-parameter function (Nelder-Mead).
fn minimise(f: impl Fn([f32; 2]) -> f64) -> [f32; 2] {
    let mut s: Vec<([f32; 2], f64)> = [[0.0, 0.0], [0.03, 0.0], [0.0, 0.015]].into_iter().map(|p| (p, f(p))).collect();
    for _ in 0..300 {
        s.sort_by(|a, b| a.1.total_cmp(&b.1));
        let size = s[1..].iter().map(|p| (p.0[0] - s[0].0[0]).abs().max((p.0[1] - s[0].0[1]).abs())).fold(0.0, f32::max);
        if size < 1e-5 {
            break;
        }
        let c: [f32; 2] = std::array::from_fn(|i| (s[0].0[i] + s[1].0[i]) / 2.0);
        let along = |t: f32| -> ([f32; 2], f64) {
            let p: [f32; 2] = std::array::from_fn(|i| c[i] + t * (c[i] - s[2].0[i]));
            (p, f(p))
        };
        let r = along(1.0);
        if r.1 < s[0].1 {
            let e = along(2.0);
            s[2] = if e.1 < r.1 { e } else { r };
        } else if r.1 < s[1].1 {
            s[2] = r;
        } else {
            let k = along(-0.5);
            if k.1 < s[2].1 {
                s[2] = k;
            } else {
                let best = s[0].0;
                for v in &mut s[1..] {
                    let p: [f32; 2] = std::array::from_fn(|i| best[i] + 0.5 * (v.0[i] - best[i]));
                    *v = (p, f(p));
                }
            }
        }
    }
    s.sort_by(|a, b| a.1.total_cmp(&b.1));
    s[0].0
}

/// Focal length in pixels: the 35 mm equivalent is defined against that format's diagonal.
fn focal_pixels(focal35: f32, w: usize, h: usize) -> f32 {
    focal35 / 36f32.hypot(24.0) * (w as f32).hypot(h as f32)
}

pub fn estimate(img: &Rgb, focal35: f32, lens: &[f32]) -> Geometry {
    let _t = crate::prof::span("stage straighten estimate");
    let s = 1500.0 / img[0].w as f64;
    let small: Rgb = std::array::from_fn(|c| scale_area(&img[c], s));
    let (w, h) = (small[0].w, small[0].h);
    let gray = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        lum(small[0].d[i], small[1].d[i], small[2].d[i]) * 255.0
    });
    let gray = gauss(&gray, 0.8);
    let f = focal_pixels(focal35, w, h);
    // remove the lens curve first, then measure the remaining tilt
    let flat = rotation(0.0, 0.0);
    let undistorted = Plane::from_fn(w, h, |x, y| {
        let (sx, sy) = source_point(x as f32, y as f32, w, h, f, &flat, 1.0, lens);
        let (sx, sy) = (sx.clamp(0.0, (w - 1) as f32), sy.clamp(0.0, (h - 1) as f32));
        let (x0, y0) = (sx as usize, sy as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
        let at = |x: usize, y: usize| gray.d[y * w + x];
        (at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx) * (1.0 - ty) + (at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx) * ty
    });
    let mut seg = vertical_segments(&undistorted, 60.0);
    seg.retain(|s| (s[2] - s[0]).atan2(s[3] - s[1]).to_degrees().abs() < 20.0);
    let mut g = Geometry { pitch: 0.0, roll: 0.0, zoom: 1.0, lines: seg.len() };
    if seg.len() < 6 {
        return g;
    }
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let [pitch, roll] = minimise(|p| {
        let (cp, sp, cr, sr) = (p[0].cos(), p[0].sin(), p[1].cos(), p[1].sin());
        let m = [[cr, -sr * cp, sr * sp], [sr, cr * cp, -cr * sp], [0.0, sp, cp]];
        let project = |x: f32, y: f32| {
            let v = [(x - cx) / f, (y - cy) / f, 1.0];
            let t: [f32; 3] = std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
            (t[0] / t[2], t[1] / t[2])
        };
        seg.iter()
            .map(|s| {
                let (a, b) = (project(s[0], s[1]), project(s[2], s[3]));
                let t = (b.0 - a.0) / (b.1 - a.1).abs().max(1e-6);
                let len = (s[2] - s[0]).hypot(s[3] - s[1]);
                (len * (1.0 + (t / 0.01).powi(2)).sqrt()) as f64
            })
            .sum()
    });
    g.pitch = pitch.clamp(-0.35, 0.35);
    g.roll = roll.clamp(-0.08, 0.08);
    g
}

/// Smallest zoom that leaves no empty border.
fn choose_zoom(w: usize, h: usize, f: f32, rot: &[[f32; 3]; 3], lens: &[f32]) -> f32 {
    let (sw, sh, sf) = (w / 8, h / 8, f / 8.0);
    [1.0, 1.03, 1.06, 1.09, 1.12, 1.16, 1.2, 1.25, 1.3, 1.36, 1.43, 1.5]
        .into_iter()
        .find(|&z| {
            (0..sh).all(|y| {
                (0..sw).all(|x| {
                    let (mx, my) = source_point(x as f32, y as f32, sw, sh, sf, rot, z, lens);
                    mx >= 0.0 && mx <= (sw - 1) as f32 && my >= 0.0 && my <= (sh - 1) as f32
                })
            })
        })
        .unwrap_or(1.5)
}

/// Warp the image and its window mask on the GPU.
pub fn apply(gpu: &Gpu, img: &mut Rgb, mask: &mut Plane, focal35: f32, lens: &[f32], g: &mut Geometry) -> Result<()> {
    let _t = crate::prof::span("stage warp");
    let (w, h) = (mask.w, mask.h);
    let f = focal_pixels(focal35, w, h);
    let rot = rotation(g.pitch, g.roll);
    g.zoom = choose_zoom(w, h, f, &rot, lens);
    let mut p = vec![w as u32, h as u32, (f * g.zoom).to_bits(), f.to_bits()];
    p.extend(rot.iter().flatten().map(|v| v.to_bits()));
    p.push(lens.len() as u32);
    p.extend(lens.iter().map(|v| (v / 16384.0).to_bits()));
    p.push(0);
    let groups = ((w as u32).div_ceil(8), (h as u32).div_ceil(8));
    for plane in img.iter_mut().chain(std::iter::once(mask)) {
        plane.d = gpu.run(include_str!("warp.wgsl"), &plane.d, w * h, &p, groups)?;
    }
    Ok(())
}
