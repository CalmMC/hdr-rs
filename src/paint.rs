//! Repainting a wall or ceiling. The mask is split into its flat faces where the light steps (a corner of the room),
//! and each face gets one paint colour and, if asked, one smooth fall of light. What lies outside the mask, and the
//! fine grain inside it, stays. Everything is worked out on a small copy, so the preview and the full size agree.

use crate::color::{lab_to_rgb, rgb_to_lab};
use crate::img::{dilate, erode, gauss, resize_area, resize_linear, Elem, Plane, Rgb};
use rayon::prelude::*;

const WORK: usize = 540;
/// How far below the light of the lit wall (in L) something is no longer paint, however deep the shade.
const DARK: f32 = 45.0;

/// Normalised box blur of `v` over the pixels weighted by `w`; three passes are close to a Gaussian.
fn blur(v: &[f32], w: &[f32], width: usize, height: usize, r: usize) -> Vec<f32> {
    let mut a: Vec<f32> = v.iter().zip(w).map(|(v, w)| v * w).collect();
    let mut b = w.to_vec();
    for plane in [&mut a, &mut b] {
        for _ in 0..3 {
            for (len, step, lines, next) in [(width, 1, height, width), (height, width, width, 1)] {
                let mut sum = vec![0.0f64; len + 1];
                for line in 0..lines {
                    let start = line * next;
                    for i in 0..len {
                        sum[i + 1] = sum[i] + plane[start + i * step] as f64;
                    }
                    for i in 0..len {
                        let (lo, hi) = (i.saturating_sub(r), (i + r + 1).min(len));
                        plane[start + i * step] = ((sum[hi] - sum[lo]) / (2 * r + 1) as f64) as f32;
                    }
                }
            }
        }
    }
    a.iter().zip(&b).map(|(a, b)| if *b > 1e-6 { a / b } else { 0.0 }).collect()
}

/// A straight stretch of edge: its middle, direction and reach along that direction.
struct Line {
    mid: [f32; 2],
    dir: [f32; 2],
    lo: f32,
    hi: f32,
}

/// The straight edges inside `band`, strongest first: edge points vote for the lines through them (a Hough transform
/// helped by each point's own direction), and the longest runs are taken one by one.
fn lines(light: &Plane, band: &[bool], reach: f32) -> Vec<Line> {
    const ANGLES: usize = 180;
    let (width, height) = (light.w, light.h);
    let log: Vec<f32> = light.d.iter().map(|v| (v + 0.05).ln()).collect();
    let at = |x: isize, y: isize| log[y.clamp(0, height as isize - 1) as usize * width + x.clamp(0, width as isize - 1) as usize];
    let grad = |x: isize, y: isize| (at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1));
    let size = |x: isize, y: isize| {
        let (gx, gy) = grad(x, y);
        gx.hypot(gy)
    };
    // edge points: ridges of the change in light, relative so that shaded corners count too
    let mut points: Vec<(f32, f32, f32, f32)> = Vec::new();
    for i in (0..width * height).filter(|&i| band[i]) {
        let (x, y) = ((i % width) as isize, (i / width) as isize);
        let (gx, gy) = grad(x, y);
        let m = gx.hypot(gy);
        let angle = gy.atan2(gx);
        let (sx, sy) = (angle.cos().round() as isize, angle.sin().round() as isize);
        if m > 0.018 && m >= size(x + sx, y + sy) && m > size(x - sx, y - sy) {
            points.push((x as f32, y as f32, angle.rem_euclid(std::f32::consts::PI), m.min(0.3)));
        }
    }
    let diag = (width as f32).hypot(height as f32) as usize + 1;
    let bins = 2 * diag;
    let turn = |t: usize| (t as f32 * std::f32::consts::PI / ANGLES as f32).sin_cos();
    let table: Vec<(f32, f32)> = (0..ANGLES).map(turn).collect();
    let mut votes = vec![0i32; ANGLES * bins];
    let cast = |votes: &mut [i32], p: &(f32, f32, f32, f32), one: i32| {
        let own = (p.2 * ANGLES as f32 / std::f32::consts::PI).round() as usize;
        for d in 0..7 {
            let t = (own + ANGLES + d - 3) % ANGLES;
            let rho = ((p.0 * table[t].1 + p.1 * table[t].0).round() as isize + diag as isize).clamp(0, bins as isize - 1) as usize;
            votes[t * bins + rho] += one;
        }
    };
    points.iter().for_each(|p| cast(&mut votes, p, 1));
    let shortest = (width / 25) as f32;
    let mut alive = vec![true; points.len()];
    let mut found: Vec<(f32, Line)> = Vec::new();
    for _ in 0..120 {
        let around = |i: usize| votes[i] + votes[i.saturating_sub(1)] + votes[(i + 1).min(votes.len() - 1)];
        let Some((peak, total)) = (0..votes.len()).map(|i| (i, around(i))).max_by_key(|v| v.1) else { break };
        if (total as f32) < shortest {
            break;
        }
        let (t, rho) = (peak / bins, (peak % bins) as f32 - diag as f32);
        let ((s, c), theta) = (table[t], t as f32 * std::f32::consts::PI / ANGLES as f32);
        let mut near: Vec<(f32, usize)> = (0..points.len())
            .filter(|&i| {
                let p = &points[i];
                let off = (p.2 - theta + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::PI) - std::f32::consts::FRAC_PI_2;
                alive[i] && (p.0 * c + p.1 * s - rho).abs() <= 2.0 && off.abs() < 0.2
            })
            .map(|i| (points[i].1 * c - points[i].0 * s, i))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used: Vec<usize> = Vec::new();
        if near.len() as f32 >= shortest {
            for run in near.chunk_by(|a, b| b.0 - a.0 <= 12.0) {
                let span = run[run.len() - 1].0 - run[0].0;
                if span < shortest || (run.len() as f32) < 0.6 * span {
                    continue;
                }
                // fitted afresh through its own points
                let count = run.len() as f32;
                let (mx, my) = run.iter().fold((0.0, 0.0), |m, r| (m.0 + points[r.1].0 / count, m.1 + points[r.1].1 / count));
                let (xx, xy, yy) = run.iter().fold((0.0, 0.0, 0.0), |m, r| {
                    let (x, y) = (points[r.1].0 - mx, points[r.1].1 - my);
                    (m.0 + x * x, m.1 + x * y, m.2 + y * y)
                });
                let lean = 0.5 * (2.0 * xy).atan2(xx - yy);
                let dir = [lean.cos(), lean.sin()];
                let (lo, hi) = run.iter().fold((f32::MAX, f32::MIN), |m, r| {
                    let v = (points[r.1].0 - mx) * dir[0] + (points[r.1].1 - my) * dir[1];
                    (m.0.min(v), m.1.max(v))
                });
                found.push((run.iter().map(|r| points[r.1].3).sum(), Line { mid: [mx, my], dir, lo, hi }));
                used.extend(run.iter().map(|r| r.1));
            }
        }
        if used.is_empty() {
            used = near.iter().map(|n| n.1).collect();
        }
        if used.is_empty() {
            votes[peak.saturating_sub(1)..(peak + 2).min(ANGLES * bins)].fill(0);
        }
        for i in used {
            alive[i] = false;
            cast(&mut votes, &points[i], -1);
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    // one edge often has two sides close together: the stronger one stands for both
    let mut kept: Vec<Line> = Vec::new();
    for (_, line) in found {
        let half = (line.lo + line.hi) / 2.0;
        let mid = [line.mid[0] + half * line.dir[0], line.mid[1] + half * line.dir[1]];
        let twin = kept.iter().any(|k| {
            let (x, y) = (mid[0] - k.mid[0], mid[1] - k.mid[1]);
            let (t, off) = (x * k.dir[0] + y * k.dir[1], y * k.dir[0] - x * k.dir[1]);
            (k.dir[0] * line.dir[0] + k.dir[1] * line.dir[1]).abs() > 0.99 && off.abs() < reach && t > k.lo - reach && t < k.hi + reach
        });
        if !twin {
            kept.push(line);
        }
    }
    // lines that all but meet at a corner are carried on to the corner
    for i in 0..kept.len() {
        for j in i + 1..kept.len() {
            let (p, q) = kept.split_at_mut(j);
            let (a, b) = (&mut p[i], &mut q[0]);
            let cross = a.dir[0] * b.dir[1] - a.dir[1] * b.dir[0];
            if cross.abs() < 0.25 {
                continue;
            }
            let (x, y) = (b.mid[0] - a.mid[0], b.mid[1] - a.mid[1]);
            let (ta, tb) = ((x * b.dir[1] - y * b.dir[0]) / cross, (x * a.dir[1] - y * a.dir[0]) / cross);
            let gap = |l: &Line, v: f32| (l.lo - v).max(v - l.hi).max(0.0);
            if gap(a, ta) < 2.0 * reach && gap(b, tb) < 2.0 * reach {
                for (l, v) in [(a, ta), (b, tb)] {
                    if v < l.lo + reach {
                        l.lo = v;
                    } else if v > l.hi - reach {
                        l.hi = v;
                    }
                }
            }
        }
    }
    kept
}

/// Where wall meets ceiling the two are nearly one colour and the outlines wander. Within a narrow band along the
/// junction the line is found again in the picture: both sides grow towards each other over the flattest ground
/// first, so that they meet on the strongest edge between them (a marker-controlled watershed).
pub fn meet(picture: &Rgb, wall: &Plane, ceiling: &Plane) -> (Plane, Plane) {
    let (width, height) = {
        let w = 1080.min(wall.w);
        (w, (wall.h * w / wall.w).max(1))
    };
    let n = width * height;
    let r = (width / 70).max(2);
    let small = |p: &Plane| resize_linear(p, width, height);
    let (a, b) = (small(wall), small(ceiling));
    let rgb: Rgb = std::array::from_fn(|c| small(&picture[c]));
    let light = crate::img::box_mean(&Plane::from_fn(width, height, |x, y| {
        let i = y * width + x;
        0.21 * rgb[0].d[i] + 0.72 * rgb[1].d[i] + 0.07 * rgb[2].d[i]
    }), 1);
    let slope: Vec<usize> = (0..n)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let at = |x: usize, y: usize| light.d[y.min(height - 1) * width + x.min(width - 1)];
            let dx = at(x + 1, y) - at(x.saturating_sub(1), y);
            let dy = at(x, y + 1) - at(x, y.saturating_sub(1));
            ((dx.hypot(dy) * 2000.0) as usize).min(255)
        })
        .collect();
    let near = |p: &Plane, r: usize| crate::img::box_mean(&p.map(|v| (v > 0.5) as u8 as f32), r);
    let (wide_a, wide_b, close_a, close_b) = (near(&a, r), near(&b, r), near(&a, r / 2), near(&b, r / 2));
    let mut label: Vec<u8> = (0..n).map(|i| if a.d[i] > 0.5 && a.d[i] >= b.d[i] { 1 } else if b.d[i] > 0.5 { 2 } else { 0 }).collect();
    let open: Vec<bool> = (0..n)
        .map(|i| wide_a.d[i] > 0.02 && wide_b.d[i] > 0.02 && (label[i] != 0 || (close_a.d[i] > 0.02 && close_b.d[i] > 0.02 && light.d[i] < 0.85)))
        .collect();
    (0..n).filter(|&i| open[i]).for_each(|i| label[i] = 0);
    let around = |i: usize| {
        let (x, y) = (i % width, i / width);
        [(x > 0).then(|| i - 1), (x + 1 < width).then(|| i + 1), (y > 0).then(|| i - width), (y + 1 < height).then(|| i + width)].into_iter().flatten()
    };
    let mut queue: std::collections::BinaryHeap<std::cmp::Reverse<(usize, usize, usize, u8)>> = Default::default();
    let mut order = 0;
    for i in (0..n).filter(|&i| label[i] != 0) {
        for j in around(i).filter(|&j| open[j] && label[j] == 0) {
            queue.push(std::cmp::Reverse((slope[j], order, j, label[i])));
            order += 1;
        }
    }
    while let Some(std::cmp::Reverse((_, _, i, side))) = queue.pop() {
        if label[i] != 0 {
            continue;
        }
        label[i] = side;
        for j in around(i).filter(|&j| open[j] && label[j] == 0) {
            queue.push(std::cmp::Reverse((slope[j], order, j, side)));
            order += 1;
        }
    }
    // room edges are straight: where the picture shows a straight line through the band, it is the boundary
    let mut side_a: Vec<f32> = (0..n).map(|i| if open[i] { (label[i] == 1) as u8 as f32 } else { a.d[i] }).collect();
    let mut side_b: Vec<f32> = (0..n).map(|i| if open[i] { (label[i] == 2) as u8 as f32 } else { b.d[i] }).collect();
    let band: Vec<bool> = (0..n).map(|i| wide_a.d[i] > 0.02 && wide_b.d[i] > 0.02).collect();
    let mut done = vec![false; n];
    for line in lines(&light, &band, r as f32) {
        let ([cx, cy], [dx, dy], lo, hi) = (line.mid, line.dir, line.lo, line.hi);
        let (nx, ny) = (-dy, dx);
        let sample = |p: &Plane, t: f32, off: f32| {
            let x = (cx + t * dx + off * nx).round().clamp(0.0, (width - 1) as f32) as usize;
            let y = (cy + t * dy + off * ny).round().clamp(0.0, (height - 1) as f32) as usize;
            p.d[y * width + x]
        };
        // which surface lies on which side of it, judged a little away from it where the outlines can be trusted
        let share = |p: &Plane, sg: f32| {
            let (mut hit, mut all) = (0.0, 0.0f32);
            for t in (lo as i32..=hi as i32).step_by(2) {
                for k in [0.6, 0.9, 1.2, 1.5] {
                    hit += (sample(p, t as f32, sg * k * r as f32) > 0.5) as u8 as f32;
                    all += 1.0;
                }
            }
            hit / all.max(1.0)
        };
        let wall_side = if share(&a, 1.0) > 0.6 && share(&b, -1.0) > 0.6 {
            1.0
        } else if share(&a, -1.0) > 0.6 && share(&b, 1.0) > 0.6 {
            -1.0
        } else {
            continue;
        };
        for i in (0..n).filter(|&i| band[i]) {
            let (x, y) = ((i % width) as f32 - cx, (i / width) as f32 - cy);
            let (t, off) = (x * dx + y * dy, x * nx + y * ny);
            if done[i] || t < lo - 1.0 || t > hi + 1.0 || off.abs() >= r as f32 {
                continue;
            }
            // only where, at this very place along the line, the two sides still differ as claimed
            if sample(&a, t, wall_side * r as f32) <= 0.5 || sample(&b, t, -wall_side * r as f32) <= 0.5 {
                continue;
            }
            done[i] = true;
            if a.d[i] > 0.3 || b.d[i] > 0.3 || label[i] != 0 {
                side_a[i] = (off * wall_side + 0.5).clamp(0.0, 1.0);
                side_b[i] = 1.0 - side_a[i];
            }
        }
    }
    let moved = |p: &Plane, was: &Plane, now: &[f32]| {
        let change = Plane::from_fn(width, height, |x, y| {
            let i = y * width + x;
            now[i] - was.d[i]
        });
        p.zip(&resize_linear(&change, p.w, p.h), |v, d| (v + d).clamp(0.0, 1.0))
    };
    (moved(wall, &a, &side_a), moved(ceiling, &b, &side_b))
}

/// Which face each pixel belongs to. Regions of the mask between steps of light are faces; the rest of the picture
/// takes the nearest face, so that nothing bleeds across a corner when the result is enlarged.
fn faces(l: &[f32], mask: &[f32], width: usize, height: usize) -> (Vec<usize>, usize) {
    let n = width * height;
    let smooth = blur(l, &vec![1.0; n], width, height, 1);
    let step = (width / 180).max(2);
    let at = |x: usize, y: usize| smooth[y.min(height - 1) * width + x.min(width - 1)];
    let flat: Vec<bool> = (0..n)
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let dx = at(x + step, y) - at(x.saturating_sub(step), y);
            let dy = at(x, y + step) - at(x, y.saturating_sub(step));
            mask[i] > 0.5 && dx.hypot(dy) < 5.0
        })
        .collect();
    let around = |i: usize| {
        let (x, y) = (i % width, i / width);
        [(x > 0).then(|| i - 1), (x + 1 < width).then(|| i + 1), (y > 0).then(|| i - width), (y + 1 < height).then(|| i + width)].into_iter().flatten()
    };
    let none = usize::MAX;
    let mut face = vec![none; n];
    let (mut count, mut seen) = (0, vec![false; n]);
    for from in 0..n {
        if !flat[from] || seen[from] {
            continue;
        }
        let mut members = vec![from];
        seen[from] = true;
        let mut next = 0;
        while next < members.len() {
            for j in around(members[next]) {
                if flat[j] && !seen[j] {
                    seen[j] = true;
                    members.push(j);
                }
            }
            next += 1;
        }
        if members.len() > n / 300 {
            members.iter().for_each(|&i| face[i] = count);
            count += 1;
        }
    }
    if count == 0 {
        return (vec![0; n], 1);
    }
    let mut edge: std::collections::VecDeque<usize> = (0..n).filter(|&i| face[i] != none).collect();
    while let Some(i) = edge.pop_front() {
        for j in around(i) {
            if face[j] == none {
                face[j] = face[i];
                edge.push_back(j);
            }
        }
    }
    (face, count)
}

/// The smooth fall of light over a face: a second-order surface, fitted so that things and shadows count for little.
fn fit(l: &[f32], weight: &[f32], width: usize, height: usize) -> Option<[f64; 6]> {
    let terms = |i: usize| {
        let (x, y) = ((i % width) as f64 / width as f64 - 0.5, (i / width) as f64 / height as f64 - 0.5);
        [1.0, x, y, x * x, x * y, y * y]
    };
    let mut c: Option<[f64; 6]> = None;
    for _ in 0..4 {
        let mut m = [[0.0f64; 7]; 6];
        for i in (0..l.len()).step_by(3).filter(|&i| weight[i] > 0.5) {
            let t = terms(i);
            let off = c.map_or(0.0, |c| (l[i] as f64 - (0..6).map(|k| c[k] * t[k]).sum::<f64>()).abs());
            let w = if off > 6.0 { 6.0 / off } else { 1.0 };
            for r in 0..6 {
                for k in 0..6 {
                    m[r][k] += w * t[r] * t[k];
                }
                m[r][6] += w * t[r] * l[i] as f64;
            }
        }
        if m[0][0] < 30.0 {
            return None;
        }
        // a little pull towards flat, for faces that are too narrow to say how they curve
        for r in 1..6 {
            m[r][r] += 1e-4 * m[0][0];
        }
        for p in 0..6 {
            let best = (p..6).max_by(|&a, &b| m[a][p].abs().total_cmp(&m[b][p].abs()))?;
            m.swap(p, best);
            if m[p][p].abs() < 1e-12 {
                return None;
            }
            for r in 0..6 {
                if r != p {
                    let f = m[r][p] / m[p][p];
                    for k in p..7 {
                        m[r][k] -= f * m[p][k];
                    }
                }
            }
        }
        c = Some(std::array::from_fn(|k| m[k][6] / m[k][k]));
    }
    c
}

/// A new colour for the wall: how much of it, its colour in Lab, and its own lightness (0: as light as the wall is).
pub struct Coat {
    pub amount: f32,
    pub a: f32,
    pub b: f32,
    pub light: f32,
}

impl Coat {
    /// From what the sliders hold: `hue` a share of the circle, `richness` 0 to 1.
    pub fn of(amount: f32, hue: f32, richness: f32, light: f32) -> Coat {
        let (s, k) = (hue * std::f32::consts::TAU).sin_cos();
        Coat { amount, a: 80.0 * richness * k, b: 80.0 * richness * s, light }
    }
}

/// The pixel under another paint. A photo of a wall is its paint times the light falling on it, so in linear light the
/// old paint is divided out and the new one multiplied in: shade, lamp glow and grain stay as they were.
fn coated(c: [f32; 3], wall: [f32; 3], coat: &Coat) -> [f32; 3] {
    let light = if coat.light > 0.0 { coat.light * 100.0 } else { wall[0] };
    let old = lab_to_rgb(wall[0], wall[1], wall[2]).map(crate::color::decode);
    let new = lab_to_rgb(light, coat.a, coat.b).map(crate::color::decode);
    [0, 1, 2].map(|i| {
        let mut v = crate::color::decode(c[i]) * (new[i] / old[i].max(0.02));
        if v > 0.8 {
            v = 0.8 + 0.2 * ((v - 0.8) / 0.2).tanh();
        }
        crate::color::encode(v.max(0.0))
    })
}

/// Cloth in another colour. Its folds are its own colour in more or less light, so the new colour is multiplied into
/// that light and every crease stays. What differs much in colour or is far darker (a print, a wooden frame) is left.
pub fn dye(picture: &mut Rgb, mask: &Plane, coat: &Coat) {
    let (w, h) = (picture[0].w, picture[0].h);
    let settled = crate::objects::follow_colour(picture, mask, (w / 300).max(2), 2e-4);
    let lab = |i: usize| rgb_to_lab(picture[0].d[i], picture[1].d[i], picture[2].d[i]);
    let sure: Vec<[f32; 3]> = (0..w * h).step_by(7).filter(|&i| settled.d[i] > 0.8).map(lab).collect();
    if sure.len() < 50 {
        return;
    }
    let base: [f32; 3] = std::array::from_fn(|k| {
        let mut v: Vec<f32> = sure.iter().map(|p| p[k]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() * if k == 0 { 7 } else { 5 } / 10]
    });
    for i in 0..w * h {
        let inside = ((settled.d[i] - 0.25) / 0.5).clamp(0.0, 1.0);
        if inside == 0.0 {
            continue;
        }
        let v = rgb_to_lab(picture[0].d[i], picture[1].d[i], picture[2].d[i]);
        let near = ((35.0 - (v[1] - base[1]).hypot(v[2] - base[2])) / 10.0).clamp(0.0, 1.0) * ((v[0] - base[0] + 55.0) / 10.0).clamp(0.0, 1.0);
        let t = coat.amount.clamp(0.0, 1.0) * inside * near;
        if t > 0.0 {
            let c = [0, 1, 2].map(|p| picture[p].d[i]);
            let new = coated(c, base, coat);
            for p in 0..3 {
                picture[p].d[i] = c[p] + t * (new[p] - c[p]);
            }
        }
    }
}

/// `paint` (0 to 1) gives each face its one colour: that of its least coloured third, which is the paint where lamps
/// and furniture have not stained it. `even` (0 to 1) replaces blotches of light by the face's smooth fall of light.
fn work_size(picture: &Rgb) -> (usize, usize) {
    let width = WORK.min(picture[0].w);
    (width, (picture[0].h * width / picture[0].w).max(1))
}

/// `fill` (0 to 1) lifts the parts of a face that lie in shade towards the face's own light; nothing is darkened.
pub fn lay(picture: &mut Rgb, mask: &Plane, paint: f32, even: f32, coat: Option<&Coat>, fill: f32) {
    let (full_w, full_h) = (picture[0].w, picture[0].h);
    // paint ends at an edge: the mask is settled onto the picture's own edges, and its faint outskirts are dropped, or
    // a new colour would show on whatever stands near the wall
    let settled = crate::objects::follow_colour(picture, mask, (full_w / 300).max(2), 2e-4).map(|v| {
        let t = ((v - 0.25) / 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    });
    let mask = &settled;
    let (width, height) = work_size(picture);
    let n = width * height;
    let small: Rgb = std::array::from_fn(|c| resize_linear(&picture[c], width, height));
    let m = resize_linear(mask, width, height).d;
    let lab: Vec<[f32; 3]> = (0..n).map(|i| rgb_to_lab(small[0].d[i], small[1].d[i], small[2].d[i])).collect();
    let l: Vec<f32> = lab.iter().map(|v| v[0]).collect();
    let (face, count) = faces(&l, &m, width, height);
    let (mut ta, mut tb, mut dl) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    // the light the wall has there, to tell the wall from a dark or bright thing lying in its mask
    let mut tl = l.clone();
    let mut wall_light = l.clone();
    let mut shade = vec![0.0f32; n];
    let mut light = vec![0.0f32; n];
    // the wall's level over a wide reach: what is brighter than that is a lamp's pool, not shade to be filled
    let mut around = vec![0.0f32; n];
    // the lit wall of the mask as a whole: a flat thing far darker than it (a screen) is not one of its faces
    let mut all: Vec<f32> = (0..n).filter(|&i| m[i] > 0.5).map(|i| l[i]).collect();
    all.sort_by(f32::total_cmp);
    let overall = all.get(all.len() * 7 / 10).copied().unwrap_or(0.0);
    // the lit wall near each place: a small spot far brighter than it is a light fitting. Dark things on the wall
    // are left out of the count, or the plain wall around a picture would pass for a light
    let lit_wall: Vec<f32> = (0..n).map(|i| (m[i] > 0.5 && l[i] > overall - 15.0) as u8 as f32).collect();
    let local = blur(&l, &lit_wall, width, height, (width / 30).max(2));
    for f in 0..count {
        let inside: Vec<usize> = (0..n).filter(|&i| face[i] == f && m[i] > 0.5).collect();
        if inside.is_empty() {
            continue;
        }
        let mut chroma: Vec<(f32, usize)> = inside.iter().map(|&i| (lab[i][1].hypot(lab[i][2]), i)).collect();
        chroma.sort_by(|a, b| a.0.total_cmp(&b.0));
        chroma.truncate((chroma.len() / 3).max(1));
        let median = |k: usize| {
            let mut v: Vec<f32> = chroma.iter().map(|c| lab[c.1][k]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        let (a, b) = (median(1), median(2));
        // the paint as seen where the face is well lit
        let mut levels: Vec<f32> = inside.iter().map(|&i| l[i]).collect();
        levels.sort_by(f32::total_cmp);
        let seen = levels[levels.len() * 7 / 10];
        if overall - seen > DARK {
            for i in (0..n).filter(|&i| face[i] == f) {
                (wall_light[i], tl[i]) = (overall, overall);
            }
            continue;
        }
        // what is far darker than the lit wall (a screen nothing named, the back of a frame) says nothing about it
        let weight: Vec<f32> = (0..n).map(|i| if face[i] == f && seen - l[i] < DARK { m[i] } else { 0.0 }).collect();
        let surface = if even > 0.0 || fill > 0.0 { fit(&l, &weight, width, height) } else { None };
        let want = |i: usize, c: [f64; 6]| {
            let (x, y) = ((i % width) as f64 / width as f64 - 0.5, (i / width) as f64 / height as f64 - 0.5);
            (c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y) as f32
        };
        let low = surface.filter(|_| even > 0.0).map(|c| {
            // only what is near the fitted light counts as wall, so a frame or a deep shadow is not spread around
            let plain: Vec<f32> = (0..n)
                .map(|i| (want(i, c) - l[i]).clamp(-25.0, 25.0))
                .collect();
            let near: Vec<f32> = weight.iter().zip(&plain).map(|(w, d)| w * ramp(d.abs(), 10.0, 22.0)).collect();
            blur(&plain, &near, width, height, (width / 40).max(1))
        });
        let wide = blur(&l, &weight, width, height, (width / 8).max(1));
        let lit = blur(&l, &weight, width, height, (width / 40).max(1));
        for i in (0..n).filter(|&i| face[i] == f) {
            tl[i] = match (surface, &low) {
                (Some(c), Some(low)) => want(i, c) - low[i],
                _ => lit[i],
            };
            // how far this spot lies below the light the face should have there
            let due = surface.map_or(seen, |c| want(i, c)).min(seen + 8.0);
            light[i] = due;
            around[i] = wide[i];
            // no wall near here: nothing to go by
            shade[i] = if lit[i] > 1.0 { (due - lit[i]).clamp(0.0, 30.0) } else { 0.0 };
            wall_light[i] = seen;
            ta[i] = a;
            tb[i] = b;
            dl[i] = low.as_ref().map_or(0.0, |low| low[i]);
        }
    }
    let enlarge = |v: Vec<f32>| resize_linear(&Plane::from_vec(width, height, v), full_w, full_h);
    let (ta, tb, dl, tl) = (enlarge(ta), enlarge(tb), enlarge(dl), enlarge(tl));
    let wall_light = enlarge(wall_light);
    let local_at = enlarge(local);
    let shade = enlarge(shade);
    let light = enlarge(light);
    let around = enlarge(around);
    for i in 0..full_w * full_h {
        let share = mask.d[i];
        if share <= 0.004 {
            continue;
        }
        let c = [0, 1, 2].map(|p| picture[p].d[i]);
        let [l, a, b] = rgb_to_lab(c[0], c[1], c[2]);
        // something strongly of another colour is not paint: a picture, a plant, a switch that slipped into the mask
        let off = (a - ta.d[i]).hypot(b - tb.d[i]);
        // as light as the wall or lighter and on it: lamp light, however yellow
        let lamp = ((l - tl.d[i] + 12.0) / 8.0).clamp(0.0, 1.0);
        let same = ((55.0 + 40.0 * lamp - off) / 20.0).clamp(0.0, 1.0) * ((40.0 - (l - tl.d[i]).abs()) / 15.0).clamp(0.0, 1.0);
        let bright = ((DARK + 5.0 - (wall_light.d[i] - l)) / 10.0).clamp(0.0, 1.0);
        let same = same * bright;
        let t = paint.clamp(0.0, 1.0) * same;
        let lifted = l + same * (even.clamp(0.0, 1.0) * dl.d[i] + fill.clamp(0.0, 1.0) * shade.d[i].min((light.d[i] - l).max(0.0)) * ((around.d[i] - l) / 4.0 + 0.5).clamp(0.0, 1.0));
        let new = lab_to_rgb(lifted.clamp(0.0, 100.0), a + t * (ta.d[i] - a), b + t * (tb.d[i] - b));
        let mut new = new;
        if let Some(coat) = coat {
            // lamp light on the wall takes the new paint too, so only something far off in colour is left
            let solid = ((62.0 - (overall - l)) / 8.0).clamp(0.0, 1.0) * ((30.0 - (l - tl.d[i].max(overall))) / 8.0).clamp(0.0, 1.0);
            let solid = solid * (1.0 - ((l - 86.0) / 6.0).clamp(0.0, 1.0) * ((l - local_at.d[i].max(overall) - 8.0) / 6.0).clamp(0.0, 1.0));
            let part = solid * coat.amount.clamp(0.0, 1.0) * ((90.0 - off) / 20.0).clamp(0.0, 1.0);
            if part > 0.0 {
                let painted = coated(new, [wall_light.d[i], ta.d[i], tb.d[i]], coat);
                new = [0, 1, 2].map(|p| new[p] + part * (painted[p] - new[p]));
            }
        }
        for p in 0..3 {
            picture[p].d[i] = c[p] + share * (new[p] - c[p]);
        }
    }
}

fn ramp(v: f32, full: f32, none: f32) -> f32 {
    ((none - v) / (none - full)).clamp(0.0, 1.0)
}

/// Patched and stained places on a painted surface made like the wall around them: touch-up paint, the grime round a
/// switch or a door, a yellow mark. What differs from the wall's wide run of light and colour over a small reach is taken
/// back to it; the grain is finer than that reach and stays, and the light's wide fall is coarser and stays too. What
/// differs much (a switch, a frame, a picture) is not a patch and is neither changed nor counted.
pub fn even_out(picture: &mut Rgb, mask: &Plane, amount: f32) {
    let (full_w, full_h) = (picture[0].w, picture[0].h);
    let width = 1400.min(full_w);
    let height = (full_h * width / full_w).max(1);
    let n = width * height;
    let small: Rgb = std::array::from_fn(|c| resize_area(&picture[c], width, height));
    let m: Vec<f32> = resize_area(mask, width, height).d.iter().map(|&v| ((v - 0.6) / 0.3).clamp(0.0, 1.0)).collect();
    let lab: Vec<[f32; 3]> = (0..n).map(|i| rgb_to_lab(small[0].d[i], small[1].d[i], small[2].d[i])).collect();
    let channel: [Vec<f32>; 3] = std::array::from_fn(|k| lab.iter().map(|v| v[k]).collect());
    let (fine, wide) = ((width / 250).max(1), (width / 22).max(3));
    let mut plain = m.clone();
    let mut base = channel.clone();
    for _ in 0..2 {
        base = std::array::from_fn(|k| blur(&channel[k], &plain, width, height, wide));
        let near: Vec<f32> = blur(&channel[0], &m, width, height, fine);
        plain = (0..n).map(|i| m[i] * ramp((near[i] - base[0][i]).abs(), 7.0, 16.0) * ramp((lab[i][1] - base[1][i]).hypot(lab[i][2] - base[2][i]), 14.0, 30.0)).collect();
    }
    let weight: Vec<f32> = plain.iter().map(|&v| v + 1e-4).zip(&m).map(|(v, &m)| if m > 0.0 { v } else { 0.0 }).collect();
    // where there is much detail there are things, not a patched wall
    let close: Vec<f32> = blur(&channel[0], &m, width, height, 1);
    let around: Vec<f32> = blur(&channel[0], &m, width, height, 5);
    let detail = crate::img::box_mean(&Plane::from_vec(width, height, (0..n).map(|i| ((close[i] - around[i]).abs() > 3.0) as u8 as f32).collect()), (width / 60).max(2));
    let calm = resize_linear(&detail.map(|d| ((0.10 - d) / 0.05).clamp(0.0, 1.0)), full_w, full_h);
    let near: [Vec<f32>; 3] = std::array::from_fn(|k| blur(&channel[k], &weight, width, height, fine));
    let enlarge = |v: &[f32]| resize_linear(&Plane::from_vec(width, height, v.to_vec()), full_w, full_h);
    let off: [Plane; 3] = std::array::from_fn(|k| enlarge(&(0..n).map(|i| near[k][i] - base[k][i]).collect::<Vec<_>>()));
    let near: [Plane; 3] = std::array::from_fn(|k| enlarge(&near[k]));
    for i in 0..full_w * full_h {
        if mask.d[i] <= 0.004 {
            continue;
        }
        let c = [0, 1, 2].map(|p| picture[p].d[i]);
        let [l, a, b] = rgb_to_lab(c[0], c[1], c[2]);
        // a pixel far from what lies close by is an edge or a thing on the wall
        let on = ramp((l - near[0].d[i]).abs(), 8.0, 20.0) * ramp((a - near[1].d[i]).hypot(b - near[2].d[i]), 14.0, 30.0);
        let patch = ramp(off[0].d[i].abs(), 7.0, 12.0) * ramp(off[1].d[i].hypot(off[2].d[i]), 14.0, 28.0) * calm.d[i];
        let t = amount.clamp(0.0, 1.0) * mask.d[i] * on * patch;
        if t > 0.0 {
            let new = lab_to_rgb((l - off[0].d[i]).clamp(0.0, 100.0), a - off[1].d[i], b - off[2].d[i]);
            for p in 0..3 {
                picture[p].d[i] = c[p] + t * (new[p] - c[p]);
            }
        }
    }
}

/// The middle value of the square `r` round every pixel, to the nearest of 256 steps.
fn median(p: &Plane, r: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let v: Vec<u8> = p.d.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect();
    let mut out = Plane::new(w, h, 0.0);
    out.d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let rows = y.saturating_sub(r)..(y + r + 1).min(h);
        let mut counts = [0u32; 256];
        let mut total = 0u32;
        let column = |counts: &mut [u32; 256], x: usize, by: i32| {
            for yy in rows.clone() {
                let c = &mut counts[v[yy * w + x] as usize];
                *c = c.wrapping_add_signed(by);
            }
        };
        for x in 0..r.min(w) {
            column(&mut counts, x, 1);
            total += rows.len() as u32;
        }
        for (x, out) in row.iter_mut().enumerate() {
            if x + r < w {
                column(&mut counts, x + r, 1);
                total += rows.len() as u32;
            }
            if x > r {
                column(&mut counts, x - r - 1, -1);
                total -= rows.len() as u32;
            }
            let mut seen = 0;
            let middle = counts.iter().position(|&c| {
                seen += c;
                2 * seen >= total
            });
            *out = middle.unwrap_or(0) as f32 / 255.0;
        }
    });
    out
}

/// Hair cracks, specks and scuffs on a wall: thin marks a little darker or lighter than the middle of what surrounds
/// them. A cable, a switch or a frame differs by much more and is left.
pub fn unmark(picture: &mut Rgb, mask: &Plane, amount: f32) {
    let (w, h) = (picture[0].w, picture[0].h);
    let k = w as f32 / 6000.0;
    let r = ((14.0 * k).round() as usize).max(2);
    // not near the outline, where the wall's own edges are thin marks too
    let inside = erode(&mask.map(|v| (v > 0.9) as u8 as f32), &Elem::rect(2 * r + 3, 2 * r + 3));
    let middle: Rgb = std::array::from_fn(|c| median(&picture[c], r));
    let off = Plane::from_vec(w, h, (0..w * h).map(|i| (0..3).map(|c| picture[c].d[i] - middle[c].d[i]).sum::<f32>() / 3.0 * 255.0).collect());
    let mark = Plane::from_vec(w, h, off.d.iter().zip(&inside.d).map(|(&d, &m)| m * ((d.abs() - 2.5) / 2.0).clamp(0.0, 1.0) * ((30.0 - d.abs()) / 8.0).clamp(0.0, 1.0)).collect());
    let busy = crate::img::box_mean(&Plane::from_vec(w, h, off.d.iter().map(|d| (d.abs() > 3.0) as u8 as f32).collect()), ((90.0 * k) as usize).max(4));
    let mark = dilate(&mark, &Elem::rect(3, 3)).zip(&busy, |m, b| m * ((0.07 - b) / 0.03).clamp(0.0, 1.0));
    for c in 0..3 {
        for i in 0..w * h {
            let t = amount.clamp(0.0, 1.0) * mark.d[i] * inside.d[i];
            if t > 0.0 {
                picture[c].d[i] += t * (middle[c].d[i] - picture[c].d[i]);
            }
        }
    }
}

/// Worn upholstery made whole. Where the cover has flaked, small pale scraps with sharp edges show on it: they are filled
/// from the leather round them. The black specks left between are then taken up to the middle value of their
/// surroundings. Folds, seams and the broad shine on the cushions are far wider than either, and stay.
pub fn renew(picture: &mut Rgb, mask: &Plane, amount: f32) {
    let (full_w, full_h) = (picture[0].w, picture[0].h);
    // only the part of the photo the sofa is in is worked on
    let (mut x0, mut y0, mut x1, mut y1) = (full_w, full_h, 0, 0);
    for (i, _) in mask.d.iter().enumerate().filter(|p| *p.1 > 0.5) {
        let (x, y) = (i % full_w, i / full_w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    if x1 <= x0 {
        return;
    }
    let k = full_w as f32 / 6000.0;
    let size = |px: f32| ((px * k).round() as usize).max(1);
    let margin = size(60.0);
    (x0, y0, x1, y1) = (x0.saturating_sub(margin), y0.saturating_sub(margin), (x1 + margin).min(full_w), (y1 + margin).min(full_h));
    let (w, h) = (x1 - x0, y1 - y0);
    let cut = |p: &Plane| Plane::from_fn(w, h, |x, y| p.d[(y0 + y) * full_w + x0 + x]);
    let original: Rgb = std::array::from_fn(|c| cut(&picture[c]));
    let sofa: Vec<bool> = cut(mask).d.iter().map(|&v| v > 0.5).collect();
    let mean = |p: &Rgb| Plane::from_vec(w, h, (0..w * h).map(|i| (p[0].d[i] + p[1].d[i] + p[2].d[i]) / 3.0).collect());
    let light = mean(&original);
    let grain: Vec<f32> = (0..w * h).map(|i| ((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 65535.0 - 0.5).collect();
    let square = |px: f32| Elem::rect(size(px) | 1, size(px) | 1);

    // the pale flakes: brighter than anything that size allows, with a sharp edge close by
    let opened = dilate(&erode(&light, &square(41.0)), &square(41.0));
    let smooth = gauss(&light, 1.2 * k);
    let sharp = Plane::from_fn(w, h, |x, y| {
        let at = |x: usize, y: usize| smooth.d[y * w + x];
        let dx = (at((x + 1).min(w - 1), y) - at(x.saturating_sub(1), y)) / 2.0;
        let dy = (at(x, (y + 1).min(h - 1)) - at(x, y.saturating_sub(1))) / 2.0;
        dx.hypot(dy)
    });
    let sharp = dilate(&sharp, &square(5.0));
    let seed = Plane::from_vec(w, h, (0..w * h).map(|i| (sofa[i] && light.d[i] - opened.d[i] > 13.0 / 255.0 && sharp.d[i] > 13.0 / 255.0) as u8 as f32).collect());
    let spot = dilate(&erode(&dilate(&seed, &square(5.0)), &square(5.0)), &square(5.0));
    let near = dilate(&spot, &square(7.0));
    let mut good: Vec<f32> = (0..w * h).map(|i| (sofa[i] && near.d[i] < 0.5) as u8 as f32).collect();
    let mut todo: Vec<bool> = (0..w * h).map(|i| sofa[i] && spot.d[i] > 0.5).collect();
    let mut cover = original.clone();
    for reach in [6.0, 14.0, 30.0, 70.0, 170.0] {
        let r = size(reach);
        let blurred: [Vec<f32>; 3] = std::array::from_fn(|c| blur(&original[c].d, &good, w, h, r));
        let around = crate::img::box_mean(&Plane::from_vec(w, h, good.clone()), r);
        for i in 0..w * h {
            if !todo[i] || (around.d[i] <= 0.15 && reach < 100.0) {
                continue;
            }
            for c in 0..3 {
                cover[c].d[i] = blurred[c][i];
            }
            todo[i] = false;
        }
    }
    let soft = gauss(&spot, 1.0 * k);
    let mut filled = original.clone();
    for i in 0..w * h {
        let t = soft.d[i] * sofa[i] as u8 as f32;
        for c in 0..3 {
            let new = original[c].d[i].min((cover[c].d[i] + grain[i] * 12.0 / 255.0).max(0.0));
            filled[c].d[i] = original[c].d[i] + t * (new - original[c].d[i]);
        }
    }

    // the black specks between them
    let r = size(9.0);
    let middle: Rgb = std::array::from_fn(|c| median(&filled[c], r));
    let (filled_light, middle_light) = (mean(&filled), mean(&middle));
    let speck = Plane::from_vec(w, h, (0..w * h).map(|i| (sofa[i] && middle_light.d[i] - filled_light.d[i] > 14.0 / 255.0) as u8 as f32).collect());
    let speck = gauss(&dilate(&speck, &square(3.0)), 0.8 * k);
    good.clear();
    let amount = amount.clamp(0.0, 1.0);
    for y in 0..h {
        for x in 0..w {
            let (i, at) = (y * w + x, (y0 + y) * full_w + x0 + x);
            for c in 0..3 {
                let up = filled[c].d[i].max(middle[c].d[i] + grain[i] * 12.0 / 255.0);
                let new = filled[c].d[i] + speck.d[i] * sofa[i] as u8 as f32 * (up - filled[c].d[i]);
                picture[c].d[at] = original[c].d[i] + amount * (new - original[c].d[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stained_wall_gets_one_colour_and_the_corner_stays() {
        let (w, h) = (200, 100);
        // two faces of a white wall, the right one in shade, with a yellow patch on the left one
        let shade = |x: usize| if x < 100 { 0.8 } else { 0.55 };
        let mut picture: Rgb = std::array::from_fn(|p| {
            Plane::from_fn(w, h, |x, y| {
                let stain = if p == 2 && (20..50).contains(&x) && (30..60).contains(&y) { 0.15 } else { 0.0 };
                shade(x) - stain
            })
        });
        let mask = Plane::from_fn(w, h, |_, _| 1.0);
        lay(&mut picture, &mask, 1.0, 1.0, None, 0.0);
        let at = |p: usize, x: usize, y: usize| picture[p].d[y * w + x];
        assert!((at(0, 35, 45) - at(2, 35, 45)).abs() < 0.02, "stain left: {} {}", at(0, 35, 45), at(2, 35, 45));
        assert!(at(0, 90, 50) - at(0, 110, 50) > 0.2, "corner lost: {} {}", at(0, 90, 50), at(0, 110, 50));
    }

    #[test]
    fn a_new_coat_keeps_the_fall_of_light() {
        let (w, h) = (200, 100);
        let mut picture: Rgb = std::array::from_fn(|_| Plane::from_fn(w, h, |x, _| 0.8 - 0.2 * x as f32 / w as f32));
        let linear = |p: &Rgb, c: usize, x: usize| crate::color::decode(p[c].d[50 * w + x]);
        let before = linear(&picture, 1, 20) / linear(&picture, 1, 180);
        let coat = Coat { amount: 1.0, a: -15.0, b: 10.0, light: 0.0 };
        lay(&mut picture, &Plane::from_fn(w, h, |_, _| 1.0), 1.0, 0.0, Some(&coat), 0.0);
        assert!(linear(&picture, 1, 100) > linear(&picture, 0, 100) * 1.1, "not green");
        let after = linear(&picture, 1, 20) / linear(&picture, 1, 180);
        assert!((after / before - 1.0).abs() < 0.1, "light changed: {before} {after}");
    }

    #[test]
    fn shade_is_lifted_and_lit_wall_is_left() {
        let (w, h) = (200, 100);
        // two faces, parted by a step of light; a soft shadow lies on the left one
        let mut picture: Rgb = std::array::from_fn(|_| {
            Plane::from_fn(w, h, |x, y| {
                let shadow = 0.12 * (1.0 - (((x as f32 - 40.0).powi(2) + (y as f32 - 50.0).powi(2)).sqrt() / 30.0)).max(0.0);
                if x < 120 { 0.75 - shadow } else { 0.5 }
            })
        });
        let mask = Plane::from_fn(w, h, |_, _| 1.0);
        let before = picture[0].d[50 * w + 40];
        lay(&mut picture, &mask, 0.0, 0.0, None, 1.0);
        assert!(picture[0].d[50 * w + 40] > before + 0.04, "not lifted");
        assert!((picture[0].d[50 * w + 160] - 0.5).abs() < 0.02 && picture[0].d[10 * w + 100] < 0.78);
    }
}

#[cfg(test)]
mod meet_tests {
    use super::*;

    #[test]
    fn a_wandering_outline_settles_on_the_edge_in_the_picture() {
        let (w, h) = (700, 200);
        // ceiling above row 100, slightly lighter; the outlines wander about that line
        let picture: Rgb = std::array::from_fn(|_| Plane::from_fn(w, h, |_, y| if y < 100 { 0.75 } else { 0.68 }));
        let line = |x: usize| 100 + [0, 6, 0, 0][(x / 20) % 4] - [0, 0, 0, 6][(x / 20) % 4];
        let ceiling = Plane::from_fn(w, h, |x, y| (y < line(x)) as u8 as f32);
        let wall = Plane::from_fn(w, h, |x, y| (y >= line(x)) as u8 as f32);
        let (wall, ceiling) = meet(&picture, &wall, &ceiling);
        for x in [30, 70, 350] {
            assert!(wall.d[96 * w + x] < 0.1 && ceiling.d[96 * w + x] > 0.9, "wall above the edge at {x}");
            assert!(wall.d[104 * w + x] > 0.9 && ceiling.d[104 * w + x] < 0.1, "ceiling below the edge at {x}");
        }
    }
}
