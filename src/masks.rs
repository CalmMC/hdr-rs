//! All region masks, built once from the colour-matched base image. Each pixel is then shared between the regions by
//! priority (window > lamp > coloured > bedding > wall > rest), so the weights always sum to 1: no gaps, no overlaps.

use crate::img::*;
use rayon::prelude::*;

pub struct Regions {
    pub window: Plane,
    pub lamp: Plane,
    pub coloured: Plane,
    pub bedding: Plane,
    pub wall: Plane,
    pub rest: Plane,
}

#[inline]
pub fn ramp(v: f32, from: f32, width: f32) -> f32 {
    ((v - from) / width).clamp(0.0, 1.0)
}

fn work_size(w: usize, h: usize, target: usize) -> (usize, usize) {
    (target, (h * target + w / 2) / w)
}

fn keep_large(p: &Plane, min_area: f32) -> Plane {
    let (lab, st) = components(p);
    let min = (min_area * p.d.len() as f32) as usize;
    Plane::from_vec(p.w, p.h, lab.iter().map(|&l| (l > 0 && st[l as usize].area > min) as u8 as f32).collect())
}

/// Glass, view and frames: the stage-1 window mask, slightly grown and feathered.
pub fn window_zone(m: &Plane) -> Plane {
    let (w, h) = (m.w, m.h);
    if m.max() < 0.1 {
        return Plane::new(w, h, 0.0);
    }
    let (sw, sh) = work_size(w, h, 1500);
    let small = resize_area(m, sw, sh).map(|v| (v > 0.16) as u8 as f32);
    let r = ((0.006 * sw as f32) as usize).max(2);
    resize_linear(&gauss(&dilate(&small, &Elem::ellipse(2 * r + 1)), (0.003 * sw as f32).max(1.0)), w, h)
}

/// Downlights, bulbs and chandeliers: compact very bright blobs, and clusters of fine sparkling detail in the upper frame.
fn lamps(l: &Plane, a: &Plane, b: &Plane) -> Plane {
    let (w, h) = (l.w, l.h);
    let area = (w * h) as f32;
    let (lab, st) = components(&l.map(|v| (v > 95.0) as u8 as f32));
    let mut blob = Plane::new(w, h, 0.0);
    for (i, s) in st.iter().enumerate().skip(1) {
        if s.area < 3 || s.area as f32 > 0.0015 * area {
            continue;
        }
        if s.w.max(s.h) as f32 > 3.0 * s.w.min(s.h).max(1) as f32 || (s.area as f32) < 0.45 * (s.w * s.h) as f32 {
            continue;
        }
        let pad = ((0.8 * s.w.max(s.h) as f32) as usize).max(4);
        let (mut ring, mut inner) = (Vec::new(), 0.0f32);
        for y in s.y.saturating_sub(pad)..(s.y + s.h + pad).min(h) {
            for x in s.x.saturating_sub(pad)..(s.x + s.w + pad).min(w) {
                if lab[y * w + x] == i as u32 {
                    inner += l.d[y * w + x];
                } else {
                    ring.push(l.d[y * w + x]);
                }
            }
        }
        if !ring.is_empty() && percentile_mut(&mut ring, 40.0) > inner / s.area as f32 - 5.0 {
            continue; // does not stand out from its surroundings (white trim, tile)
        }
        for (v, &n) in blob.d.iter_mut().zip(&lab) {
            if n == i as u32 {
                *v = 1.0;
            }
        }
    }
    let blob = dilate(&blob, &Elem::ellipse(13));
    let fine = l.zip(&gauss(l, 2.0), |a, b| ((a - b).abs() > 5.0) as u8 as f32);
    let texture = gauss(&fine, 6.0 * crate::img::size_factor(fine.w, fine.h));
    let mut cluster = texture.zip(l, |t, l| (t > 0.22 && l > 55.0) as u8 as f32);
    for v in &mut cluster.d[(h as f32 * 0.62) as usize * w..] {
        *v = 0.0;
    }
    let open = dilate(&erode(&cluster, &Elem::rect(5, 5)), &Elem::rect(5, 5));
    let (lab, st) = components(&close(&open, &Elem::ellipse(15)));
    let mut sums = vec![(0usize, 0.0f32, 0.0f32); st.len()];
    for (i, &n) in lab.iter().enumerate() {
        let s = &mut sums[n as usize];
        s.0 += (l.d[i] > 90.0) as usize;
        s.1 += l.d[i];
        s.2 += a.d[i].hypot(b.d[i]);
    }
    let ok: Vec<bool> = st
        .iter()
        .zip(&sums)
        .enumerate()
        .map(|(i, (s, &(hot, sl, sc)))| {
            let n = s.area as f32;
            i > 0
                && n > 0.0008 * area
                && n < 0.03 * area
                && (s.w as f32) < 0.25 * w as f32
                && (s.h as f32) < 0.35 * h as f32
                && (s.w.max(s.h) as f32) < 2.8 * s.w.min(s.h).max(1) as f32
                && n > 0.32 * (s.w * s.h) as f32
                && (s.y as f32 + s.h as f32 / 2.0) < 0.5 * h as f32
                && hot as f32 / n > 0.18
                && sl / n > 78.0
                && sc / n < 30.0
                && sc / n > 7.0 // fittings have colour (brass, warm crystal); glints on white tile have none
        })
        .collect();
    let fixtures = dilate(&Plane::from_vec(w, h, lab.iter().map(|&n| ok[n as usize] as u8 as f32).collect()), &Elem::ellipse(17));
    // only the fitting itself: the plain wall or ceiling around it is treated like the rest of the wall
    let own = fine.zip(l, |f, l| (f > 0.5 || l > 95.0) as u8 as f32);
    let own = dilate(&own, &Elem::ellipse(9));
    gauss(&blob.zip(&fixtures, f32::max).zip(&own, f32::min), 3.0).map(|v| (v * 1.4).clamp(0.0, 1.0))
}

/// Things with real colour (curtains, furniture, art, printed motifs): neutralising steps leave their colour alone.
fn coloured(a: &Plane, b: &Plane, l: &Plane) -> Plane {
    let (w, h) = (a.w, a.h);
    let ch = a.zip(b, f32::hypot);
    let strong = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let (c, l, b) = (ch.d[i], l.d[i], b.d[i]);
        let plain = ramp(c, 16.0, 10.0).max(ramp(c, 12.0, 6.0) * (l < 55.0) as u8 as f32);
        // white things lit by the sky turn pale blue: light and bluish needs much more colour to count as coloured
        let skylit = ramp(l, 55.0, 10.0) * ramp(-b, 4.0, 6.0);
        plain * (1.0 - skylit) + ramp(c, 34.0, 12.0) * skylit
    });
    // small crisp prints on a light neutral ground (tile patterns, labels) count even when pale
    let cand = ch.map(|c| (c > 9.0) as u8 as f32);
    let step = [l, a, b]
        .iter()
        .map(|p| dilate(p, &Elem::rect(5, 5)).zip(&erode(p, &Elem::rect(5, 5)), |x, y| x - y))
        .reduce(|x, y| x.zip(&y, |a, b| a + b))
        .expect("three planes");
    let inner = erode(&cand, &Elem::rect(3, 3));
    let (lab, st) = components(&cand);
    let mut edge = vec![(0usize, 0usize); st.len()];
    for i in 0..w * h {
        if lab[i] > 0 && inner.d[i] < 0.5 {
            let e = &mut edge[lab[i] as usize];
            e.0 += 1;
            e.1 += (step.d[i] > 12.0) as usize;
        }
    }
    let keep: Vec<bool> = st
        .iter()
        .zip(&edge)
        .enumerate()
        .map(|(i, (s, &(total, sharp)))| {
            let area = s.area as f32 / (w * h) as f32;
            i > 0
                && area > 2e-5
                && area < 4e-3
                && sharp as f32 > 0.72 * total.max(1) as f32
                && (s.w.max(s.h) as f32) < 3.5 * s.w.min(s.h).max(1) as f32
                && s.area as f32 > 0.35 * (s.w * s.h) as f32
        })
        .collect();
    let prints = dilate(&Plane::from_vec(w, h, lab.iter().map(|&n| keep[n as usize] as u8 as f32).collect()), &Elem::rect(3, 3));
    // Orange glow on a light, smooth surface high in the room is light thrown by a lamp, not the colour of a thing.
    let calm = gauss(&dilate(l, &Elem::rect(5, 5)).zip(&erode(l, &Elem::rect(5, 5)), |x, y| x - y), 3.0);
    let strong = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let (a, b) = (a.d[i], b.d[i]);
        let warm = (b > 6.0 && b > 0.6 * a && a > -6.0) as u8 as f32;
        let high = ramp(-(y as f32) / h as f32, -0.45, 0.08);
        let spill = warm * high * ramp(l.d[i], 62.0, 8.0) * ramp(-calm.d[i], -14.0, 6.0) * ((60.0 - ch.d[i]) / 8.0).clamp(0.0, 1.0);
        strong.d[i] * (1.0 - spill)
    });
    gauss(&strong.zip(&prints, f32::max), 0.8)
}

/// Mid-scale structure (folds, texture) measured only from pixels marked in `like`, so that a dark object or a window
/// next to a plain surface does not make that surface look structured.
fn structure(l: &Plane, like: &Plane, fine: f32, coarse: f32, smooth: f32) -> Plane {
    let w = l.w as f32;
    let local = |p: &Plane, sigma: f32| gauss(&p.zip(like, |v, k| v * k), sigma).zip(&gauss(like, sigma), |s, d| s / (d + 1e-4));
    let lg = gauss(l, w * fine);
    let diff = lg.zip(&local(l, w * coarse), |x, y| (x - y).abs());
    local(&diff, w * smooth)
}

/// White fabric: large, light, fairly neutral areas in the lower frame that carry folds (mid-scale structure) but no
/// hard geometry. Walls are calm and higher up; furniture and floor tiles are flat between hard edges.
fn bedding(l: &Plane, a: &Plane, b: &Plane) -> Plane {
    let (w, h) = (l.w, l.h);
    let light = Plane::from_vec(w, h, (0..w * h).map(|i| (l.d[i] > 55.0 && a.d[i].hypot(b.d[i]) < 14.0) as u8 as f32).collect());
    let folds = structure(l, &light, 0.002, 0.015, 0.008);
    let hard = gauss(&sobel_mag(&gauss(l, 1.0)).map(|g| (g > 40.0) as u8 as f32), w as f32 * 0.008);
    let cand = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let soft = folds.d[i] > 1.0 && folds.d[i] < 7.0 && hard.d[i] < 0.05;
        (y as f32 > 0.45 * h as f32 && light.d[i] > 0.5 && soft) as u8 as f32
    });
    let cand = dilate(&erode(&cand, &Elem::ellipse(7)), &Elem::ellipse(7));
    let big = fill_holes(&close(&keep_large(&cand, 0.012), &Elem::ellipse(15)));
    gauss(&big, 4.0 * crate::img::size_factor(big.w, big.h))
}

/// Painted wall and ceiling: smooth, light, near neutral, large. Grown to the real object edges with an edge-following
/// filter, so no uncorrected band is left around clocks, frames and switches.
pub fn wall(l: &Plane, a: &Plane, b: &Plane) -> Plane {
    let (w, h) = (l.w, l.h);
    let g = gauss(l, 1.0);
    let m1 = box_mean(&g, 3);
    let sd = box_mean(&g.map(|v| v * v), 3).zip(&m1, |m2, m1| (m2 - m1 * m1).max(0.0).sqrt());
    let gm = sobel_mag(&g);
    let cand = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        (l.d[i] > 56.0 && l.d[i] < 98.5 && a.d[i].hypot(b.d[i]) < 21.0 && sd.d[i] < 4.2 && gm.d[i] < 9.5) as u8 as f32
    });
    let cand = dilate(&erode(&cand, &Elem::ellipse(5)), &Elem::ellipse(5));
    let keep = close(&keep_large(&cand, 0.006), &Elem::ellipse(9));
    // grow towards edges, then let the guided filter snap the border onto them
    let strong = gm.map(|v| (v > 11.0) as u8 as f32);
    let grown = dilate(&keep, &Elem::ellipse(11)).zip(&strong, |m, e| m * (1.0 - e));
    let upper = Plane::from_fn(w, h, |_, y| ((0.85 - y as f32 / h as f32) / 0.2).clamp(0.0, 1.0));
    // folds and strong texture have high mid-scale energy
    let calm = structure(l, &cand, 0.003, 0.02, 0.004).map(|e| ((3.2 - e) / 1.6).clamp(0.0, 1.0));
    let seed = grown.zip(&upper, |a, b| a * b).zip(&calm, |a, b| a * b);
    let mut out = guided_up(&g.map(|v| v / 100.0), &seed, 6, 2e-3);
    // the snapped mask must not spread onto things that are not wall-like
    out.d.par_iter_mut().enumerate().for_each(|(i, v)| {
        let like = ramp(l.d[i], 52.0, 8.0) * ramp(-a.d[i].hypot(b.d[i]), -22.0, 6.0);
        *v = v.clamp(0.0, 1.0) * like;
    });
    out
}

/// Build every region at full size. `l a b` are the base image in Lab, `window` the stage-1 window mask.
pub fn build(l: &Plane, a: &Plane, b: &Plane, window: &Plane) -> Regions {
    let _t = crate::prof::span("stage masks");
    let (w, h) = (l.w, l.h);
    let at = |size: usize| {
        let (sw, sh) = work_size(w, h, size);
        [resize_area(l, sw, sh), resize_area(a, sw, sh), resize_area(b, sw, sh)]
    };
    let [sl, sa, sb] = at(1000);
    let [cl, ca, cb] = at(2000.min(w));
    let up = |p: Plane| resize_linear(&p, w, h);
    let ((lamp, col), (bed, wal)) = rayon::join(
        || rayon::join(|| up(lamps(&sl, &sa, &sb)), || up(coloured(&ca, &cb, &cl))),
        || rayon::join(|| up(bedding(&sl, &sa, &sb)), || up(wall(&sl, &sa, &sb))),
    );
    let window = window_zone(window);
    let mut left = Plane::new(w, h, 1.0);
    let mut claim = |mut p: Plane| {
        p.d.par_iter_mut().zip(left.d.par_iter_mut()).for_each(|(v, left)| {
            *v = v.clamp(0.0, 1.0) * *left;
            *left -= *v;
        });
        p
    };
    let window = claim(window);
    let lamp = claim(lamp);
    let coloured = claim(col);
    let bedding = claim(bed);
    let wall = claim(wal);
    Regions { window, lamp, coloured, bedding, wall, rest: left }
}
