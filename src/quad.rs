//! A window is a rectangle seen in perspective, with things in front of it (curtains, lamps, furniture).
//! Find the four sides of what is visible of each opening, fill between them, take away what stands in front,
//! and then look for frame bars only as straight lines running right across the rectangle, so that dark
//! things in the view (a building's windows, railings) are not mistaken for frame.

use crate::img::{dilate, erode, median, Elem, Plane};

const SIDE_SEEN: f32 = 0.15; // share of a side that must be unhidden before a line is fitted to it
const SIDE_TOL: f32 = 0.006; // distance from a side line that still belongs to it, fraction of picture width
const UPRIGHT_SLOPE: f32 = 0.35; // left and right sides lean at most this much (x per y)
const LEVEL_SLOPE: f32 = 0.45; // top and bottom can run steeply towards a vanishing point
const HIDDEN_REACH: usize = 10; // a front thing this close outside an edge pixel is what made that edge
const LEAST_COVERED: f32 = 0.5; // the visible opening must fill this much of its rectangle, or it is no rectangle
const BAR_WIDTH: f32 = 0.023; // widest frame bar, fraction of picture width
const ASKEW: f32 = 0.004; // how far a bar may stray from its grid line, fraction of picture width
const LEVEL_SKEW: f32 = 0.25; // most a level bar climbs across the width, share of the rectangle's height
const BAR_STEP: f32 = 0.35; // stops a bar is darker than the glass on both sides
const TRANSOM_SPAN: f32 = 0.65; // share of the width a level bar runs across
const MULLION_SPAN: f32 = 0.7; // share of one tier (between level bars) an upright bar runs across
const RIM_SPAN: f32 = 0.6; // share of a side the outer frame or sill is dark along
const LINE_SEEN: f32 = 0.3; // a line mostly behind front things says nothing

/// A side as `across = a * along + b` (upright sides: x from y; level sides: y from x).
#[derive(Clone, Copy, Debug)]
pub struct Line {
    a: f32,
    b: f32,
}

impl Line {
    fn at(&self, t: f32) -> f32 {
        self.a * t + self.b
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Quad {
    left: Line,
    right: Line,
    top: Line,
    bottom: Line,
}

impl Quad {
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.left.at(y) - 0.5 && x <= self.right.at(y) + 0.5 && y >= self.top.at(x) - 0.5 && y <= self.bottom.at(x) + 0.5
    }

    /// Top-left, top-right, bottom-right, bottom-left.
    pub fn corners(&self) -> [(f32, f32); 4] {
        let meet = |side: Line, level: Line| {
            // x = side.a * y + side.b and y = level.a * x + level.b
            let x = (side.a * level.b + side.b) / (1.0 - side.a * level.a);
            (x, level.at(x))
        };
        [meet(self.left, self.top), meet(self.right, self.top), meet(self.right, self.bottom), meet(self.left, self.bottom)]
    }
}

/// The line along the outer edge of `points` (along, across). `out` is -1 if outwards is towards smaller across.
/// Points outside a line count against it, so it settles on the outermost straight edge and passes over the
/// notches that lamps and furniture leave inside it.
fn side(points: &[(f32, f32)], out: f32, max_slope: f32, tol: f32) -> Option<Line> {
    if points.len() < 2 {
        return None;
    }
    let step = (points.len() / 60).max(1);
    let picks: Vec<(f32, f32)> = points.iter().copied().step_by(step).collect();
    let mut best: Option<(i64, Line)> = None;
    for (i, &p) in picks.iter().enumerate() {
        for &q in &picks[i + 1..] {
            if (q.0 - p.0).abs() < 1.0 {
                continue;
            }
            let a = (q.1 - p.1) / (q.0 - p.0);
            if a.abs() > max_slope {
                continue;
            }
            let line = Line { a, b: p.1 - a * p.0 };
            let score = points
                .iter()
                .map(|&(t, c)| {
                    let beyond = (c - line.at(t)) * out;
                    if beyond.abs() <= tol {
                        1
                    } else if beyond > 0.0 {
                        -1
                    } else {
                        0
                    }
                })
                .sum();
            if best.map_or(true, |(s, _)| score > s) {
                best = Some((score, line));
            }
        }
    }
    let line = best?.1;
    let near: Vec<(f32, f32)> = points.iter().copied().filter(|&(t, c)| (c - line.at(t)).abs() <= tol).collect();
    let n = near.len() as f32;
    let (mt, mc) = near.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (num, den) = near.iter().fold((0.0, 0.0), |s, p| (s.0 + (p.0 - mt) * (p.1 - mc), s.1 + (p.0 - mt) * (p.0 - mt)));
    let a = if den > 0.0 { num / den } else { 0.0 };
    Some(Line { a, b: mc - a * mt })
}

/// The rectangle of the region `label` in `lab`. `front` marks what stands before the window: an edge made by it
/// is not an edge of the window. A side that is hidden altogether runs through the region's extreme.
pub fn fit(lab: &[u32], label: u32, front: &Plane) -> Option<Quad> {
    let (w, h) = (front.w, front.h);
    let tol = (w as f32 * SIDE_TOL).max(1.5);
    // [left, right, top, bottom]
    let one = |upright: bool, out: f32| -> Option<Line> {
        let (lines, len) = if upright { (h, w) } else { (w, h) };
        let at = |t: usize, c: usize| if upright { t * w + c } else { c * w + t };
        let mut seen = Vec::new();
        let mut spanned = 0usize;
        let mut extreme: Option<f32> = None;
        for t in 0..lines {
            let inside = |c: &usize| lab[at(t, *c)] == label;
            let edge = if out < 0.0 { (0..len).find(inside) } else { (0..len).rev().find(inside) };
            let Some(c) = edge else { continue };
            spanned += 1;
            extreme = Some(extreme.map_or(c as f32, |e| if (c as f32 - e) * out > 0.0 { c as f32 } else { e }));
            let beyond = |k: usize| c as isize + out as isize * k as isize;
            let cut = beyond(1) < 0 || beyond(1) >= len as isize;
            let hidden = (1..=HIDDEN_REACH).any(|k| {
                let b = beyond(k);
                b >= 0 && b < len as isize && front.d[at(t, b as usize)] > 0.5
            });
            if !cut && !hidden {
                seen.push((t as f32, c as f32));
            }
        }
        let extreme = extreme?;
        let enough = seen.len() as f32 >= SIDE_SEEN * spanned as f32;
        let slope = if upright { UPRIGHT_SLOPE } else { LEVEL_SLOPE };
        Some(enough.then(|| side(&seen, out, slope, tol)).flatten().unwrap_or(Line { a: 0.0, b: extreme }))
    };
    Some(Quad { left: one(true, -1.0)?, right: one(true, 1.0)?, top: one(false, -1.0)?, bottom: one(false, 1.0)? })
}

/// The opening filled out to its rectangle, minus what stands in front. If the visible part covers too little
/// of the rectangle the shape is not a rectangle (or is two windows run together) and is returned as it was.
pub fn fill(lab: &[u32], label: u32, quad: &Quad, front: &Plane) -> Vec<usize> {
    let (w, h) = (front.w, front.h);
    let inside: Vec<usize> = (0..w * h).filter(|&i| front.d[i] <= 0.5 && quad.contains((i % w) as f32, (i / w) as f32)).collect();
    let region = (0..w * h).filter(|&i| lab[i] == label).count();
    let covered = inside.iter().filter(|&&i| lab[i] == label).count();
    if (covered as f32) < LEAST_COVERED * inside.len() as f32 || (covered as f32) < 0.8 * region as f32 {
        return (0..w * h).filter(|&i| lab[i] == label).collect();
    }
    inside
}

/// Frame bars of one rectangle, marked into `out`. The rectangle is unrolled to an upright grid; a bar is a line
/// of that grid dark against both sides over most of the width (level bars) or of one tier (upright bars); the
/// outer frame and sill are lines along the border that the room lights rather than the sky.
/// `lit` is the brightness a frame never reaches.
pub fn bars(z: &Plane, quad: &Quad, front: &Plane, lit: f32, out: &mut Plane) {
    let (w, h) = (z.w, z.h);
    let [tl, tr, br, bl] = quad.corners();
    let dist = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let nu = (dist(tl, tr).max(dist(bl, br)) * 1.2).ceil() as usize;
    let nv = (dist(tl, bl).max(dist(tr, br)) * 1.2).ceil() as usize;
    if nu < 8 || nv < 8 || nu > 4 * w || nv > 4 * h {
        return;
    }
    let mix = |a: (f32, f32), b: (f32, f32), t: f32| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    let pixel = |u: usize, v: usize| -> Option<usize> {
        let s = u as f32 / (nu - 1) as f32;
        let p = mix(mix(tl, tr, s), mix(bl, br, s), v as f32 / (nv - 1) as f32);
        let (x, y) = (p.0.round(), p.1.round());
        (x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32).then(|| y as usize * w + x as usize)
    };
    let seen: Vec<bool> = (0..nu * nv).map(|i| pixel(i % nu, i / nu).is_some_and(|p| front.d[p] <= 0.5)).collect();
    let flat = Plane::from_vec(nu, nv, (0..nu * nv).map(|i| pixel(i % nu, i / nu).map_or(lit, |p| z.d[p])).collect());
    let size = ((w as f32 * BAR_WIDTH) as usize) | 1;
    // dark against both sides, across the given direction
    let dark = |e: Elem| erode(&dilate(&flat, &e), &e).zip(&flat, |closed, v| (closed - v > BAR_STEP && v < lit) as u8 as f32);
    // the corners are never exact, so a bar may run a few pixels askew to the unrolled grid
    let askew = ((w as f32 * ASKEW) as usize) | 1;
    let level = dilate(&dark(Elem::rect(1, size)), &Elem::rect(1, askew));
    let upright = dilate(&dark(Elem::rect(size, 1)), &Elem::rect(askew, 1));
    let share = |cells: &mut dyn Iterator<Item = usize>, hit: &dyn Fn(usize) -> bool| -> (f32, f32) {
        let (mut all, mut open, mut yes) = (0, 0, 0);
        for i in cells {
            all += 1;
            if seen[i] {
                open += 1;
                yes += hit(i) as usize;
            }
        }
        (yes as f32 / open.max(1) as f32, open as f32 / all.max(1) as f32)
    };
    let passes = |(yes, open): (f32, f32), span: f32| open >= LINE_SEEN && yes >= span;
    let mut mark = vec![false; nu * nv];
    // a level bar may run at a slope to the grid: the top or bottom of the rectangle is often a guess, made
    // where a bed or curtain cut the window off
    let steepest = (nv as f32 * LEVEL_SKEW) as isize;
    let step = (w as f32 * ASKEW).max(1.0) as usize;
    let mut transom = vec![false; nv];
    for v in 0..nv {
        for rise in (-steepest..=steepest).step_by(step) {
            let row = |u: usize| v as isize + rise * u as isize / nu as isize;
            let cells = || (0..nu).filter(|&u| row(u) >= 0 && row(u) < nv as isize).map(|u| row(u) as usize * nu + u);
            if passes(share(&mut cells(), &|i| level.d[i] > 0.5), TRANSOM_SPAN) {
                cells().for_each(|i| mark[i] = true);
                let middle = v as isize + rise / 2;
                if middle >= 0 && middle < nv as isize {
                    transom[middle as usize] = true;
                }
            }
        }
    }
    let mut v0 = 0;
    while v0 < nv {
        if transom[v0] {
            v0 += 1;
            continue;
        }
        let v1 = (v0..nv).find(|&v| transom[v]).unwrap_or(nv);
        if v1 - v0 > size {
            for u in 0..nu {
                if passes(share(&mut (v0..v1).map(|v| v * nu + u), &|i| upright.d[i] > 0.5), MULLION_SPAN) {
                    (v0..v1).for_each(|v| mark[v * nu + u] = true);
                }
            }
        }
        v0 = v1;
    }
    // outer frame and sill: from each side inwards while the line stays room-lit
    let dim = |i: usize| flat.d[i] < lit;
    let deep = (w as f32 * BAR_WIDTH) as usize;
    for k in 0..deep.min(nv / 4) {
        for v in [k, nv - 1 - k] {
            if passes(share(&mut (0..nu).map(|u| v * nu + u), &dim), RIM_SPAN) {
                mark[v * nu..(v + 1) * nu].fill(true);
            }
        }
    }
    for k in 0..deep.min(nu / 4) {
        for u in [k, nu - 1 - k] {
            if passes(share(&mut (0..nv).map(|v| v * nu + u), &dim), RIM_SPAN) {
                (0..nv).for_each(|v| mark[v * nu + u] = true);
            }
        }
    }
    for i in (0..nu * nv).filter(|&i| mark[i] && flat.d[i] < lit) {
        if let Some(p) = pixel(i % nu, i / nu) {
            out.d[p] = 1.0;
        }
    }
}

/// The brightness a frame of this opening stays under: against a very bright view even a glared frame is well
/// below the glass.
pub fn frame_lit(z: &Plane, pixels: &[usize], lit: f32, under_glass: f32) -> f32 {
    if pixels.is_empty() {
        return lit;
    }
    lit.max(median(&pixels.iter().map(|&i| z.d[i]).collect::<Vec<_>>()) - under_glass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img::components;

    const W: usize = 600;
    const H: usize = 400;

    /// A window in perspective: corners (100,60) (500,100) (490,340) (110,330).
    fn truth(x: f32, y: f32) -> bool {
        let top = 60.0 + (x - 100.0) * 0.1;
        let bottom = 330.0 + (x - 110.0) * 10.0 / 380.0;
        let left = 100.0 + (y - 60.0) * 10.0 / 270.0;
        let right = 500.0 - (y - 100.0) * 10.0 / 240.0;
        x >= left && x <= right && y >= top && y <= bottom
    }

    fn plane(f: impl Fn(f32, f32) -> bool + Sync) -> Plane {
        Plane::from_fn(W, H, |x, y| f(x as f32, y as f32) as u8 as f32)
    }

    #[test]
    fn corners_are_found_behind_a_curtain_and_a_lamp() {
        let curtain = |x: f32, _: f32| (70.0..170.0).contains(&x);
        let lamp = |x: f32, y: f32| (x - 330.0).hypot(y - 100.0) < 40.0;
        let front = plane(|x, y| curtain(x, y) || lamp(x, y));
        // the seed also misses a blown patch at the top right
        let seed = plane(|x, y| truth(x, y) && !curtain(x, y) && !lamp(x, y) && !(x > 420.0 && y < 130.0));
        let (lab, _) = components(&seed);
        let quad = fit(&lab, 1, &front).unwrap();
        let c = quad.corners();
        for (got, want) in [(c[1], (500.0, 100.0)), (c[2], (490.0, 340.0))] {
            assert!((got.0 - want.0).hypot(got.1 - want.1) < 6.0, "{got:?} {want:?}");
        }
        let filled = fill(&lab, 1, &quad, &front);
        let want = (0..W * H).filter(|&i| truth((i % W) as f32, (i / W) as f32) && front.d[i] <= 0.5).count();
        assert!((filled.len() as f32 / want as f32 - 1.0).abs() < 0.04, "{} {want}", filled.len());
    }

    #[test]
    fn a_shape_that_is_no_rectangle_is_left_alone() {
        let seed = plane(|x, y| (x > 100.0 && x < 160.0 && y > 50.0 && y < 350.0) || (x > 100.0 && x < 500.0 && y > 300.0 && y < 350.0));
        let none = Plane::new(W, H, 0.0);
        let (lab, st) = components(&seed);
        let quad = fit(&lab, 1, &none).unwrap();
        assert_eq!(fill(&lab, 1, &quad, &none).len(), st[1].area);
    }

    #[test]
    fn full_bars_are_frame_and_dark_things_in_the_view_are_not() {
        let glass = |x: f32, y: f32| x >= 100.0 && x <= 500.0 && y >= 60.0 && y <= 340.0;
        let transom = |_: f32, y: f32| (150.0..160.0).contains(&y);
        let mullion = |x: f32, y: f32| (300.0..310.0).contains(&x) && y > 150.0;
        let building = |x: f32, y: f32| (180.0..188.0).contains(&x) && (220.0..290.0).contains(&y);
        let z = Plane::from_fn(W, H, |x, y| {
            let (x, y) = (x as f32, y as f32);
            if glass(x, y) && !transom(x, y) && !mullion(x, y) && !building(x, y) {
                2.0
            } else {
                -0.3
            }
        });
        let none = Plane::new(W, H, 0.0);
        let (lab, _) = components(&plane(glass));
        let quad = fit(&lab, 1, &none).unwrap();
        let mut out = Plane::new(W, H, 0.0);
        bars(&z, &quad, &none, 0.8, &mut out);
        let at = |x: usize, y: usize| out.d[y * W + x];
        assert_eq!((at(200, 155), at(305, 250), at(184, 250), at(250, 250)), (1.0, 1.0, 0.0, 0.0));
    }
}
