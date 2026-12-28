//! The mask brush and the spot heal tool. Strokes are kept in shares of the picture, so the small preview and the
//! full photo come out alike.

use crate::img::{Plane, Rgb};

/// What a brush of radius `r` (a share of the width) covers along a path, 0 to 1; `feather` (0 to 1) is the share of
/// the radius over which it fades.
pub fn coverage(w: usize, h: usize, points: &[[f32; 2]], r: f32, feather: f32) -> Plane {
    let mut out = Plane::new(w, h, 0.0);
    let r = (r * w as f32).max(1.0);
    let soft = (feather.clamp(0.0, 1.0) * r).max(1.0);
    let at = |p: [f32; 2]| (p[0] * w as f32, p[1] * h as f32);
    for i in 0..points.len().max(1) {
        let Some(&first) = points.get(i) else { break };
        let (ax, ay) = at(first);
        let (bx, by) = at(points.get(i + 1).copied().unwrap_or(first));
        let (x0, x1) = (((ax.min(bx) - r).max(0.0)) as usize, ((ax.max(bx) + r + 1.0).max(0.0) as usize).min(w));
        let (y0, y1) = (((ay.min(by) - r).max(0.0)) as usize, ((ay.max(by) + r + 1.0).max(0.0) as usize).min(h));
        let (vx, vy) = (bx - ax, by - ay);
        let long = vx * vx + vy * vy;
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f32 + 0.5 - ax, y as f32 + 0.5 - ay);
                let t = if long > 0.0 { ((px * vx + py * vy) / long).clamp(0.0, 1.0) } else { 0.0 };
                let d = (px - t * vx).hypot(py - t * vy);
                let c = ((r - d) / soft).clamp(0.0, 1.0);
                let c = c * c * (3.0 - 2.0 * c);
                let v = &mut out.d[y * w + x];
                *v = v.max(c);
            }
        }
    }
    out
}

/// One pass of the brush.
pub struct Stroke {
    pub points: Vec<[f32; 2]>,
    pub r: f32,
    pub feather: f32,
    pub flow: f32,
    pub erase: bool,
    /// keep to pixels of the colour under the brush's path
    pub auto: bool,
}

impl Stroke {
    pub fn from_json(j: &serde_json::Value) -> Option<Stroke> {
        let number = |k: &str, or: f32| j[k].as_f64().map(|v| v as f32).filter(|v| v.is_finite()).unwrap_or(or);
        let points = points(&j["points"]);
        (!points.is_empty()).then(|| Stroke {
            points,
            r: number("r", 0.02).clamp(0.001, 0.3),
            feather: number("feather", 0.5).clamp(0.0, 1.0),
            flow: number("flow", 1.0).clamp(0.05, 1.0),
            erase: j["erase"].as_bool().unwrap_or(false),
            auto: j["auto"].as_bool().unwrap_or(false),
        })
    }

    /// Paint this stroke on a mask; `picture` (of the mask's size) is what `auto` looks at.
    pub fn paint(&self, mask: &mut Plane, picture: Option<&Rgb>) {
        let (w, h) = (mask.w, mask.h);
        let cover = coverage(w, h, &self.points, self.r, self.feather);
        let lab = |i: usize, p: &Rgb| crate::color::rgb_to_lab(p[0].d[i], p[1].d[i], p[2].d[i]);
        let picture = picture.filter(|p| self.auto && (p[0].w, p[0].h) == (w, h));
        let seen: Vec<[f32; 3]> = picture.map_or_else(Vec::new, |p| {
            let step = (self.points.len() / 24).max(1);
            self.points
                .iter()
                .step_by(step)
                .map(|q| lab(((q[1] * h as f32) as usize).min(h - 1) * w + ((q[0] * w as f32) as usize).min(w - 1), p))
                .collect()
        });
        for i in 0..w * h {
            let mut c = cover.d[i] * self.flow;
            if c <= 0.0 {
                continue;
            }
            if let Some(p) = picture {
                let here = lab(i, p);
                // lightness counts for less, so shade on the same surface is taken too
                let off = seen.iter().map(|s| ((here[0] - s[0]) * 0.5).hypot(here[1] - s[1]).hypot(here[2] - s[2])).fold(f32::MAX, f32::min);
                c *= 1.0 - ((off - 7.0) / 7.0).clamp(0.0, 1.0);
            }
            let v = &mut mask.d[i];
            *v = if self.erase { *v * (1.0 - c) } else { *v + c * (1.0 - *v) };
        }
    }
}

fn points(j: &serde_json::Value) -> Vec<[f32; 2]> {
    j.as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| Some([p[0].as_f64()? as f32, p[1].as_f64()? as f32]))
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .map(|p| p.map(|v| v.clamp(0.0, 1.0)))
        .take(4000)
        .collect()
}

/// A healed or cloned spot: the painted path, and how far off (in shares) what covers it is taken from.
#[derive(Clone, PartialEq, Debug)]
pub struct Spot {
    pub points: Vec<[f32; 2]>,
    pub r: f32,
    pub from: [f32; 2],
    /// match the colour and light around the spot; otherwise a plain copy
    pub heal: bool,
    pub feather: f32,
    pub opacity: f32,
}

impl Spot {
    pub fn from_json(j: &serde_json::Value) -> Option<Spot> {
        let number = |v: &serde_json::Value, or: f32| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite()).unwrap_or(or);
        let points = points(&j["points"]);
        (!points.is_empty()).then(|| Spot {
            points,
            r: number(&j["r"], 0.02).clamp(0.001, 0.2),
            from: [number(&j["from"][0], 0.05).clamp(-1.0, 1.0), number(&j["from"][1], 0.0).clamp(-1.0, 1.0)],
            heal: j["heal"].as_bool().unwrap_or(true),
            feather: number(&j["feather"], 0.4).clamp(0.0, 1.0),
            opacity: number(&j["opacity"], 1.0).clamp(0.0, 1.0),
        })
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({ "points": self.points, "r": self.r, "from": self.from, "heal": self.heal, "feather": self.feather, "opacity": self.opacity })
    }
}

/// The box of what is covered, or nothing.
fn bounds(cover: &Plane) -> Option<[usize; 4]> {
    let (w, h) = (cover.w, cover.h);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, &v) in cover.d.iter().enumerate() {
        if v > 0.001 {
            (x0, y0, x1, y1) = (x0.min(i % w), y0.min(i / w), x1.max(i % w + 1), y1.max(i / w + 1));
        }
    }
    (x1 > x0).then_some([x0, y0, x1, y1])
}

/// Where to take a spot's cover from: the nearby place whose surroundings look most like the spot's.
pub fn choose_source(picture: &Rgb, spot: &Spot) -> [f32; 2] {
    let (w, h) = (picture[0].w, picture[0].h);
    let hole = coverage(w, h, &spot.points, spot.r, spot.feather);
    let around = coverage(w, h, &spot.points, spot.r * 1.7, 0.0);
    let fallback = [(2.5 * spot.r).min(0.5), 0.0];
    let Some([x0, y0, x1, y1]) = bounds(&hole) else { return fallback };
    let inside: Vec<(isize, isize)> = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).filter(|&(x, y)| hole.d[y * w + x] > 0.001).map(|(x, y)| (x as isize, y as isize)).collect();
    let rim: Vec<usize> = (0..w * h).filter(|&i| around.d[i] > 0.5 && hole.d[i] <= 0.001).collect();
    let rim: Vec<usize> = rim.iter().copied().step_by((rim.len() / 500).max(1)).collect();
    let inside: Vec<(isize, isize)> = inside.iter().copied().step_by((inside.len() / 1500).max(1)).collect();
    let size = (spot.r * w as f32).max(((x1 - x0).min(y1 - y0)) as f32 / 2.0);
    let fits = |x: isize, y: isize| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h;
    let mut best: Option<(f32, [f32; 2])> = None;
    for far in [2.2f32, 3.0, 4.2, 6.0, 9.0] {
        for turn in 0..24 {
            let (s, c) = (turn as f32 * std::f32::consts::TAU / 24.0).sin_cos();
            let (dx, dy) = ((far * size * c).round() as isize, (far * size * s).round() as isize);
            if !inside.iter().all(|&(x, y)| fits(x + dx, y + dy) && hole.d[(y + dy) as usize * w + (x + dx) as usize] <= 0.001) {
                continue;
            }
            let pairs: Vec<(usize, usize)> = rim
                .iter()
                .filter_map(|&i| {
                    let (x, y) = ((i % w) as isize + dx, (i / w) as isize + dy);
                    fits(x, y).then(|| (i, y as usize * w + x as usize))
                })
                .collect();
            if pairs.len() * 2 < rim.len() {
                continue;
            }
            let n = pairs.len() as f32;
            let mut score = 0.0;
            for p in picture {
                // a difference in light alone is healed away; a difference in pattern is not
                let mean = pairs.iter().map(|&(a, b)| p.d[a] - p.d[b]).sum::<f32>() / n;
                score += pairs.iter().map(|&(a, b)| (p.d[a] - p.d[b] - mean).powi(2)).sum::<f32>() / n + 0.3 * mean * mean;
            }
            score *= 1.0 + 0.04 * far;
            score += 2e-6 * far;
            if best.is_none_or(|b| score < b.0) {
                best = Some((score, [dx as f32 / w as f32, dy as f32 / h as f32]));
            }
        }
    }
    best.map_or(fallback, |b| b.1)
}

/// The difference between the picture and what is brought in, known around the hole and spread smoothly across it.
/// Solved on a grid of cells of `step` pixels.
fn membrane(diff: &[Option<f32>], w: usize, h: usize) -> Vec<f32> {
    let known: Vec<f32> = diff.iter().flatten().copied().collect();
    let start = known.iter().sum::<f32>() / known.len().max(1) as f32;
    let mut out: Vec<f32> = diff.iter().map(|d| d.unwrap_or(start)).collect();
    for _ in 0..(w.max(h) * 3).max(20) {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if diff[i].is_some() {
                    continue;
                }
                let (mut sum, mut n) = (0.0, 0.0);
                for (ok, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < w, i + 1), (y > 0, i.wrapping_sub(w)), (y + 1 < h, i + w)] {
                    if ok {
                        sum += out[j];
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    out[i] += 1.8 * (sum / n - out[i]);
                }
            }
        }
    }
    out
}

/// Lay the spots on the picture, one after another, so a later one may draw on an earlier one.
pub fn apply(picture: &mut Rgb, spots: &[Spot]) {
    let (w, h) = (picture[0].w, picture[0].h);
    for spot in spots {
        let cover = coverage(w, h, &spot.points, spot.r, spot.feather);
        let Some([x0, y0, x1, y1]) = bounds(&cover) else { continue };
        let (x0, y0, x1, y1) = (x0.saturating_sub(2), y0.saturating_sub(2), (x1 + 2).min(w), (y1 + 2).min(h));
        let (dx, dy) = ((spot.from[0] * w as f32).round() as isize, (spot.from[1] * h as f32).round() as isize);
        let source = |x: usize, y: usize| (y as isize + dy).clamp(0, h as isize - 1) as usize * w + (x as isize + dx).clamp(0, w as isize - 1) as usize;
        let step = ((x1 - x0).max(y1 - y0)).div_ceil(160).max(1);
        let (gw, gh) = ((x1 - x0).div_ceil(step), (y1 - y0).div_ceil(step));
        for plane in picture.iter_mut() {
            let seam: Vec<f32> = if spot.heal {
                let diff: Vec<Option<f32>> = (0..gw * gh)
                    .map(|g| {
                        let (cx, cy) = (x0 + g % gw * step, y0 + g / gw * step);
                        let (mut sum, mut n) = (0.0, 0.0);
                        for y in cy..(cy + step).min(y1) {
                            for x in cx..(cx + step).min(x1) {
                                if cover.d[y * w + x] <= 0.001 {
                                    sum += plane.d[y * w + x] - plane.d[source(x, y)];
                                    n += 1.0;
                                }
                            }
                        }
                        (n > 0.0).then(|| sum / n)
                    })
                    .collect();
                membrane(&diff, gw, gh)
            } else {
                vec![0.0; gw * gh]
            };
            // read everything before writing, as the source may overlap the spot's surroundings
            let mut new = Vec::new();
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * w + x;
                    let c = cover.d[i] * spot.opacity;
                    if c <= 0.001 {
                        continue;
                    }
                    let fx = (((x - x0) as f32 + 0.5) / step as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
                    let fy = (((y - y0) as f32 + 0.5) / step as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
                    let (ix, iy) = (fx as usize, fy as usize);
                    let (jx, jy) = ((ix + 1).min(gw - 1), (iy + 1).min(gh - 1));
                    let (tx, ty) = (fx - ix as f32, fy - iy as f32);
                    let off = (seam[iy * gw + ix] * (1.0 - tx) + seam[iy * gw + jx] * tx) * (1.0 - ty) + (seam[jy * gw + ix] * (1.0 - tx) + seam[jy * gw + jx] * tx) * ty;
                    let fill = (plane.d[source(x, y)] + off).clamp(0.0, 1.0);
                    new.push((i, plane.d[i] + c * (fill - plane.d[i])));
                }
            }
            for (i, v) in new {
                plane.d[i] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dot_on_a_slope_is_healed_away() {
        let clean = |x: usize| 0.3 + x as f32 * 0.002;
        let mut picture: Rgb = std::array::from_fn(|_| Plane::from_fn(200, 120, |x, y| if (x as isize - 100).pow(2) + (y as isize - 60).pow(2) < 25 { 0.0 } else { clean(x) }));
        let mut spot = Spot { points: vec![[0.5, 0.5]], r: 0.05, from: [0.0, 0.0], heal: true, feather: 0.2, opacity: 1.0 };
        spot.from = choose_source(&picture, &spot);
        apply(&mut picture, &[spot]);
        assert!((picture[0].d[60 * 200 + 100] - clean(100)).abs() < 0.02, "left {}", picture[0].d[60 * 200 + 100]);
    }

    #[test]
    fn a_stroke_paints_and_erases() {
        let mut mask = Plane::new(100, 50, 0.0);
        let mut stroke = Stroke { points: vec![[0.2, 0.5], [0.8, 0.5]], r: 0.05, feather: 0.0, flow: 1.0, erase: false, auto: false };
        stroke.paint(&mut mask, None);
        assert!(mask.d[25 * 100 + 50] > 0.99 && mask.d[5 * 100 + 50] == 0.0);
        stroke.erase = true;
        stroke.paint(&mut mask, None);
        assert!(mask.d[25 * 100 + 50] < 0.01);
    }
}
