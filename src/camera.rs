//! The camera's own reflection: a camera on its tripod seen in a mirror is found and painted over.
//!
//! What makes it recognisable in any photo: the reflected camera sits at the camera's own height, so its top is just
//! above the middle of the frame; under it, thin dark legs spread to both sides. Nothing else is assumed.

use crate::img::{self, Plane, Rgb};

/// The layer's name in the PSD.
pub const LAYER: &str = "camera removed";

const LOOK: usize = 1080; // width it is searched at, whatever the photo's size
const AROUND: usize = 30; // half the window that says how bright the surroundings are
const GROW: usize = 6; // the mask reaches this far past the dark pixels: edges, knobs, soft shadow

/// Largest (or smallest) value within `r` pixels, rows then columns.
fn spread(d: &[f32], w: usize, h: usize, r: usize, pick: fn(f32, f32) -> f32) -> Vec<f32> {
    let line = |src: &[f32], out: &mut [f32], n: usize, at: &dyn Fn(usize) -> usize| {
        for i in 0..n {
            let mut v = src[at(i)];
            for j in i.saturating_sub(r)..(i + r + 1).min(n) {
                v = pick(v, src[at(j)]);
            }
            out[at(i)] = v;
        }
    };
    let (mut across, mut down) = (vec![0.0; w * h], vec![0.0; w * h]);
    for y in 0..h {
        line(d, &mut across, w, &|x| y * w + x);
    }
    for x in 0..w {
        line(&across, &mut down, h, &|y| y * w + x);
    }
    down
}

/// The connected groups of set pixels.
fn groups(set: &[bool], w: usize, h: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; w * h];
    let mut all = Vec::new();
    for start in 0..w * h {
        if !set[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut group = vec![start];
        let mut next = 0;
        while next < group.len() {
            let (x, y) = (group[next] % w, group[next] / w);
            next += 1;
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    let i = ny * w + nx;
                    if set[i] && !seen[i] {
                        seen[i] = true;
                        group.push(i);
                    }
                }
            }
        }
        all.push(group);
    }
    all
}

/// Whether a dark group has the shape of a camera on a tripod.
fn tripod(group: &[usize], w: usize, h: usize) -> bool {
    let (mut x0, mut x1, mut y0, mut y1) = (w, 0, h, 0);
    for &i in group {
        (x0, x1, y0, y1) = (x0.min(i % w), x1.max(i % w + 1), y0.min(i / w), y1.max(i / w + 1));
    }
    let (gw, gh) = (x1 - x0, y1 - y0);
    let top = y0 as f32 / h as f32;
    if !(0.43..0.53).contains(&top) || (y1 as f32) < 0.62 * h as f32 {
        return false;
    }
    if gw <= w / 43 || gw >= w / 5 || gh * 5 <= gw * 6 || group.len() * 100 >= gw * gh * 55 {
        return false;
    }
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); gh];
    for &i in group {
        rows[i / w - y0].push(i % w - x0);
    }
    rows.iter_mut().for_each(|r| r.sort_unstable());
    let span = |r: &Vec<usize>| r.last().map_or(0, |l| l - r[0] + 1);
    let at = |v: &mut Vec<usize>, share: f32| {
        v.sort_unstable();
        v[((v.len() - 1) as f32 * share) as usize]
    };
    let head = rows[..gh / 3].iter().map(Vec::len).max().unwrap_or(0);
    let low = &rows[gh / 2..];
    let split = low.iter().filter(|r| r.windows(2).any(|p| p[1] - p[0] > 2)).count() as f32 / low.len() as f32;
    let wide = at(&mut rows[gh * 7 / 10..].iter().map(span).collect(), 0.8);
    let neck = at(&mut rows[gh * 3 / 10..gh * 55 / 100].iter().map(span).collect(), 0.2);
    let mut fill: Vec<f32> = low.iter().map(|r| r.len() as f32 / span(r).max(1) as f32).collect();
    fill.sort_by(f32::total_cmp);
    let mut upper: Vec<usize> = rows[..gh / 3].iter().flatten().copied().collect();
    let middle = at(&mut upper, 0.5);
    let feet = &rows[gh * 65 / 100..];
    let both = feet.iter().filter(|r| r.first().is_some_and(|&a| a + 4 < middle) && r.last().is_some_and(|&b| b > middle + 4)).count();
    head > w / 60 && split > 0.5 && wide as f32 > neck as f32 * 1.5 && fill[fill.len() / 2] < 0.65 && both * 2 > feet.len()
}

/// Where the camera and its tripod show, as a mask of the photo's size; nothing if they are not in it.
pub fn find(rgb: &Rgb) -> Option<Plane> {
    let (full_w, full_h) = (rgb[0].w, rgb[0].h);
    if full_w < full_h {
        return None; // the middle row is only known to be the horizon in a level, landscape frame
    }
    let (w, h) = (LOOK, (full_h * LOOK).div_ceil(full_w));
    let small: Vec<Plane> = rgb.iter().map(|p| img::resize_area(p, w, h)).collect();
    let light: Vec<f32> = (0..w * h).map(|i| (0.2126 * small[0].d[i] + 0.7152 * small[1].d[i] + 0.0722 * small[2].d[i]) * 100.0).collect();
    let around = spread(&spread(&light, w, h, AROUND, f32::max), w, h, AROUND, f32::min);
    let mut mask = vec![0.0f32; w * h];
    let mut found = false;
    for (dark, contrast) in [(28.0, 18.0), (36.0, 22.0), (44.0, 28.0)] {
        let set: Vec<bool> = (0..w * h).map(|i| light[i] < dark && around[i] - light[i] > contrast).collect();
        for group in groups(&set, w, h).into_iter().filter(|g| tripod(g, w, h)) {
            found = true;
            // the camera head is solid: fill between its outermost pixels, so grey parts of it go too
            let top = group.iter().map(|i| i / w).min().unwrap_or(0);
            let end = group.iter().map(|i| i / w).max().unwrap_or(0);
            for y in top..top + (end - top) / 3 {
                let row = group.iter().filter(|&&i| i / w == y).map(|i| i % w);
                if let (Some(a), Some(b)) = (row.clone().min(), row.max()) {
                    mask[y * w + a..=y * w + b].fill(1.0);
                }
            }
            group.iter().for_each(|&i| mask[i] = 1.0);
        }
    }
    found.then(|| {
        let mut grown = Plane { w, h, d: spread(&mask, w, h, GROW, f32::max) };
        // what cuts the legs off from below stands in front of them, and is not to be painted over
        for x in 0..w {
            let lowest = (x.saturating_sub(GROW)..(x + GROW + 1).min(w)).filter_map(|x| (0..h).rev().find(|y| mask[y * w + x] > 0.0)).max();
            if let Some(lowest) = lowest {
                (lowest + 2..h).for_each(|y| grown.d[y * w + x] = 0.0);
            }
        }
        img::resize_linear(&grown, full_w, full_h).map(|v| if v > 0.25 { 1.0 } else { 0.0 })
    })
}

/// The painted-over picture for a layer of its own, with its mask; `painted` is a mask the user changed, which wins.
/// Past the mask the layer holds a wider fill, so painting the mask further out covers more.
pub fn layer(picture: &Rgb, painted: Option<Plane>) -> Option<(Rgb, Plane)> {
    let mask = painted.or_else(|| find(picture))?;
    let near = crate::fill::over(picture, &mask);
    let margin = (mask.w / 36).max(1); // within what a PSD layer stores around its mask at draft size
    let hard = mask.d.iter().map(|&v| if v > 0.5 { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
    let wide = Plane { w: mask.w, h: mask.h, d: spread(&hard, mask.w, mask.h, margin, f32::max) };
    let mut shown = crate::fill::over(picture, &wide);
    for (to, from) in shown.iter_mut().zip(&near) {
        for i in (0..hard.len()).filter(|&i| hard[i] > 0.0) {
            to.d[i] = from.d[i];
        }
    }
    Some((shown, mask))
}

/// `under` with the layer laid on it through its mask.
pub fn lay(under: &Rgb, layer: &(Rgb, Plane)) -> Rgb {
    std::array::from_fn(|c| {
        let step = layer.0[c].zip(&under[c], |a, b| a - b).zip(&layer.1, |d, m| d * m);
        under[c].zip(&step, |u, s| u + s)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(marks: impl Fn(usize, usize) -> bool + Sync) -> Rgb {
        std::array::from_fn(|_| Plane::from_fn(1080, 720, |x, y| if marks(x, y) { 0.08 } else { 0.8 }))
    }

    #[test]
    fn a_tripod_is_found_and_a_dark_cupboard_is_not() {
        let tripod = scene(|x, y| {
            let head = (515..565).contains(&x) && (352..385).contains(&y);
            let column = (537..543).contains(&x) && (385..520).contains(&y);
            let leg = |side: i64| (420..520).contains(&y) && (x as i64 - (540 + side * (y as i64 - 420) / 3)).abs() < 3;
            head || column || leg(1) || leg(-1)
        });
        let mask = find(&tripod).expect("not found");
        assert!(mask.d[370 * 1080 + 540] == 1.0 && mask.d[100 * 1080 + 100] == 0.0);
        assert!(find(&scene(|x, y| (500..600).contains(&x) && (350..560).contains(&y))).is_none());
    }
}
