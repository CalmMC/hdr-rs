//! Paint over a masked part of a picture by carrying what is right above it downwards (mirrored back and forth), and
//! blending the seam at the top and sides away. What stands behind a tripod (walls, tiles, doors, appliance fronts)
//! mostly runs vertically, and nothing from elsewhere in the room is brought in.

use crate::img::{self, Plane, Rgb};

const WORK: usize = 1620; // wider photos are filled on a copy of this width
const RIM: usize = 3; // how far around the hole the seam is measured

fn closed(rgb: &Rgb, mask: &Plane) -> Rgb {
    let (w, h) = (mask.w, mask.h);
    let mut out = rgb.clone();
    let hole: Vec<bool> = mask.d.iter().map(|&m| m > 0.5).collect();
    let inside: Vec<(usize, usize)> = (0..w * h).filter(|&i| hole[i]).map(|i| (i % w, i / w)).collect();
    if inside.is_empty() {
        return out;
    }
    let (top, bottom) = inside.iter().fold((h, 0), |a, p| (a.0.min(p.1), a.1.max(p.1 + 1)));
    let band = ((bottom - top) / 4).min(top).max(1); // the rows above that are carried down
    let source = |x: usize, y: usize| {
        let turn = (y.saturating_sub(top)) % (2 * band);
        let up = if turn < band { turn } else { 2 * band - 1 - turn };
        let row = top.saturating_sub(1 + up);
        if hole[row * w + x] { None } else { Some(row * w + x) }
    };
    // the seam: what the copy is off by along the sides, spread smoothly over the hole (not from below, where
    // something else usually stands in front)
    let near = |x: usize, y: usize| {
        (y.saturating_sub(RIM)..(y + RIM + 1).min(h)).any(|yy| (x.saturating_sub(RIM)..(x + RIM + 1).min(w)).any(|xx| hole[yy * w + xx]))
    };
    let mut off = vec![[0.0f32; 3]; w * h];
    let mut fixed = vec![false; w * h];
    for y in top.saturating_sub(RIM)..bottom {
        for x in 0..w {
            let i = y * w + x;
            if hole[i] || !near(x, y) {
                continue;
            }
            // beside the hole the copy would be from the same height as the pixel itself would get
            let from = if y >= top { source(x, y) } else { Some(i) }; // the top seam joins by mirroring
            if let Some(from) = from {
                off[i] = std::array::from_fn(|c| (rgb[c].d[i] - rgb[c].d[from]).clamp(-0.3, 0.3));
                fixed[i] = true;
            }
        }
    }
    let wide = inside.iter().map(|p| p.0).max().unwrap_or(0) - inside.iter().map(|p| p.0).min().unwrap_or(0) + 1;
    for _ in 0..wide * 4 {
        for &(x, y) in &inside {
            let (mut sum, mut n) = ([0.0f32; 3], 0.0f32);
            for (a, b) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if a < w && b < h && (hole[b * w + a] || fixed[b * w + a]) {
                    (0..3).for_each(|c| sum[c] += off[b * w + a][c]);
                    n += 1.0;
                }
            }
            if n > 0.0 {
                let i = y * w + x;
                // over-relaxed, so wide holes settle too
                off[i] = std::array::from_fn(|c| off[i][c] + 1.8 * (sum[c] / n - off[i][c]));
            }
        }
    }
    for &(x, y) in &inside {
        let i = y * w + x;
        // a column whose own pixels above are in the hole takes its neighbour's
        let from = (0..w).find_map(|d| source(x.saturating_sub(d), y).or_else(|| source((x + d).min(w - 1), y)));
        if let Some(from) = from {
            for c in 0..3 {
                out[c].d[i] = (rgb[c].d[from] + off[i][c]).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// The picture with everything under `mask` painted over from its surroundings.
pub fn over(rgb: &Rgb, mask: &Plane) -> Rgb {
    if mask.w <= WORK {
        return closed(rgb, mask);
    }
    let (w, h) = (WORK, (mask.h * WORK).div_ceil(mask.w));
    let small: Rgb = std::array::from_fn(|c| img::resize_area(&rgb[c], w, h));
    let holes = img::resize_area(mask, w, h).map(|v| if v > 0.01 { 1.0 } else { 0.0 });
    let done = closed(&small, &holes);
    std::array::from_fn(|c| {
        let big = img::resize_cubic(&done[c], mask.w, mask.h);
        let step = big.zip(&rgb[c], |b, o| b - o).zip(mask, |d, m| if m > 0.5 { d } else { 0.0 });
        rgb[c].zip(&step, |o, s| o + s)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripes_carry_on_through_a_filled_hole() {
        let clean: Rgb = std::array::from_fn(|_| Plane::from_fn(200, 160, |x, _| if (x / 10) % 2 == 0 { 0.8 } else { 0.4 }));
        let mask = Plane::from_fn(200, 160, |x, y| if (80..120).contains(&x) && (50..110).contains(&y) { 1.0 } else { 0.0 });
        let spoiled: Rgb = std::array::from_fn(|c| clean[c].zip(&mask, |v, m| if m > 0.5 { 0.0 } else { v }));
        let filled = over(&spoiled, &mask);
        let worst = filled[0].d.iter().zip(&clean[0].d).map(|(a, b)| (a - b).abs()).sum::<f32>() / (40.0 * 60.0);
        assert!(worst < 0.02, "off by {worst}");
    }
}
