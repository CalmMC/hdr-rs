//! Thin blue fringes (along shower frames, sink rims, door edges): a line of blue only a few pixels wide, with no blue
//! on either side of it, is the lens or a glossy edge, not the colour of anything.

use crate::color;
use crate::img::{self, Plane, Rgb};

/// The layer's name in the PSD.
pub const LAYER: &str = "blue fringes";

/// Smallest or largest value within `r` pixels, rows then columns.
fn spread(p: &Plane, r: usize, pick: fn(f32, f32) -> f32) -> Plane {
    let across = Plane::from_fn(p.w, p.h, |x, y| (x.saturating_sub(r)..(x + r + 1).min(p.w)).fold(p.d[y * p.w + x], |v, i| pick(v, p.d[y * p.w + i])));
    Plane::from_fn(p.w, p.h, |x, y| (y.saturating_sub(r)..(y + r + 1).min(p.h)).fold(across.d[y * p.w + x], |v, j| pick(v, across.d[j * p.w + x])))
}

/// The picture without its fringes and the mask of where they were; `glass` is left alone. Nothing if there are none.
pub fn find(picture: &Rgb, glass: &Plane) -> Option<(Rgb, Plane)> {
    let lab = color::to_lab(picture);
    let [l, a, b] = &lab;
    let glass = if (glass.w, glass.h) == (l.w, l.h) { glass.clone() } else { img::resize_linear(glass, l.w, l.h) };
    let r = (l.w / 360).max(2); // lines up to about half a percent of the width
    let blue = b.map(|v| (-v).max(0.0));
    // what is left of the blue once everything narrower than the window is taken away
    let broad = spread(&spread(&blue, r, f32::min), r, f32::max);
    // the thinning tip of something larger and blue (a curtain in a mirror) is not a fringe
    let nearby = spread(&broad, 6 * r, f32::max);
    let step = |v: f32| v.clamp(0.0, 1.0);
    let mask = Plane::from_fn(l.w, l.h, |x, y| {
        let i = y * l.w + x;
        let thin = step((blue.d[i] - broad.d[i] - 8.0) / 8.0);
        thin * step((16.0 - nearby.d[i]) / 8.0) * step((48.0 - a.d[i].abs()) / 8.0) * (1.0 - glass.d[i])
    });
    if !mask.d.iter().any(|&v| v > 0.3) {
        return None;
    }
    let new_b = b.zip(&broad, |v, k| if v < -k { -k } else { v });
    let new_a = a.zip(&mask, |v, m| v * (1.0 - 0.7 * m));
    Some((color::from_lab(&[l.clone(), new_a, new_b]), mask))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thin_blue_line_goes_and_a_blue_cloth_stays() {
        let blue = |x: usize| (100..104).contains(&x) || x >= 600;
        let picture: Rgb = std::array::from_fn(|c| Plane::from_fn(1080, 60, |x, _| if blue(x) { [0.2, 0.3, 0.7][c] } else { 0.7 }));
        let (out, mask) = find(&picture, &Plane::new(1080, 60, 0.0)).expect("no fringe found");
        assert!(mask.d[30 * 1080 + 101] > 0.9 && mask.d[30 * 1080 + 800] == 0.0);
        assert!((out[2].d[30 * 1080 + 101] - out[0].d[30 * 1080 + 101]).abs() < 0.08);
    }
}
