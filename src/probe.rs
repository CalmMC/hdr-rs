//! Reports what was done to chosen spots of a photo (`--probe x,y`, pixels of the picture being written). It only
//! reads, so photos come out the same with it or without it.

use crate::color::to_lab;
use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::sync::Mutex;

static SPOTS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// The spots written as `x,y` or `x,y;x,y`.
pub fn parse(text: &str) -> Result<Vec<(usize, usize)>> {
    text.split(';')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let (x, y) = p.split_once(',').with_context(|| format!("probe spot {p}: write it as x,y"))?;
            Ok((x.trim().parse()?, y.trim().parse()?))
        })
        .collect()
}

pub fn set(spots: &[(usize, usize)]) {
    *SPOTS.lock().expect("probe spots") = spots.to_vec();
}

pub fn spots() -> Vec<(usize, usize)> {
    SPOTS.lock().expect("probe spots").clone()
}

/// Lightness and the two colour axes (red-green, yellow-blue) of one pixel.
pub fn lab(picture: &Rgb, i: usize) -> [f32; 3] {
    let one: Rgb = std::array::from_fn(|c| Plane::new(1, 1, picture[c].d[i]));
    to_lab(&one).map(|p| p.d[0])
}

pub fn show(v: [f32; 3]) -> String {
    format!("L {:.0} a {:.0} b {:.0}", v[0], v[1], v[2])
}

/// The colour each spot ended with.
pub fn result(picture: &Rgb) {
    let (w, h) = (picture[0].w, picture[0].h);
    for (x, y) in spots() {
        let said = if x < w && y < h { show(lab(picture, y * w + x)) } else { format!("outside the {w}x{h} picture") };
        println!("probe {} {x},{y} written: {said}", crate::prof::current());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_are_read() {
        assert_eq!(parse("3,4; 10,20").unwrap(), vec![(3, 4), (10, 20)]);
        assert!(parse("3").is_err());
    }
}
