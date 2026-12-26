//! Colour conversions (sRGB curve, luminance, CIE Lab as OpenCV computes it for float images).

use crate::img::{Plane, Rgb};
use rayon::prelude::*;
use std::sync::LazyLock;

// Both sRGB curves are read from tables with straight lines between the entries: a power per pixel and channel was
// most of the time of a colour conversion, and the tables are within a millionth of the formulas.
const STEPS: usize = 1 << 14;

fn table(f: impl Fn(f32) -> f32) -> Vec<f32> {
    (0..=STEPS + 1).map(|i| f(i as f32 / STEPS as f32)).collect()
}
static ENCODE: LazyLock<Vec<f32>> = LazyLock::new(|| table(|v| 1.055 * v.powf(1.0 / 2.4) - 0.055));
static DECODE: LazyLock<Vec<f32>> = LazyLock::new(|| table(|v| ((v + 0.055) / 1.055).powf(2.4)));

#[inline]
fn look(t: &[f32], v: f32) -> f32 {
    let x = v * STEPS as f32;
    let i = (x as usize).min(STEPS);
    t[i] + (x - i as f32) * (t[i + 1] - t[i])
}

#[inline]
pub fn encode(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { 12.92 * v } else { look(&ENCODE, v) }
}
#[inline]
pub fn decode(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else if v <= 1.0 {
        look(&DECODE, v)
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Cube root of a positive number: a first guess from the number's own bits, then two Halley steps.
#[inline]
fn cube_root(t: f32) -> f32 {
    let mut y = f32::from_bits(t.to_bits() / 3 + 0x2a51_4067);
    for _ in 0..2 {
        let c = y * y * y;
        y *= (c + 2.0 * t) / (2.0 * c + t);
    }
    y
}
#[inline]
pub fn lum(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}
pub fn lum_plane(c: &Rgb) -> Plane {
    let [r, g, b] = c;
    Plane { w: r.w, h: r.h, d: (0..r.d.len()).into_par_iter().map(|i| lum(r.d[i], g.d[i], b.d[i])).collect() }
}

const XN: f32 = 0.950456;
const ZN: f32 = 1.088754;

#[inline]
fn f_lab(t: f32) -> f32 {
    if t > 0.008856 { cube_root(t) } else { 7.787 * t + 16.0 / 116.0 }
}

#[inline]
pub fn rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let (r, g, b) = (decode(r.clamp(0.0, 1.0)), decode(g.clamp(0.0, 1.0)), decode(b.clamp(0.0, 1.0)));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / XN;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / ZN;
    let (fx, fy, fz) = (f_lab(x), f_lab(y), f_lab(z));
    let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub fn lab_to_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let (y, fy) = if l <= 7.999625 {
        let y = l / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f32| if f <= 6.0 / 29.0 { (f - 16.0 / 116.0) / 7.787 } else { f * f * f };
    let x = inv(fy + a / 500.0) * XN;
    let z = inv(fy - b / 200.0) * ZN;
    [
        encode(3.240479 * x - 1.53715 * y - 0.498535 * z),
        encode(-0.969256 * x + 1.875991 * y + 0.041556 * z),
        encode(0.055648 * x - 0.204043 * y + 1.057311 * z),
    ]
}

fn convert(src: &[Plane; 3], f: impl Fn(f32, f32, f32) -> [f32; 3] + Sync) -> [Plane; 3] {
    let (w, h) = (src[0].w, src[0].h);
    let n = w * h;
    let (mut a, mut b, mut c) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    a.par_iter_mut().zip(b.par_iter_mut()).zip(c.par_iter_mut()).enumerate().for_each(|(i, ((a, b), c))| {
        [*a, *b, *c] = f(src[0].d[i], src[1].d[i], src[2].d[i]);
    });
    [Plane { w, h, d: a }, Plane { w, h, d: b }, Plane { w, h, d: c }]
}

pub fn to_lab(rgb: &Rgb) -> [Plane; 3] {
    convert(rgb, rgb_to_lab)
}
pub fn from_lab(lab: &[Plane; 3]) -> Rgb {
    convert(lab, lab_to_rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_curves_match_the_formulas() {
        for i in 0..=1_000_000 {
            let v = i as f32 / 1_000_000.0;
            let up = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            let down = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
            assert!((encode(v) - up).abs() < 3e-6, "encode {v}: {} for {up}", encode(v));
            assert!((decode(v) - down).abs() < 3e-6, "decode {v}: {} for {down}", decode(v));
            let t = 0.008856 + v * 1.2;
            assert!((cube_root(t) - t.cbrt()).abs() < 1e-6, "cube root {t}");
        }
    }
}
