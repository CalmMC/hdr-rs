//! Enhance stage: window dehaze, noise reduction, defringe, clarity, window pull, floor reflections, cast removal,
//! colour, sharpening. Faithful port of the Python `enhance`.

use crate::color::{from_lab, to_lab};
use crate::img::*;
use crate::settings::Settings;
use rayon::prelude::*;

#[inline]
fn c01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// Keep `new` within [local min - slack, local max + slack] of `reference`.
/// Lightness units local contrast may go past what is around a place: more shows as a halo beside edges.
const HALO: f32 = 0.5;

fn halo_limit(new: &Plane, reference: &Plane, k: usize, slack: f32) -> Plane {
    let e = Elem::rect(k, k);
    let (lo, hi) = (erode(reference, &e), dilate(reference, &e));
    Plane::from_vec(new.w, new.h, (0..new.d.len()).into_par_iter().map(|i| new.d[i].max(lo.d[i] - slack).min(hi.d[i] + slack)).collect())
}

/// Returns the haze colour it worked with; `same_as` imposes one found on another picture.
fn dehaze_window(rgb: &mut Rgb, m: &Plane, s: f32, same_as: Option<[f32; 3]>) -> Option<[f32; 3]> {
    let k = crate::img::size_factor(m.w, m.h);
    if s <= 0.0 || m.max() < 0.01 {
        return None;
    }
    let (w, h) = (m.w, m.h);
    let sm: Rgb = std::array::from_fn(|c| scale_area(&rgb[c], 0.25));
    let ms = resize_area(m, sm[0].w, sm[0].h);
    if ms.count(|v| v > 0.5) < (200.0 * k * k) as usize {
        return None;
    }
    let dark = erode(&sm[0].zip(&sm[1], f32::min).zip(&sm[2], f32::min), &Elem::rect(crate::img::odd(9, k), crate::img::odd(9, k)));
    let inside: Vec<f32> = (0..ms.d.len()).filter(|&i| ms.d[i] > 0.5).map(|i| dark.d[i]).collect();
    let limit = percentile(&inside, 98.0);
    let top: Vec<usize> = (0..ms.d.len()).filter(|&i| ms.d[i] > 0.5 && dark.d[i] >= limit).collect();
    let air: [f32; 3] = same_as.unwrap_or_else(|| std::array::from_fn(|c| (top.iter().map(|&i| sm[c].d[i] as f64).sum::<f64>() / top.len() as f64).clamp(0.5, 1.0) as f32));
    let mean_air = ((air[0] + air[1] + air[2]) / 3.0).max(0.5);
    let t = resize_cubic(&dark.map(|d| (1.0 - 0.8 * s * d / mean_air).clamp(0.4, 1.0)), w, h);
    for (c, p) in rgb.iter_mut().enumerate() {
        p.d.par_iter_mut().enumerate().for_each(|(i, v)| {
            let j = c01((*v - air[c]) / t.d[i] + air[c]);
            *v = *v * (1.0 - m.d[i]) + j * m.d[i];
        });
    }
    Some(air)
}

/// Soft zone around large, strongly coloured as-shot things (curtains, decor): their lit edges keep their colour.
fn coloured_zone(lab: &[Plane; 3]) -> Plane {
    let strong = lab[1].zip(&lab[2], |a, b| (a.hypot(b) > 30.0) as u8 as f32);
    let (labels, st) = components(&strong);
    let big = Plane::from_vec(
        strong.w,
        strong.h,
        labels.iter().map(|&l| (l > 0 && st[l as usize].area as f32 > 0.0015 * strong.d.len() as f32) as u8 as f32).collect(),
    );
    // the result is soft, so grow it on a quarter-size copy
    let small = scale_area(&big, 0.25).map(|v| (v > 0.0) as u8 as f32);
    let r = ((strong.w as f32 * 0.012) as usize).max(3) | 1;
    let grown = dilate(&small, &Elem::ellipse((r / 4) | 1));
    resize_linear(&gauss(&grown, r as f32 / 12.0), strong.w, strong.h)
}

fn hsl_mix(l: &mut Plane, a: &mut Plane, b: &mut Plane, bands: &[(f32, f32, f32, f32)]) {
    if bands.is_empty() {
        return;
    }
    (l.d.par_iter_mut(), a.d.par_iter_mut(), b.d.par_iter_mut()).into_par_iter().for_each(|(l, a, b)| {
        let c = a.hypot(*b);
        let h = b.atan2(*a).to_degrees().rem_euclid(360.0);
        let gate = c01(c / 12.0);
        let (mut dh, mut ds, mut dl) = (0.0, 0.0, 0.0);
        for &(centre, hue, sat, lum) in bands {
            let d = ((h - centre + 180.0).rem_euclid(360.0) - 180.0).abs();
            let w = c01(1.0 - d / 50.0);
            let w = w * w * (3.0 - 2.0 * w);
            dh += w * hue;
            ds += w * sat;
            dl += w * lum;
        }
        let (sa, ca) = (dh * gate).to_radians().sin_cos();
        let sc = 1.0 + ds * gate;
        (*a, *b) = ((*a * ca - *b * sa) * sc, (*a * sa + *b * ca) * sc);
        *l += dl * gate * 20.0;
    });
}

fn half_blur(ch: &Plane, sigma: f32) -> Plane {
    resize_linear(&gauss(&scale_area(ch, 0.5), sigma), ch.w, ch.h)
}

/// Levels read off a picture. The layers of one photo must share them, or they would not match where they meet.
#[derive(Clone, Copy, Default)]
pub struct Measured {
    haze: Option<[f32; 3]>,
    black: f32,
    cast: Option<(f32, f32)>,
}

pub fn enhance(mut rgb: Rgb, wmask: &Plane, set: &Settings, same_as: Option<Measured>) -> (Rgb, Measured) {
    let k = crate::img::size_factor(wmask.w, wmask.h);
    let mut found = Measured::default();
    let _t = crate::prof::span("stage enhance");
    found.haze = dehaze_window(&mut rgb, wmask, set.dehaze * 0.4, same_as.and_then(|m| m.haze));
    let lab = to_lab(&rgb);
    drop(rgb);
    // only the frames around a window ask for it, so a layer without one does not pay for it
    let has_window = wmask.max() > 0.01;
    let coloured = has_window.then(|| coloured_zone(&lab));
    let [mut l, mut a, mut b] = lab;
    let (w, h) = (l.w, l.h);
    let n = w * h;
    let m0 = wmask.map(c01);

    if set.dehaze > 0.0 {
        let sample: Vec<f32> = (0..h).step_by(4).flat_map(|y| (0..w).step_by(4).map(move |x| y * w + x)).map(|i| l.d[i]).collect();
        let bp = same_as.map_or_else(|| percentile(&sample, 0.5).min(6.0) * set.dehaze * 0.6, |m| m.black);
        found.black = bp;
        l.apply(|v| ((v - bp) / (100.0 - bp) * 100.0).clamp(0.0, 100.0));
        let gain = 1.0 + 0.12 * set.dehaze;
        a.apply(|v| v * gain);
        b.apply(|v| v * gain);
    }
    // luminance noise reduction, strongest in lifted shadows and in the windows
    {
        let smooth = guided(&l, (3.0 * k).round().max(1.0) as usize, 6.0);
        l.d.par_iter_mut().enumerate().for_each(|(i, v)| {
            let amt = ((0.25 + 0.75 * c01((60.0 - *v) / 35.0)) * set.nr).max(0.8 * m0.d[i]);
            *v = *v * (1.0 - amt) + smooth.d[i] * amt;
        });
    }
    // chroma noise reduction, then extra smoothing inside the window
    for ch in [&mut a, &mut b] {
        let up = half_blur(ch, 2.0 * k);
        ch.d.par_iter_mut().zip(&up.d).for_each(|(v, &u)| *v = 0.5 * *v + 0.5 * u);
        let up = half_blur(ch, 4.0 * k);
        ch.d.par_iter_mut().enumerate().for_each(|(i, v)| {
            let k = 0.7 * m0.d[i];
            *v = *v * (1.0 - k) + up.d[i] * k;
        });
    }
    // defringe: near strong edges replace chroma with the surrounding chroma
    {
        let edge = sobel_mag(&l).map(|v| (v > 14.0) as u8 as f32);
        let zone = gauss(&dilate(&edge, &Elem::rect(crate::img::odd(7, k), crate::img::odd(7, k))), 1.5 * k);
        let wt = dilate(&edge, &Elem::rect(crate::img::odd(9, k), crate::img::odd(9, k))).map(|v| 1.0 - c01(v));
        let sw = gauss(&wt, 6.0 * k);
        let fz = Plane::from_vec(
            w,
            h,
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let fringe = l.d[i] > 62.0 && b.d[i] < 10.0 && a.d[i].hypot(b.d[i]) < 40.0 && a.d[i].abs() > 3.0;
                    if fringe { zone.d[i] * set.defringe } else { 0.0 }
                })
                .collect(),
        );
        let fz = gauss(&fz, 1.0 * k);
        for ch in [&mut a, &mut b] {
            let fill = gauss(&ch.zip(&wt, |c, w| c * w), 6.0 * k);
            ch.d.par_iter_mut().enumerate().for_each(|(i, v)| *v = *v * (1.0 - fz.d[i]) + fill.d[i] / (sw.d[i] + 1e-4) * fz.d[i]);
        }
    }
    // clarity (halo limited) and S curve
    {
        let low = resize_cubic(&gauss(&scale_area(&l, 0.125), 6.0 * k), w, h);
        let lc = Plane::from_vec(
            w,
            h,
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let mid = c01(1.0 - (l.d[i] / 100.0 - 0.5).abs() * 1.6);
                    l.d[i] + set.clarity * (l.d[i] - low.d[i]) * mid * (1.0 - 0.8 * m0.d[i])
                })
                .collect(),
        );
        l = halo_limit(&lc, &l, crate::img::odd(15, k), HALO);
        l.d.par_iter_mut().enumerate().for_each(|(i, v)| {
            let x = c01(*v / 100.0);
            *v = 100.0 * (x + set.contrast * (x - 0.5) * (1.0 - (2.0 * x - 1.0).abs()) * 2.0 * (1.0 - 0.7 * m0.d[i]));
        });
    }
    // window pull
    let mut ring = None;
    if has_window {
        let lw = resize_cubic(&gauss(&scale_area(&l, 0.25), 10.0 * k), w, h);
        let pulled = Plane::from_vec(
            w,
            h,
            (0..n)
                .into_par_iter()
                .map(|i| l.d[i] + set.window * (l.d[i] - lw.d[i]) * m0.d[i] - 18.0 * m0.d[i] * c01((l.d[i] - 78.0) / 18.0))
                .collect(),
        );
        l = halo_limit(&pulled, &l, crate::img::odd(11, k), HALO);
        // ring around the glass (frame/reveal lit by daylight); soft, so built at one eighth size
        let small = scale_area(&m0.map(|v| (v > 0.3) as u8 as f32), 0.125).map(|v| (v > 0.0) as u8 as f32);
        let rk = ((w as f32 * 0.05) as usize | 1) / 8 | 1;
        let grown = dilate(&small, &Elem::ellipse(rk));
        ring = Some(resize_linear(&gauss(&grown, w as f32 * 0.006 / 8.0), w, h));
    }
    // floor reflections: bright bluish patches low in the frame
    if set.reflections > 0.0 {
        let rs = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            let c = a.d[i].hypot(b.d[i]);
            let ylow = c01((y as f32 / h as f32 - 0.42) / 0.12);
            c01((l.d[i] - 62.0) / 8.0) * c01((-b.d[i] - 4.0) / 5.0) * (1.0 - c01(c / 95.0)) * (1.0 - m0.d[i]) * ylow
        });
        let rs = gauss(&rs, 3.0 * k).map(|v| v * set.reflections);
        for ch in [&mut a, &mut b] {
            ch.d.par_iter_mut().zip(&rs.d).for_each(|(v, &r)| *v *= 1.0 - 0.9 * r);
        }
        // darken only true specular glints
        let around = resize_linear(&gauss(&scale_area(&l, 0.125), w as f32 * 0.004), w, h);
        let spec = gauss(&l.zip(&around, |l, a| c01((l - a - 4.0) / 6.0)), 3.0 * k);
        l.d.par_iter_mut().enumerate().for_each(|(i, v)| *v -= 9.0 * rs.d[i] * spec.d[i] * c01((*v - 78.0) / 14.0));
    }
    // remaining warm cast, measured on bright pixels
    found.cast = match same_as {
        Some(m) => m.cast,
        None if l.count(|v| v > 72.0) as f64 > 0.01 * n as f64 => {
            let sample: Vec<usize> = (0..h).step_by(4).flat_map(|y| (0..w).step_by(4).map(move |x| y * w + x)).filter(|&i| l.d[i] > 72.0).collect();
            (!sample.is_empty()).then(|| {
                let ma = median(&sample.iter().map(|&i| a.d[i]).collect::<Vec<_>>()).clamp(-18.0, 18.0) * 0.9;
                let mb = (median(&sample.iter().map(|&i| b.d[i]).collect::<Vec<_>>()) - 2.0).clamp(-22.0, 22.0) * 0.9;
                (ma, mb)
            })
        }
        None => None,
    };
    if let Some((ma, mb)) = found.cast {
        a.d.par_iter_mut().zip(&l.d).for_each(|(v, &l)| *v -= ma * c01(l / 60.0));
        b.d.par_iter_mut().zip(&l.d).for_each(|(v, &l)| *v -= mb * c01(l / 60.0));
    }
    a.d.par_iter_mut().zip(b.d.par_iter_mut()).zip(l.d.par_iter()).enumerate().for_each(|(i, ((a, b), &lv))| {
        let c0 = a.hypot(*b);
        let wm = c01((lv - 60.0) / 18.0) * (1.0 - c01(c0 / 40.0));
        *a *= 1.0 - 0.85 * wm;
        *b *= 1.0 - 0.85 * wm;
        // tint on near-neutral bright surfaces only
        let nm = c01((lv - 55.0) / 15.0) * (1.0 - c01((a.hypot(*b) - 14.0) / 10.0));
        *a += (-*a).clamp(0.0, 4.0) * 0.8 * nm;
        *b -= (*b - 3.0).clamp(0.0, 10.0) * 0.35 * nm;
        // daylight-lit frame / reveal glow, neutralised after the cast removal
        if let Some(ring) = &ring {
            let r = ring.d[i];
            let wi = c01(m0.d[i] * 4.0);
            let mut gl = (r * (1.0 - wi) * c01((lv - 55.0) / 15.0)).max(wi * c01((lv - 80.0) / 10.0)).max(r * c01((lv - 88.0) / 6.0));
            gl *= 1.0 - coloured.as_ref().map_or(0.0, |c| c01(c.d[i] * 1.5)) * (1.0 - wi);
            *a *= 1.0 - 0.95 * gl;
            *b *= 1.0 - 0.95 * gl;
        }
        let c = a.hypot(*b);
        let boost = (1.0 + set.vibrance * (1.0 - c01(c / 70.0))) * set.saturation;
        *a *= boost;
        *b *= boost;
    });
    hsl_mix(&mut l, &mut a, &mut b, &set.hsl);
    // sharpen (halo limited)
    let blur = gauss(&l, 1.3 * k);
    let sharp = l.zip(&blur, |l, b| l + set.sharpen * (l - b));
    let mut l = halo_limit(&sharp, &l, crate::img::odd(5, k), 1.5);
    l.apply(|v| v.clamp(0.0, 100.0));
    (from_lab(&[l, a, b]), found)
}
