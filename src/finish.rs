//! Set colour matching and region finishing. Every region is edited once, from the same base image, then combined.

use crate::edits::Edit;
use crate::color::{from_lab, to_lab};
use crate::img::*;
use crate::masks::{self, ramp, Regions};
use rayon::prelude::*;

/// (p75 of lightness, mean chroma of the mid-tones): used to even out a set.
pub fn set_stats(rgb: &Rgb) -> (f32, f32) {
    let s = 1024.0 / rgb[0].w as f64;
    let [l, a, b] = to_lab(&std::array::from_fn(|c| scale_area(&rgb[c], s)));
    let (mut sum, mut n) = (0.0f64, 0usize);
    for i in 0..l.d.len() {
        if l.d[i] > 30.0 && l.d[i] < 80.0 {
            sum += a.d[i].hypot(b.d[i]) as f64;
            n += 1;
        }
    }
    (percentile(&l.d, 75.0), (sum / n.max(1) as f64) as f32)
}

/// Even out brightness and colourfulness across the set (gentle, clamped), then richer colour on coloured objects only.
pub fn match_set(rgb: &Rgb, own: (f32, f32), target: (f32, f32)) -> [Plane; 3] {
    let _t = crate::prof::span("stage match set");
    let [mut l, mut a, mut b] = to_lab(rgb);
    let g = ((target.0 / 100.0).ln() / (own.0.max(1.0) / 100.0).ln()).clamp(0.93, 1.07);
    let s = (target.1 / own.1.max(1e-3)).clamp(0.88, 1.12);
    l.apply(|v| 100.0 * (v / 100.0).clamp(0.0, 1.0).powf(g));
    a.apply(|v| v * s);
    b.apply(|v| v * s);
    let sample: Vec<f32> = l.d.iter().step_by(61).copied().collect();
    let bp = (percentile(&sample, 5.0) - 26.0).max(0.0);
    if bp > 0.0 {
        l.apply(|v| ((v - bp) / (1.0 - bp / 100.0)).clamp(0.0, 100.0));
    }
    a.d.par_iter_mut().zip(b.d.par_iter_mut()).zip(l.d.par_iter()).for_each(|((a, b), &l)| {
        let ch = a.hypot(*b);
        let w = ramp(ch, 10.0, 8.0) * ((34.0 + 22.0 - ch) / 22.0).clamp(0.0, 1.0) * ramp(l, 12.0, 10.0) * ((97.0 - l) / 10.0).clamp(0.0, 1.0);
        let neutral = ((14.0 - ch) / 8.0).clamp(0.0, 1.0) * ramp(l, 60.0, 12.0);
        *a *= 1.0 + 0.28 * w;
        *b = *b * (1.0 + 0.28 * w) - 0.9 * neutral;
    });
    [l, a, b]
}

/// Fine tile relief and grout give much more fine-grain energy than painted walls.
pub fn is_tiled(l: &Plane) -> bool {
    let s = 2000.0 / l.w as f64;
    let g = scale_area(l, s).map(|v| v * 2.55);
    let hp = gauss(&g, 0.8).zip(&gauss(&g, 3.0), |a, b| (a - b).abs());
    let wide = gauss(&g, 6.0);
    let rows = (0.75 * g.h as f32) as usize;
    let sel: Vec<f32> = (0..rows * g.w).filter(|&i| wide.d[i] > 135.0 && hp.d[i] < 8.0).map(|i| hp.d[i]).collect();
    sel.len() >= 5000 && median(&sel) > 0.45
}

/// Median wall colour (a, b) and upper-wall lightness of one photo.
pub fn wall_stats(lab: &[Plane; 3]) -> Option<(f32, f32, f32)> {
    let s = 1000.0 / lab[0].w as f64;
    let [l, a, b] = std::array::from_fn::<Plane, 3, _>(|c| scale_area(&lab[c], s));
    let m = masks::wall(&l, &a, &b);
    let sel: Vec<usize> = (0..m.d.len()).filter(|&i| m.d[i] > 0.6 && i / m.w < (0.55 * m.h as f32) as usize).collect();
    if sel.len() < 500 {
        return None;
    }
    let med = |p: &Plane| median(&sel.iter().map(|&i| p.d[i]).collect::<Vec<_>>());
    Some((med(&a), med(&b), med(&l)))
}

#[derive(Clone, Copy, Debug)]
pub struct RoomTarget {
    pub a: f32,
    pub b: f32,
    pub l: Option<f32>,
}

/// Smooth correction of sky-blue light on near-neutral bright surfaces. Returns (dL, da, db) planes: the removed blue
/// carried the form (folds, towel shading), so part of it comes back as neutral shading.
fn blue_cast(l: &Plane, a: &Plane, b: &Plane) -> [Plane; 3] {
    let k = crate::img::size_factor(l.w, l.h);
    let (w, h) = (l.w, l.h);
    let sg = (w as f32 * 0.0007).max(1.5 * k);
    let (bs, as_) = (gauss(b, sg), gauss(a, sg));
    let smooth = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let weight = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let ch = as_.d[i].hypot(bs.d[i]);
        smooth((l.d[i] - 55.0) / 15.0) * (1.0 - smooth((ch - 24.0 - 8.0 * ramp(l.d[i], 65.0, 10.0)) / 12.0)) * smooth((-bs.d[i] - 1.2) / 2.5) * (as_.d[i] > -15.0) as u8 as f32
    });
    let weight = gauss(&weight, sg * 2.0);
    let shift = b.map(|b| (1.2 - b).clamp(0.0, 20.0)).zip(&weight, |s, w| s * w * 0.95);
    let sigma = 0.03 * w as f32;
    let mean = gauss(&shift, sigma).zip(&gauss(&weight, sigma), |s, d| s / (d + 1e-4));
    let dl = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        -0.55 * (shift.d[i] - mean.d[i] * weight.d[i]).clamp(-12.0, 12.0)
    });
    let da = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let on = as_.d[i] > -15.0 && as_.d[i] < 4.0;
        if on { 0.76 * weight.d[i] * (0.3 - a.d[i]) } else { 0.0 }
    });
    [dl, da, shift]
}

/// Yellow / brown blotches and leftover blue spill on light surfaces take the colour of the neutral surface around them.
fn stains(l: &Plane, a: &Plane, b: &Plane) -> [Plane; 3] {
    let k = crate::img::size_factor(l.w, l.h);
    let (w, h) = (l.w, l.h);
    let [sl, sa, sb]: [Plane; 3] = [l, a, b].map(|p| scale_area(p, 0.5));
    let ch = sa.zip(&sb, f32::hypot);
    let neutral = ch.zip(&sl, |c, l| ((12.0 - c) / 3.0).clamp(0.0, 1.0) * ramp(l, 55.0, 8.0));
    let refs: Vec<[Plane; 4]> = [0.012f32, 0.045, 0.12]
        .iter()
        .map(|f| {
            let sg = sl.w as f32 * f;
            let den = gauss(&neutral, sg);
            let mean = |p: &Plane| gauss(&p.zip(&neutral, |a, n| a * n), sg).zip(&den, |s, d| s / (d + 1e-4));
            [mean(&sl), mean(&sa), mean(&sb), den]
        })
        .collect();
    // the nearest neutral surface decides; wide light spills have to look further out
    let use_near = gauss(&refs[0][3].map(|d| (d > 0.12) as u8 as f32), 3.0 * k);
    let use_mid = gauss(&refs[1][3].map(|d| (d > 0.08) as u8 as f32), 6.0 * k);
    let n = sl.d.len();
    let pick = |k: usize| -> Plane {
        Plane::from_vec(
            sl.w,
            sl.h,
            (0..n)
                .map(|i| {
                    let wide = use_mid.d[i] * refs[1][k].d[i] + (1.0 - use_mid.d[i]) * refs[2][k].d[i];
                    use_near.d[i] * refs[0][k].d[i] + (1.0 - use_near.d[i]) * wide
                })
                .collect(),
        )
    };
    // light spill and ceiling stains lie on smooth paint or tile; printed or woven things are busier
    let sq = gauss(&sl.map(|v| v * v), 2.0 * k);
    let avg = gauss(&sl, 2.0 * k);
    let smooth = sq.zip(&avg, |s, m| ((7.0 - (s - m * m).max(0.0).sqrt()) / 3.0).clamp(0.0, 1.0));
    let (lref, aref, bref) = (pick(0), pick(1), pick(2));
    let warm = Plane::from_vec(
        sl.w,
        sl.h,
        (0..n)
            .map(|i| {
                let (c, l, av, bv) = (ch.d[i], sl.d[i], sa.d[i], sb.d[i]);
                let surround = (refs[0][3].d[i].max(1.6 * refs[1][3].d[i]).max(1.6 * refs[2][3].d[i]) / 0.10).clamp(0.0, 1.0);
                let on = (bv > 2.0 && av > -11.0) as u8 as f32;
                let warm = ramp(c, 6.0, 4.0) * on * ramp(l, 66.0, 8.0) * ((34.0 - c) / 6.0).clamp(0.0, 1.0);
                // strong orange on a light smooth surface is lamp spill (red things have more a than b)
                let spill = ramp(c, 20.0, 6.0) * (bv > 0.6 * av && av > -6.0) as u8 as f32 * ramp(l, if i < sl.w * (2 * sl.h / 5) { 60.0 } else { 68.0 }, 8.0) * ((55.0 - c) / 8.0).clamp(0.0, 1.0) * smooth.d[i];
                let warm = warm.max(spill);
                let cool = ramp(c, 7.0, 5.0) * (bv < -4.0 && av > -18.0) as u8 as f32 * ramp(l, 60.0, 8.0) * ((42.0 - c) / 8.0).clamp(0.0, 1.0);
                warm.max(cool) * surround
            })
            .collect(),
    );
    let cand = gauss(&warm, 2.0 * k);
    let (lab, st) = components(&cand.map(|v| (v > 0.25) as u8 as f32));
    let limit = 0.002 * n as f32;
    let small = Plane::from_vec(sl.w, sl.h, lab.iter().map(|&k| (k > 0 && (st[k as usize].area as f32) < limit) as u8 as f32).collect());
    let lift = gauss(&dilate(&small, &Elem::rect(crate::img::odd(3, k), crate::img::odd(3, k))), 2.0 * k);
    let dl = Plane::from_vec(sl.w, sl.h, (0..n).map(|i| cand.d[i] * (lref.d[i] - sl.d[i]).clamp(0.0, 12.0) * 0.8 * lift.d[i]).collect());
    let da = Plane::from_vec(sl.w, sl.h, (0..n).map(|i| cand.d[i] * (aref.d[i] - sa.d[i])).collect());
    let db = Plane::from_vec(sl.w, sl.h, (0..n).map(|i| cand.d[i] * (bref.d[i] - sb.d[i])).collect());
    [dl, da, db].map(|p| resize_cubic(&p, w, h))
}

/// Wall paint: stains and blotches smoothed within the wall only, one colour, fresher white. Returns the new planes.
fn walls(l: &Plane, a: &Plane, b: &Plane, weight: &Plane, target: RoomTarget, own_l: Option<f32>, tiled: bool) -> [Plane; 3] {
    let w = l.w;
    let inside = weight.map(|v| v.max(1e-4));
    let mean = |p: &Plane, sg: f32| gauss(&p.zip(&inside, |a, m| a * m), sg).zip(&gauss(&inside, sg), |s, d| s / (d + 1e-6));
    let clean = if tiled {
        None // tile keeps its texture and grout lines
    } else {
        Some((mean(l, w as f32 * 0.007), mean(l, w as f32 * 0.06)))
    };
    let shift = match (target.l, own_l) {
        (Some(t), Some(o)) => (t - o).clamp(-5.0, 5.0),
        _ => 0.0,
    };
    let new_l = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        let mut v = l.d[i];
        if let Some((near, wide)) = &clean {
            // real edges (shadow lines, corners) differ a lot from their neighbourhood and are left alone
            let c = 0.6 * near.d[i] + 0.4 * wide.d[i];
            let soft = ((10.0 - (v - c).abs()) / 5.0).clamp(0.0, 1.0);
            v += 0.68 * (c - v) * soft;
        }
        v += shift;
        v += 0.06 * (97.5 - v).clamp(0.0, 14.0);
        v + 0.3 * (90.0 - v).clamp(0.0, 12.0) * ramp(v, 68.0, 8.0)
    });
    [new_l, Plane::new(w, l.h, target.a), Plane::new(w, l.h, target.b)]
}

/// White linen: neutral, bright, folds kept, a little weave.
fn linen(l: &Plane, cast: &[Plane; 3], a: &Plane, b: &Plane) -> [Plane; 3] {
    let w = l.w;
    let weave = l.zip(&gauss(l, (0.0015 * w as f32).max(1.0)), |v, s| v - s);
    // folds and dents: shading a few centimetres across, lost when the bed is lifted towards white
    let form = l.zip(&gauss(l, 0.008 * w as f32), |v, s| (v - s).clamp(-5.0, 5.0));
    let new_l = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        let v = l.d[i] + cast[0].d[i] + 0.25 * weave.d[i] + 0.3 * form.d[i];
        // bring whites up a little, rolling off before clipping
        v + 0.18 * (93.0 - v).clamp(0.0, 14.0) * ramp(v, 58.0, 10.0)
    });
    let new_a = a.zip(&cast[1], |a, d| (a + d) * 0.35);
    let new_b = b.zip(&cast[2], |b, d| 0.3 * (b + d) + 0.4);
    [new_l, new_a, new_b]
}

/// Lamps: compress the glow above the surroundings, boost the fine detail, no blue fringes.
fn lamp(l: &Plane, a: &Plane, b: &Plane, m: &Plane, detail_gain: f32) -> [Plane; 3] {
    let w = l.w;
    let base = gauss(l, w as f32 * 0.003);
    let sl = scale_area(l, 0.125);
    let outside = resize_area(m, sl.w, sl.h).map(|v| (v < 0.05) as u8 as f32);
    let sig = 0.03 * sl.w as f32;
    let den = gauss(&outside, sig);
    let bg = gauss(&sl.zip(&outside, |a, b| a * b), sig).zip(&den, |s, d| if d > 0.02 { s / d } else { 100.0 });
    let bg = resize_linear(&bg, w, l.h);
    let new_l = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        let knee = 74.0f32.max(bg.d[i] + 2.0);
        let bs = base.d[i];
        let comp = if bs > knee { (knee + (bs - knee) * 0.5).max(bs - 4.0) } else { bs };
        let target = (comp + detail_gain * (l.d[i] - bs)).clamp(0.0, 100.0);
        l.d[i] + 0.9 * (target - l.d[i])
    });
    let fade = base.map(|v| 1.0 - 0.85 * ramp(v, 86.0, 6.0));
    let new_a = a.zip(&fade, |a, k| a * k);
    let new_b = b.zip(&fade, |b, k| {
        let v = b * k;
        if v < 1.5 { v + (1.5 - v).clamp(0.0, 8.0) * 0.6 } else { v }
    });
    [new_l, new_a, new_b]
}

/// Bathroom tile: thin yellow / dark grout lines take the colour of the tile beside them; cream is neutralised.
fn grout(l: &mut Plane, a: &mut Plane, b: &mut Plane, lamps: &Plane) {
    let size = crate::img::size_factor(l.w, l.h);
    let w = l.w;
    let k = ((w as f32 * 0.0045) as usize).max(crate::img::odd(9, size)) | 1;
    let e = Elem::ellipse(k);
    let bo = dilate(&erode(b, &e), &e);
    let ao = dilate(&erode(a, &e), &e);
    let lc = erode(&dilate(l, &e), &e);
    let ok = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        // judged by the tile around a line, not the line itself: rust in a joint is as strong as any paint
        ramp(lc.d[i], 55.0, 10.0) * ((34.0 - ao.d[i].hypot(bo.d[i])) / 8.0).clamp(0.0, 1.0) * (1.0 - lamps.d[i].clamp(0.0, 1.0))
    });
    // Around a glint the "gaps" are its sparkle, not grout: filling them paints ragged white patches.
    let typical = gauss(l, w as f32 * 0.012);
    // fading out widely: a short edge leaves a ragged patch around every reflection
    let glint = gauss(&dilate(&Plane::from_fn(w, l.h, |x, y| ramp(lc.d[y * w + x] - typical.d[y * w + x], 6.0, 4.0)), &e), w as f32 * 0.004);
    let ok = ok.zip(&glint, |o, g| o * (1.0 - g.clamp(0.0, 1.0)));
    let lines = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        let yellow = ((b.d[i] - bo.d[i]) / 1.2).clamp(0.0, 1.0) * ok.d[i];
        let dark = ((lc.d[i] - l.d[i] - 1.5) / 5.0).clamp(0.0, 1.0) * ok.d[i];
        yellow.max(0.92 * dark)
    });
    // lamp light on glossy white tile turns yellow-green, and half correcting it leaves mint: take it out whole
    let spill = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        ramp(l.d[i], 48.0, 10.0) * ramp(-a.d[i], 2.0, 2.0) * ramp(b.d[i], 0.0, 4.0) * ((40.0 - a.d[i].hypot(b.d[i])) / 8.0).clamp(0.0, 1.0)
    });
    let lines = gauss(&lines, 1.2 * size);
    let whole = gauss(&ok, 2.0 * size);
    l.d.par_iter_mut().enumerate().for_each(|(i, v)| *v = (*v + lines.d[i] * (lc.d[i] - *v).clamp(0.0, 24.0) * 0.92).clamp(0.0, 100.0));
    b.d.par_iter_mut().enumerate().for_each(|(i, v)| {
        *v -= lines.d[i] * (*v - bo.d[i]).clamp(0.0, 45.0);
        *v -= whole.d[i] * (*v - 2.0).clamp(0.0, 7.0) * 0.7;
    });
    a.d.par_iter_mut().enumerate().for_each(|(i, v)| *v -= lines.d[i] * (*v - ao.d[i]).clamp(-20.0, 20.0) * 0.8);
    let spill = gauss(&spill, 2.0 * size);
    for p in [a, b] {
        p.d.par_iter_mut().zip(&spill.d).for_each(|(v, &k)| *v *= 1.0 - k);
    }
}

/// Make plane boundaries in white areas read clearly (wide, soft unsharp mask on bright, low-contrast parts).
fn corners(l: &mut Plane, window: &Plane) {
    let k = crate::img::size_factor(l.w, l.h);
    let w = l.w;
    // the neighbourhood is averaged over light pixels only: a dark object must not leave a pale band beside it
    let light = l.map(|v| ramp(v, 62.0, 10.0));
    let sigma = w as f32 * 0.010;
    let low = gauss(&l.zip(&light, |v, k| v * k), sigma).zip(&gauss(&light, sigma), |s, d| s / (d + 1e-4));
    let gate = l.zip(&low, |l, b| ramp(l, 62.0, 10.0) * ((9.0 - (l - b).abs()) / 4.0).clamp(0.0, 1.0));
    let gate = gauss(&gate, 2.0 * k);
    l.d.par_iter_mut().enumerate().for_each(|(i, v)| {
        *v = (*v + 0.55 * gate.d[i] * (*v - low.d[i]).clamp(-5.0, 5.0) * (1.0 - window.d[i])).clamp(0.0, 100.0);
    });
}

/// Sky reflected in a glossy floor: bright, bluish, low in the frame. It is light, not the colour of anything.
fn floor_glints(l: &Plane, a: &mut Plane, b: &mut Plane, window: &Plane) {
    let k = crate::img::size_factor(l.w, l.h);
    let w = l.w;
    let weight = Plane::from_fn(w, l.h, |x, y| {
        let i = y * w + x;
        ramp(y as f32 / l.h as f32, 0.55, 0.1) * ramp(l.d[i], 66.0, 10.0) * ramp(-b.d[i], 6.0, 8.0) * (1.0 - window.d[i])
    });
    let weight = gauss(&weight, 1.5 * k);
    for p in [a, b] {
        p.d.par_iter_mut().zip(&weight.d).for_each(|(v, &k)| *v *= 1.0 - 0.85 * k);
    }
}

/// Finish one colour-matched photo.
/// Sky light left in shaded corners of white things (under a table, inside a shelf) is strong enough to pass for a
/// colour. A blue thing has a saturated core somewhere in the patch it belongs to; a tint has none.
fn sky_tint(l: &Plane, a: &Plane, b: &Plane) -> Plane {
    let k = crate::img::size_factor(l.w, l.h);
    // paint, cloth and print are strongly coloured for their brightness, also in shade; a tint on white is not
    const CORE: f32 = 0.78; // chroma over lightness
    const CORE_SHARE: f32 = 0.3;
    let (w, h) = (l.w, l.h);
    let [sl, sa, sb]: [Plane; 3] = [l, a, b].map(|p| scale_area(p, 0.5));
    let bluish = sa.zip(&sb, |a, b| (b < -18.0 && a > -18.0 && a < 10.0) as u8 as f32);
    let (lab, st) = components(&bluish);
    let mut core = vec![0usize; st.len()];
    for (i, &k) in lab.iter().enumerate() {
        let c = sa.d[i].hypot(sb.d[i]);
        core[k as usize] += (c > 26.0 && c > CORE * sl.d[i]) as usize;
    }
    let object: Vec<bool> = st.iter().zip(&core).map(|(s, &c)| c as f32 > CORE_SHARE * s.area as f32).collect();
    let object = Plane::from_vec(sa.w, sa.h, lab.iter().map(|&k| (k > 0 && object[k as usize]) as u8 as f32).collect());
    let object = resize_linear(&dilate(&object, &Elem::rect(crate::img::odd(5, k), crate::img::odd(5, k))), w, h);
    // only among light surroundings: a dark blue thing on a dark floor is left alone
    let light = l.map(|v| ramp(v, 62.0, 10.0));
    let around = resize_linear(&gauss(&resize_area(&light, w / 4, h / 4), (w / 4) as f32 * 0.03), w, h);
    Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let hue = (a.d[i] > -18.0 && a.d[i] < 10.0) as u8 as f32;
        // shade pockets lie under furniture, below the middle of a level picture; higher up, pale blue is a thing on the wall
        ramp(y as f32 / h as f32, 0.52, 0.08) * ramp(-b.d[i], 12.0, 5.0) * ramp(l.d[i], 28.0, 12.0) * ramp(around.d[i], 0.15, 0.15) * hue * (1.0 - object.d[i].clamp(0.0, 1.0))
    })
}

/// Whites take one colour wherever they are. A bed or wall is split between several regions, and wherever their
/// corrections disagree a soft-edged blotch shows; light from the sky also leaves thin blue fringes on white things.
fn whiten(l: &Plane, a: &Plane, b: &Plane, regions: &Regions, target: RoomTarget, tiled: bool, oa: &mut Plane, ob: &mut Plane) {
    let k = crate::img::size_factor(l.w, l.h);
    let (w, h) = (l.w, l.h);
    let pale = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let c = a.d[i].hypot(b.d[i]);
        // sky light tints white far more strongly than any cast that would make it look warm
        let neutral_enough = if b.d[i] < 0.0 { ramp(-c, -32.0, 8.0) } else { ramp(-c, -13.0, 5.0) };
        ramp(l.d[i], 60.0, 8.0) * neutral_enough
    });
    let small = resize_area(&pale, w / 4, h / 4);
    let around = resize_linear(&gauss(&small, (w / 4) as f32 * 0.006), w, h);
    // real coloured things are broad; fringes are thin and vanish when shrunk and grown again
    let e = Elem::ellipse(((w as f32 * 0.004) as usize).max(crate::img::odd(5, k)) | 1);
    let solid = dilate(&erode(&regions.coloured, &e), &e);
    let weight = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let fringe = ramp(-b.d[i], 8.0, 6.0) * ramp(l.d[i], 45.0, 8.0) * ramp(around.d[i], 0.3, 0.2);
        // a bright bluish patch in the middle of white is still sky light, however strong
        let lit = ramp(l.d[i], 68.0, 6.0) * ramp(around.d[i], 0.5, 0.2) * ramp(-b.d[i], 8.0, 6.0);
        pale.d[i].max(fringe).max(lit) * (1.0 - solid.d[i].clamp(0.0, 1.0) * (1.0 - lit)) * (1.0 - regions.window.d[i]) * (1.0 - regions.lamp.d[i])
    });
    // tiled rooms have no sky light, and pale blue there is print on the tile
    let weight = if tiled { weight } else { weight.zip(&sky_tint(l, a, b), f32::max) };
    let weight = weight.zip(&regions.window, |w, g| w * (1.0 - g.clamp(0.0, 1.0)));
    let weight = gauss(&weight, 1.5 * k);
    oa.d.par_iter_mut().zip(&weight.d).for_each(|(v, &k)| *v += k.clamp(0.0, 1.0) * (target.a - *v));
    ob.d.par_iter_mut().zip(&weight.d).for_each(|(v, &k)| *v += k.clamp(0.0, 1.0) * (target.b - *v));
}

/// Hand corrections to the region masks of one photo.
#[derive(Default)]
pub struct Fix {
    pub wall: Option<Edit>,
    pub bedding: Option<Edit>,
    pub coloured: Option<Edit>,
    pub lamp: Option<Edit>,
}

/// Apply the corrections, keeping the weights of all regions adding up to one: what one gains the others give up.
fn correct(r: &mut Regions, fix: &Fix) {
    let edits = [&fix.wall, &fix.bedding, &fix.coloured, &fix.lamp];
    for (which, edit) in edits.into_iter().enumerate() {
        let Some(edit) = edit else { continue };
        let mut planes = [&mut r.wall, &mut r.bedding, &mut r.coloured, &mut r.lamp, &mut r.rest, &mut r.window];
        for i in 0..planes[0].d.len() {
            let (add, remove) = (edit.add.d[i], edit.remove.d[i]);
            if add == 0.0 && remove == 0.0 {
                continue;
            }
            let old = planes[which].d[i];
            let new = old.max(add) * (1.0 - remove);
            if new > old {
                let left = (1.0 - new) / (1.0 - old).max(1e-6);
                planes.iter_mut().enumerate().filter(|p| p.0 != which).for_each(|p| p.1.d[i] *= left);
            } else {
                planes[4].d[i] += old - new; // taken out of a region: treated like anything else
            }
            planes[which].d[i] = new;
        }
    }
}

pub fn finish(lab: [Plane; 3], window: &Plane, target: RoomTarget, own_wall_l: Option<f32>, tiled: bool, fix: &Fix) -> (Rgb, Regions) {
    let _t = crate::prof::span("stage finish");
    let [l, a, b] = lab;
    let mut regions = masks::build(&l, &a, &b, window);
    correct(&mut regions, fix);
    // shared, smooth corrections; each region takes what suits it
    let cast = blue_cast(&l, &a, &b);
    let plus = |p: &Plane, d: &Plane| p.zip(d, |p, d| p + d);
    let stain = stains(&plus(&l, &cast[0]), &plus(&a, &cast[1]), &plus(&b, &cast[2]));
    let ((wall, bed), light) = rayon::join(
        || {
            rayon::join(
                || walls(&l, &a, &b, &regions.wall, target, own_wall_l, tiled),
                || linen(&l, &cast, &a, &b),
            )
        },
        || lamp(&l, &a, &b, &regions.lamp, if tiled { 1.0 } else { 1.6 }),
    );
    let n = l.d.len();
    let planes: [&Plane; 3] = [&l, &a, &b];
    let mut out: [Plane; 3] = std::array::from_fn(|c| {
        let base = planes[c];
        let d: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let rest = base.d[i] + cast[c].d[i] + stain[c].d[i];
                regions.window.d[i] * base.d[i]
                    + regions.coloured.d[i] * base.d[i] // real colours are not neutralised
                    + regions.lamp.d[i] * (light[c].d[i] + stain[c].d[i] * (1.0 - ((l.d[i] - 88.0) / 6.0).clamp(0.0, 1.0)))
                    + regions.bedding.d[i] * bed[c].d[i]
                    + regions.wall.d[i] * wall[c].d[i]
                    + regions.rest.d[i] * rest
            })
            .collect();
        Plane::from_vec(base.w, base.h, d)
    });
    {
        let [ol, oa, ob] = &mut out;
        whiten(&l, &a, &b, &regions, target, tiled, oa, ob);
        if tiled {
            grout(ol, oa, ob, &regions.lamp);
        }
        corners(ol, &regions.window);
        floor_glints(ol, oa, ob, &regions.window);
    }
    (from_lab(&out), regions)
}
