//! The window view as a photographer builds it: every exposure of the bracket is a layer of its own, stacked under one
//! outline of the glass. One exposure carries the view; brighter ones are masked into its shadows (a balcony) and
//! darker ones into what it burns out (sky, sunlit walls), each by its own luminosity mask. Each layer has its own
//! white balance, found from itself, and its own controls. Only the glass is touched.

use crate::adjust::{Settings, ViewLayer};
use crate::gpu::Gpu;
use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

fn file(cache: &Path, photo: &str, n: usize, small: bool) -> PathBuf {
    cache.join(format!("{photo}.view{n}{}.jpg", if small { ".small" } else { "" }))
}

/// How many exposure layers a photo has, darkest first; 0 before they are made.
pub fn count(cache: &Path, photo: &str) -> usize {
    (1..=15).take_while(|&n| file(cache, photo, n, true).is_file()).count()
}

/// Make the exposure layers, once per development of the photo.
#[allow(clippy::too_many_arguments)]
pub fn ensure(gpu: &Gpu, input: &Path, set: &crate::settings::Settings, cache: &Path, photo: &str, found: &Plane, masks: &[(String, Plane)], settings: &Settings) -> Result<()> {
    layers(gpu, input, set, cache, photo)?;
    if let Some(material) = &settings.furniture {
        let view = file(cache, photo, 1, false);
        let (w, h) = image::image_dimensions(&view)?;
        crate::furniture::ensure(cache, photo, &view, &glass_of(found, masks, w as usize, h as usize), material)?;
    }
    Ok(())
}

fn layers(gpu: &Gpu, input: &Path, set: &crate::settings::Settings, cache: &Path, photo: &str) -> Result<()> {
    let record = cache.join(format!("{photo}.json"));
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if count(cache, photo) > 0 && made(&file(cache, photo, 1, true)) >= made(&record) {
        return Ok(());
    }
    let frames = crate::io::brackets(input)?.into_iter().find(|g| crate::io::bracket_name(g) == photo).context("no originals for this photo")?;
    let set = set.for_lens(frames[0].focal());
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&record)?)?;
    let number = |n: &str| j[n].as_f64().unwrap_or(0.0) as f32;
    for (n, shot) in frames.iter().enumerate() {
        let mut frame = crate::io::decode(gpu, shot)?;
        if !shot.is_jpeg() && set.vignetting.len() > 1 {
            crate::merge::devignette(&mut frame, &set.vignetting);
        }
        let mut g = crate::geometry::Geometry { pitch: number("pitch"), roll: number("roll"), zoom: number("zoom"), lines: 0 };
        let mut spare = Plane::new(frame[0].w, frame[0].h, 0.0);
        crate::geometry::apply(gpu, &mut frame, &mut spare, shot.focal35, &set.distortion, &mut g)?;
        let kept: Rgb = frame.map(|p| p.map(|v| crate::color::encode(v.clamp(0.0, 1.0))));
        crate::io::save_jpeg(&file(cache, photo, n + 1, false), &kept, 95)?;
        crate::io::save_jpeg(&file(cache, photo, n + 1, true), &std::array::from_fn(|c| crate::shrink(&kept[c])), 95)?;
    }
    Ok(())
}

fn sized(p: Plane, w: usize, h: usize) -> Plane {
    if (p.w, p.h) == (w, h) { p } else { crate::img::resize_linear(&p, w, h) }
}

/// Where the layer goes: the glass outlined by hand (`window glass`) if there is one, else the glass found, never
/// over a curtain.
fn glass_of(found: &Plane, masks: &[(String, Plane)], w: usize, h: usize) -> Plane {
    let own = masks.iter().find(|m| m.0 == "window glass").map(|m| m.1.clone());
    // kept off the frame's own shadow, which would show as a dark line round the glass; an outline drawn by hand is
    // already where it should be
    let reach = if own.is_some() { 1 } else { (w / 500).max(1) | 1 };
    let mut glass = sized(own.unwrap_or_else(|| found.clone()), w, h);
    glass = crate::img::erode(&glass, &crate::img::Elem::rect(reach, reach));
    for (_, curtain) in masks.iter().filter(|m| m.0.starts_with("curtain")) {
        glass = glass.zip(&sized(curtain.clone(), w, h), |g, c| g * (1.0 - c.clamp(0.0, 1.0)));
    }
    glass
}

/// The level under which nine tenths of the chosen glass lies.
fn bright(level: &[f32], chosen: impl Fn(usize) -> bool) -> Option<f32> {
    let mut v: Vec<f32> = (0..level.len()).filter(|&i| chosen(i)).step_by(5).map(|i| level[i]).collect();
    (v.len() > 100).then(|| crate::img::percentile_mut(&mut v, 90.0).max(1e-4))
}

/// How much of the blue of a shaded thing is taken out.
const SHADE_NEUTRAL: f32 = 0.95;
/// The share of a layer's darkest level taken as glare.
const VEIL: f32 = 0.6;
/// How much of a blue cast is taken off a layer. Warm light is left as it is.
const CAST_TAKEN: f32 = 1.0;

/// The part of one exposure layer inside `at`, as light.
fn layer(path: &Path, w: usize, h: usize, (x0, y0, bw, bh): (usize, usize, usize, usize)) -> Result<Rgb> {
    let table: [f32; 256] = std::array::from_fn(|v| crate::color::decode(v as f32 / 255.0));
    let full = crate::io::jpeg_linear(&crate::io::jpeg_bytes(path)?, &table, 1);
    Ok(std::array::from_fn(|c| {
        let p = sized(full[c].clone(), w, h);
        Plane::from_fn(bw, bh, |x, y| p.d[(y + y0) * w + x + x0])
    }))
}

fn luma(p: &Rgb) -> Vec<f32> {
    (0..p[0].d.len()).map(|i| 0.2126 * p[0].d[i] + 0.7152 * p[1].d[i] + 0.0722 * p[2].d[i]).collect()
}

fn ramp(v: f32, from: f32, to: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A window's glare bleeds over the edge of whatever dark hangs beside it, a curtain above all, and leaves a pale
/// rim there. The darkest exposure still shows where that dark thing ends: what is nearly black in it, close beside the
/// glass, and paler in the finished picture than the same thing a little further off, takes its colour from there.
fn unwash(out: &mut Rgb, darkest: &Path, glass: &Plane, (x0, y0, bw, bh): (usize, usize, usize, usize)) -> Result<()> {
    let (w, h) = (out[0].w, out[0].h);
    let reach = (w / 60).max(3);
    let (left, right) = (x0.saturating_sub(reach * 2), (x0 + bw + reach * 2).min(w));
    let wide = right - left;
    let dark = layer(darkest, w, h, (left, y0, wide, bh))?;
    // nearly black in the darkest exposure
    let black = |x: usize, y: usize| {
        let i = y * wide + x;
        1.0 - ramp(crate::color::encode(dark[0].d[i].max(dark[1].d[i]).max(dark[2].d[i])) * 255.0, 10.0, 18.0)
    };
    let outside = |x: usize, y: usize| x < x0 || x >= x0 + bw || glass.d[y * bw + x - x0] < 0.5;
    let before: Rgb = std::array::from_fn(|c| Plane::from_fn(wide, bh, |x, y| out[c].d[(y + y0) * w + x + left]));
    let luma = |x: usize, y: usize| 0.2126 * before[0].d[y * wide + x] + 0.7152 * before[1].d[y * wide + x] + 0.0722 * before[2].d[y * wide + x];
    let glass_at: Vec<bool> = (0..wide * bh).map(|i| !outside(i % wide + left, i / wide)).collect();
    // for every dim pixel beside the glass, how far the nearest glass in its row is: + to its left, - to its right
    let mut near = vec![0i32; wide * bh];
    for y in 0..bh {
        let row = &glass_at[y * wide..(y + 1) * wide];
        for x in 0..wide {
            if row[x] || black(x, y) <= 0.0 {
                continue;
            }
            near[y * wide + x] = (1..=reach).find_map(|d| {
                if x + d < wide && row[x + d] { Some(-(d as i32)) } else if x >= d && row[x - d] { Some(d as i32) } else { None }
            }).unwrap_or(0);
        }
    }
    let weight = crate::img::gauss(&Plane::from_fn(wide, bh, |x, y| if near[y * wide + x] != 0 { black(x, y) } else { 0.0 }), 1.5);
    // glare takes the colour away; a fold's own sheen does not. Only strongly coloured cloth is repaired
    let colour = |x: usize, y: usize| {
        let v: [f32; 3] = std::array::from_fn(|c| before[c].d[y * wide + x].clamp(0.0, 1.0));
        let most = v[0].max(v[1]).max(v[2]);
        (most - v[0].min(v[1]).min(v[2])) / most.max(1e-3)
    };
    // for each row and side of the glass, the cloth's own colour just beyond the rim: sums and how many pixels
    let mut cloth = vec![[[0.0f32; 4]; 2]; bh];
    for y in 0..bh {
        for x in 0..wide {
            // any distance: a pixel `d` columns from the nearest glass in its row
            if glass_at[y * wide + x] || black(x, y) < 0.9 || colour(x, y) < 0.65 {
                continue;
            }
            for (side, step) in [(0usize, -1isize), (1, 1)] {
                let glass_there = (reach..=reach * 2).any(|d| {
                    let at = x as isize + step * d as isize;
                    at >= 0 && at < wide as isize && glass_at[y * wide + at as usize]
                });
                if glass_there {
                    for c in 0..3 {
                        cloth[y][side][c] += before[c].d[y * wide + x];
                    }
                    cloth[y][side][3] += 1.0;
                }
            }
        }
    }
    // the darkest exposure's own colour, evened out: it is faint there
    let tint: [Plane; 3] = std::array::from_fn(|c| crate::img::gauss(&Plane::from_fn(wide, bh, |x, y| crate::color::encode(dark[c].d[y * wide + x])), 4.0));
    // evened out over many rows, so that the fill has no steps
    let tall = reach * 2;
    for y in 0..bh {
        for x in 0..wide {
            let here = near[y * wide + x];
            if here == 0 {
                continue;
            }
            let side = usize::from(here > 0);
            // the rim belongs to the cloth beside it: going away from the glass, cloth comes before more glass.
            // A window's own frame has glass on both sides and is left alone
            let step = here.signum() as isize;
            // unbroken dark all the way, to a stretch of cloth wide enough to be a curtain and not a seal's tint
            let mut run = 0;
            let joins = (1..=reach as isize * 2).map(|d| x as isize + step * d)
                .take_while(|&at| at >= 0 && at < wide as isize && !glass_at[y * wide + at as usize] && black(at as usize, y) > 0.0)
                .any(|at| {
                    let cloth = black(at as usize, y) >= 0.9 && colour(at as usize, y) >= 0.65;
                    run = if cloth { run + 1 } else { 0 };
                    run >= reach / 2
                });
            if !joins {
                continue;
            }
            let mut sum = [0.0f32; 4];
            for r in y.saturating_sub(tall)..(y + tall + 1).min(bh) {
                let fade = 1.0 - r.abs_diff(y) as f32 / (tall + 1) as f32;
                for c in 0..4 {
                    sum[c] += cloth[r][side][c] * fade;
                }
            }
            if sum[3] < reach as f32 {
                continue;
            }
            let own: [f32; 3] = std::array::from_fn(|c| sum[c] / sum[3]);
            let own_luma = 0.2126 * own[0] + 0.7152 * own[1] + 0.0722 * own[2];
            // cloth under glare still leans its own way in the darkest exposure; a shaded frame or wall does not.
            // And glare on cloth never gets as pale as white paint
            let lean = |v: [f32; 3]| {
                let mean = (v[0] + v[1] + v[2]) / 3.0;
                v.map(|a| a - mean)
            };
            let (seen, cloth_hue) = (lean(std::array::from_fn(|c| tint[c].d[y * wide + x])), lean(own));
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let alike = dot(seen, cloth_hue) / (dot(seen, seen) * dot(cloth_hue, cloth_hue)).sqrt().max(1e-9);
            let k = weight.d[y * wide + x] * ramp(luma(x, y) - own_luma, 0.02, 0.09) * (1.0 - ramp(colour(x, y), 0.3, 0.48))
                * ramp(alike, 0.2, 0.6) * (1.0 - ramp(luma(x, y), 0.76, 0.82));
            if k > 0.0 {
                for c in 0..3 {
                    out[c].d[(y + y0) * w + x + left] += (own[c] - before[c].d[y * wide + x]) * k;
                }
            }
        }
    }
    Ok(())
}

/// Lay the window layers on the finished picture, and on them again the settings of the things seen through the glass.
pub fn lay(out: &mut Rgb, cache: &Path, photo: &str, found: &Plane, masks: &[(String, Plane)], settings: &Settings) -> Result<()> {
    if !settings.windowed() {
        return Ok(());
    }
    let controls = settings.view.clone().unwrap_or_default();
    let (w, h) = (out[0].w, out[0].h);
    let small = w < 3000;
    let layers = count(cache, photo);
    anyhow::ensure!(layers > 0, "write {photo} at full size once to use the window layers");
    let glass = glass_of(found, masks, w, h);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, _) in glass.d.iter().enumerate().filter(|g| *g.1 > 0.003) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    if x1 <= x0 {
        return Ok(());
    }
    let (bw, bh) = (x1 - x0, y1 - y0);
    let at = |x: usize, y: usize| (y + y0) * w + x + x0;
    let glass = Plane::from_fn(bw, bh, |x, y| glass.d[at(x, y)]);
    let place = (x0, y0, bw, bh);
    let load = |n: usize| layer(&file(cache, photo, n, small), w, h, place);
    if settings.furniture.is_some() {
        // the darkest exposure, simply brightened, with the furniture drawn in; its sliders are those of layer 1
        let look = controls.get("1").map(|l| l.look.clone()).unwrap_or_default();
        let dark = load(1)?;
        // an outline the program found is drawn onto the window's own edges, as the darkest exposure shows them
        let glass = if masks.iter().any(|m| m.0 == "window glass") {
            glass
        } else {
            let bright = Plane::from_vec(bw, bh, luma(&dark).into_iter().map(|v| crate::color::encode((v * 4.0).min(1.0))).collect());
            let snapped = crate::img::guided_up(&bright, &glass, (w / 300).max(2), 2e-3);
            // only ever taken away from, so that nothing outside the outline is touched
            glass.zip(&snapped, |g, s| g * ((s - 0.35) / 0.3).clamp(0.0, 1.0))
        };
        let mut shown = crate::furniture::view(cache, photo, dark, place, (w, h), 1.5 * look.develop.0[0])?;
        let mut rest = look;
        rest.develop.0[0] = 0.0;
        rest.lay(&mut shown);
        for c in 0..3 {
            for y in 0..bh {
                for x in 0..bw {
                    let (i, to) = (y * bw + x, at(x, y));
                    out[c].d[to] += (shown[c].d[i] - out[c].d[to]) * glass.d[i];
                }
            }
        }
        return unwash(out, &file(cache, photo, 1, small), &glass, place);
    }
    // the view's own exposure: the brightest one in which nine tenths of the glass is still short of white
    let mut levels = Vec::new();
    for n in 1..=layers {
        let mut inside: Vec<f32> = luma(&load(n)?).into_iter().zip(&glass.d).filter(|p| *p.1 > 0.9).map(|p| p.0).step_by(5).collect();
        anyhow::ensure!(inside.len() > 100, "no glass to show a view in");
        levels.push(crate::img::percentile_mut(&mut inside, 90.0).max(1e-4));
    }
    let base = (0..layers).rev().find(|&i| levels[i] < 0.8).unwrap_or(0);
    let base_frame = load(base + 1)?;
    let gain = 0.75 / levels[base];
    let shown: Vec<f32> = luma(&base_frame).iter().map(|&v| crate::color::encode((v * gain).clamp(0.0, 1.0))).collect();
    let soften = |m: Vec<f32>| crate::img::gauss(&Plane::from_vec(bw, bh, m), (w as f32 * 0.0015).max(1.0));
    // luminosity masks of the view's exposure: its shadows, and what it burns out
    let shadows = soften(shown.iter().map(|&v| 1.0 - ramp(v, 0.5, 0.85)).collect());
    let burnt = soften(shown.iter().map(|&v| ramp(v, 0.8, 0.95)).collect());
    let develop = |mut frame: Rgb, control: &ViewLayer, claims: &[f32]| -> Rgb {
        // white balance of the layer, from the part of the view it is used for
        let mut sum = [0.0f64; 3];
        let mut dark = Vec::new();
        for i in (0..bw * bh).step_by(3).filter(|&i| glass.d[i] > 0.9) {
            let c = [frame[0].d[i], frame[1].d[i], frame[2].d[i]];
            if c.iter().all(|&v| v < 0.95) {
                for k in 0..3 {
                    sum[k] += (c[k] * claims[i]) as f64;
                }
            }
            dark.push((c[0] + c[1] + c[2]) / 3.0);
        }
        let veil = if dark.len() > 100 { VEIL * crate::img::percentile_mut(&mut dark, 2.0).max(0.0) } else { 0.0 };
        let mut balance = [1.0f32; 3];
        if sum[0] > 0.0 && sum[2] > sum[0] {
            balance = std::array::from_fn(|k| ((sum[1] / sum[k].max(1e-9)) as f32).clamp(0.6, 1.7).powf(CAST_TAKEN));
        }
        let gain = gain * (1.5 * control.look.develop.0[0]).exp2();
        for k in 0..3 {
            frame[k].apply(|v| {
                let v = (v - veil).max(0.0) * balance[k] * gain;
                // what is near white rolls off
                crate::color::encode(if v > 0.7 { 0.7 + 0.3 * ((v - 0.7) / 0.3).tanh() } else { v })
            });
        }
        let mut rest = control.look.clone();
        rest.develop.0[0] = 0.0; // exposure is already in
        rest.lay(&mut frame);
        frame
    };
    let control = |i: usize| controls.get(&(i + 1).to_string()).cloned().unwrap_or_default();
    let clear: Vec<f32> = (0..bw * bh).map(|i| (1.0 - shadows.d[i]) * (1.0 - burnt.d[i])).collect();
    let mut view = develop(base_frame, &control(base), &clear);
    let base_opacity = control(base).opacity.unwrap_or(1.0);
    for i in (0..layers).filter(|&i| i != base) {
        // on unasked: the next brighter exposure in the shadows, the next darker one where the view burns out
        let given = control(i).opacity;
        let opacity = given.unwrap_or(if i == base + 1 { 0.75 } else if i + 1 == base { 1.0 } else { 0.0 });
        if opacity <= 0.0 {
            continue;
        }
        let mask = if i > base { &shadows } else { &burnt };
        let over = develop(load(i + 1)?, &control(i), &mask.d);
        for c in 0..3 {
            for (v, (&o, &m)) in view[c].d.iter_mut().zip(over[c].d.iter().zip(&mask.d)) {
                *v += (o - *v) * (opacity * m).clamp(0.0, 1.0);
            }
        }
    }
    // what stands in the shade is lit by the blue sky alone, and no layer's one balance reaches it: its blue is taken
    // out there, as a photographer paints it out on a colour layer
    let far_file = cache.join(format!("{photo}.far.png"));
    let far = if far_file.is_file() {
        let m = image::open(far_file)?.into_luma8();
        let (fw, fh) = (m.width() as usize, m.height() as usize);
        let far = sized(Plane::from_vec(fw, fh, m.into_raw().into_iter().map(|v| v as f32 / 255.0).collect()), w, h);
        Plane::from_fn(bw, bh, |x, y| far.d[at(x, y)])
    } else {
        Plane::new(bw, bh, 1.0)
    };
    for i in 0..bw * bh {
        let [r, g, b] = [view[0].d[i], view[1].d[i], view[2].d[i]];
        if b <= r {
            continue;
        }
        let shade = shadows.d[i].max(1.0 - far.d[i]);
        let k = shade * ((b - r) / b.max(1e-5) * 8.0).min(1.0) * SHADE_NEUTRAL;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        for (c, v) in [r, g, b].into_iter().enumerate() {
            view[c].d[i] = v + (luma - v) * k;
        }
    }
    for c in 0..3 {
        for y in 0..bh {
            for x in 0..bw {
                let (i, to) = (y * bw + x, at(x, y));
                out[c].d[to] += (view[c].d[i] - out[c].d[to]) * glass.d[i] * base_opacity;
            }
        }
    }
    // a thing seen through the glass (most of its outline lies in it) keeps its own settings on the new view
    let through: Vec<(String, Plane)> = masks
        .iter()
        .filter(|m| settings.objects.contains_key(&m.0) && m.0 != "window glass")
        .map(|m| (m.0.clone(), sized(m.1.clone(), w, h)))
        .filter(|m| {
            let (inside, all) = (0..bw * bh).fold((0.0f64, 0.0f64), |s, i| {
                let a = m.1.d[at(i % bw, i / bw)];
                (s.0 + (a * glass.d[i]) as f64, s.1 + a as f64)
            });
            all > 0.0 && inside > 0.7 * m.1.d.iter().map(|&a| a as f64).sum::<f64>()
        })
        .collect();
    crate::adjust::lay_objects(out, None, &through, settings);
    unwash(out, &file(cache, photo, 1, small), &glass, place)
}
