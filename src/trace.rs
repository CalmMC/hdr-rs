//! Precise outlines. The room model says what each thing is and roughly where; MobileSAM, which only traces outlines,
//! is then pointed at it and draws its edge. A thing it traces very differently keeps the rough outline.

use crate::img::{gauss, resize_area, resize_linear, Plane, Rgb};
use crate::objects::{follow_colour, Object};
use anyhow::{Context, Result};
use rayon::prelude::*;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::segment_anything::sam::{Sam, IMAGE_SIZE};
use std::path::Path;

const AGREE: f32 = 0.45; // overlap with the rough outline a tracing needs to be believed
const INSIDE_POINTS: usize = 6;
const OUTSIDE_POINTS: usize = 4;
/// Stuff without an outline of its own is left as the room model saw it; it gets what the traced things leave.
const UNTRACED: [&str; 4] = ["wall", "ceiling", "floor", "everything else"];

/// The tracer, loaded once, from `models/mask-tracer` beside or above the program.
pub fn shared() -> Option<&'static Tracer> {
    static ONE: std::sync::OnceLock<Option<Tracer>> = std::sync::OnceLock::new();
    ONE.get_or_init(|| {
        let exe = std::env::current_exe().ok().filter(|_| !cfg!(test))?;
        let file = exe.ancestors().skip(1).map(|a| a.join("models").join("mask-tracer").join("mobile_sam-tiny-vitt.safetensors")).find(|f| f.is_file())?;
        let load = || -> Result<Tracer> {
            // SAFETY: the weights file is only read, and nothing changes it while the program runs.
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(std::slice::from_ref(&file), DType::F32, &Device::Cpu)? };
            let card = crate::gpu::shared().and_then(|gpu| {
                crate::trace_gpu::Encoder::load(gpu, &file).map_err(|e| eprintln!("mask tracer reads pictures on the processor: {e:#}")).ok()
            });
            Ok(Tracer { sam: Sam::new_tiny(vb)?, card })
        };
        load().map_err(|e| eprintln!("mask tracer not used: {e:#}")).ok()
    })
    .as_ref()
}

/// MobileSAM; its picture reader also on the graphics card when there is one.
pub struct Tracer {
    sam: Sam,
    card: Option<crate::trace_gpu::Encoder>,
}

impl Tracer {
    /// Features of a picture given as three planes of values from 0 to 255.
    fn read(&self, data: Vec<f32>, w: usize, h: usize) -> Result<Tensor> {
        if let Some(card) = &self.card {
            match card.features(&data, w, h) {
                Ok(f) => return Ok(Tensor::from_vec(f, (1, 256, 64, 64), &Device::Cpu)?),
                Err(e) => eprintln!("mask tracer failed on the graphics card, using the processor: {e:#}"),
            }
        }
        Ok(self.sam.embeddings(&Tensor::from_vec(data, (3, h, w), &Device::Cpu)?)?)
    }
}

fn is_stuff(o: &Object) -> bool {
    UNTRACED.iter().any(|n| o.name.strip_prefix(n).is_some_and(|rest| rest.is_empty() || rest.trim().parse::<u32>().is_ok()))
}

/// A part of the picture the tracer has looked at.
struct Look {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    scale: f32,
    embedding: Tensor,
}

/// Distance of every place in `inside` to the nearest place outside it (two sweeps; the border counts as outside).
fn depth(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut d: Vec<f32> = inside.iter().map(|&i| if i { 1e9 } else { 0.0 }).collect();
    for pass in 0..2 {
        for k in 0..w * h {
            let i = if pass == 0 { k } else { w * h - 1 - k };
            let (x, y) = (i % w, i / w);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                d[i] = d[i].min(1.0);
                continue;
            }
            let (dx, dy): (usize, usize) = if pass == 0 { (i - 1, i - w) } else { (i + 1, i + w) };
            d[i] = d[i].min(d[dx] + 1.0).min(d[dy] + 1.0);
        }
    }
    d
}

/// Points spread over the places with the highest `score`, each as far from the others as it can be.
fn spread(score: &[f32], w: usize, count: usize) -> Vec<(usize, usize)> {
    let candidates: Vec<usize> = (0..score.len()).step_by(7).filter(|&i| score[i] > 0.0).collect();
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    while chosen.len() < count {
        let value = |i: usize| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let near = chosen.iter().map(|&(a, b)| (a as f32 - x).hypot(b as f32 - y)).fold(f32::MAX, f32::min);
            (score[i] * 3.0).min(near)
        };
        let Some(best) = candidates.iter().copied().max_by(|&a, &b| value(a).total_cmp(&value(b))) else { break };
        if !chosen.is_empty() && value(best) < 4.0 {
            break;
        }
        chosen.push((best % w, best / w));
    }
    chosen
}

fn look(sam: &Tracer, rgb: &Rgb, x0: usize, y0: usize, w: usize, h: usize) -> Result<Look> {
    let scale = IMAGE_SIZE as f32 / w.max(h) as f32;
    let (sw, sh) = (((w as f32 * scale).round() as usize).min(IMAGE_SIZE), ((h as f32 * scale).round() as usize).min(IMAGE_SIZE));
    let mut data = Vec::with_capacity(3 * sw * sh);
    for p in rgb {
        let cut = Plane::from_fn(w, h, |x, y| p.d[(y0 + y) * p.w + x0 + x]);
        data.extend(resize_linear(&cut, sw, sh).d.iter().map(|v| v.clamp(0.0, 1.0) * 255.0));
    }
    Ok(Look { x0, y0, w, h, scale, embedding: sam.read(data, sw, sh)? })
}

/// The tracing of one object: its mask over the whole picture, or nothing if it disagrees with the rough one.
fn one(sam: &Tracer, looks: &[Look], object: &Object, bare: &Plane) -> Result<Option<Plane>> {
    let (w, h) = (object.mask.w, object.mask.h);
    let inside: Vec<bool> = object.mask.d.iter().map(|&v| v > 0.5).collect();
    let mut r = [h, w, 0, 0];
    for (i, _) in inside.iter().enumerate().filter(|p| *p.1) {
        r = [r[0].min(i / w), r[1].min(i % w), r[2].max(i / w + 1), r[3].max(i % w + 1)];
    }
    if r[2] == 0 {
        return Ok(None);
    }
    // the closest look that holds the whole object with room around it
    let margin = 8;
    let holds = |l: &&Look| {
        r[1] >= l.x0 + margin * (l.x0 > 0) as usize && r[3] + margin * (l.x0 + l.w < w) as usize <= l.x0 + l.w
            && r[0] >= l.y0 + margin * (l.y0 > 0) as usize && r[2] + margin * (l.y0 + l.h < h) as usize <= l.y0 + l.h
    };
    let view = looks.iter().filter(holds).min_by_key(|l| l.w * l.h).context("no look holds the object")?;
    let deep = depth(&inside, w, h);
    let outside: Vec<bool> = inside.iter().map(|&i| !i).collect();
    let away = depth(&outside, w, h);
    let near = |i: usize| {
        let (x, y) = (i % w, i / w);
        x >= view.x0 && x < view.x0 + view.w && y >= view.y0 && y < view.y0 + view.h && (14.0..70.0).contains(&away[i]) && bare.d[i] > 0.85
    };
    let ring: Vec<f32> = (0..w * h).map(|i| if near(i) { away[i] } else { 0.0 }).collect();
    let point = |(x, y): (usize, usize), yes: bool| (((x - view.x0) as f64 + 0.5) / view.w as f64, ((y - view.y0) as f64 + 0.5) / view.h as f64, yes);
    let mut points: Vec<(f64, f64, bool)> = spread(&deep, w, INSIDE_POINTS).into_iter().map(|p| point(p, true)).collect();
    if points.is_empty() {
        return Ok(None);
    }
    points.extend(spread(&ring, w, OUTSIDE_POINTS).into_iter().map(|p| point(p, false)));
    let (sh, sw) = (((view.h as f32 * view.scale).round() as usize).min(IMAGE_SIZE), ((view.w as f32 * view.scale).round() as usize).min(IMAGE_SIZE));
    let (masks, ratings) = sam.sam.forward_for_embeddings(&view.embedding, sh, sw, &points, true)?;
    let (_, n, mh, mw) = masks.dims4()?;
    let ratings: Vec<f32> = ratings.flatten_all()?.to_vec1()?;
    let mut best: Option<(f32, Plane)> = None;
    for k in 0..n {
        let logits: Vec<f32> = masks.i((0, k))?.flatten_all()?.to_vec1()?;
        // the low-resolution mask covers the padded square the tracer works in; keep the part with the picture
        let (cw, ch) = ((mw * sw).div_ceil(IMAGE_SIZE), (mh * sh).div_ceil(IMAGE_SIZE));
        let cut = Plane::from_fn(cw, ch, |x, y| logits[y * mw + x]);
        let (fw, fh) = ((cw as f32 * IMAGE_SIZE as f32 / mw as f32 / view.scale).round() as usize, (ch as f32 * IMAGE_SIZE as f32 / mh as f32 / view.scale).round() as usize);
        let up = resize_linear(&cut, fw, fh);
        let mut full = Plane::new(w, h, 0.0);
        for y in 0..view.h.min(fh) {
            for x in 0..view.w.min(fw) {
                full.d[(view.y0 + y) * w + view.x0 + x] = 1.0 / (1.0 + (-up.d[y * fw + x]).exp());
            }
        }
        let (mut both, mut any) = (0usize, 0usize);
        for (i, &v) in full.d.iter().enumerate() {
            let a = v > 0.5;
            both += (a && inside[i]) as usize;
            any += (a || inside[i]) as usize;
        }
        let overlap = both as f32 / any.max(1) as f32;
        let worth = overlap + 0.5 * ratings.get(k).copied().unwrap_or(0.0);
        if overlap >= AGREE && best.as_ref().is_none_or(|b| worth > b.0) {
            best = Some((worth, full));
        }
    }
    Ok(best.map(|b| b.1))
}

/// The outline of something the user or an assistant points at: a box around it, or one spot on it (a box without
/// size), in shares of the picture's width and height. None when nothing sensible is found there.
pub fn outline(sam: &Tracer, rgb: &Rgb, place: [f32; 4]) -> Result<Option<Plane>> {
    let (w, h) = (rgb[0].w, rgb[0].h);
    let at = |v: f32, size: usize| v.clamp(0.0, 1.0) * (size - 1) as f32;
    let (left, right) = (at(place[0].min(place[2]), w), at(place[0].max(place[2]), w));
    let (top, bottom) = (at(place[1].min(place[3]), h), at(place[1].max(place[3]), h));
    let boxed = right - left >= 6.0 && bottom - top >= 6.0;
    let (cx, cy) = ((left + right) / 2.0, (top + bottom) / 2.0);
    // a closer look around the place, with room to see where the thing ends
    let (half_w, half_h) = if boxed { ((right - left) * 0.85, (bottom - top) * 0.85) } else { (w as f32 * 0.25, w as f32 * 0.25) };
    let (x0, y0) = ((cx - half_w).max(0.0) as usize, (cy - half_h).max(0.0) as usize);
    let (cw, ch) = (((cx + half_w).ceil() as usize + 1).min(w) - x0, ((cy + half_h).ceil() as usize + 1).min(h) - y0);
    let view = look(sam, rgb, x0, y0, cw, ch)?;
    let point = |x: f32, y: f32, yes: bool| (((x - x0 as f32 + 0.5) / cw as f32) as f64, ((y - y0 as f32 + 0.5) / ch as f32) as f64, yes);
    let mut points = vec![point(cx, cy, true)];
    if boxed {
        let (dx, dy) = ((right - left) * 0.22, (bottom - top) * 0.22);
        points.extend([(-dx, 0.0), (dx, 0.0), (0.0, -dy), (0.0, dy)].map(|(x, y)| point(cx + x, cy + y, true)));
        // halfway between each side of the box and the edge of the look is something else
        let (near_x, near_y, far_x, far_y) = (x0 as f32, y0 as f32, (x0 + cw - 1) as f32, (y0 + ch - 1) as f32);
        for (gap, x, y) in [(left - near_x, (left + near_x) / 2.0, cy), (far_x - right, (right + far_x) / 2.0, cy), (top - near_y, cx, (top + near_y) / 2.0), (far_y - bottom, cx, (bottom + far_y) / 2.0)] {
            if gap > 6.0 {
                points.push(point(x, y, false));
            }
        }
    }
    let (sh, sw) = (((ch as f32 * view.scale).round() as usize).min(IMAGE_SIZE), ((cw as f32 * view.scale).round() as usize).min(IMAGE_SIZE));
    let (masks, ratings) = sam.sam.forward_for_embeddings(&view.embedding, sh, sw, &points, true)?;
    let (_, n, mh, mw) = masks.dims4()?;
    let ratings: Vec<f32> = ratings.flatten_all()?.to_vec1()?;
    let within = |x: usize, y: usize| (x as f32) >= left && (x as f32) <= right && (y as f32) >= top && (y as f32) <= bottom;
    let mut best: Option<(f32, Plane)> = None;
    for k in 0..n {
        let logits: Vec<f32> = masks.i((0, k))?.flatten_all()?.to_vec1()?;
        let (lw, lh) = ((mw * sw).div_ceil(IMAGE_SIZE), (mh * sh).div_ceil(IMAGE_SIZE));
        let cut = Plane::from_fn(lw, lh, |x, y| logits[y * mw + x]);
        let (fw, fh) = ((lw as f32 * IMAGE_SIZE as f32 / mw as f32 / view.scale).round() as usize, (lh as f32 * IMAGE_SIZE as f32 / mh as f32 / view.scale).round() as usize);
        let up = resize_linear(&cut, fw, fh);
        let mut full = Plane::new(w, h, 0.0);
        for y in 0..ch.min(fh) {
            for x in 0..cw.min(fw) {
                full.d[(y0 + y) * w + x0 + x] = 1.0 / (1.0 + (-up.d[y * fw + x]).exp());
            }
        }
        let (mut area, mut inside) = (0usize, 0usize);
        for (i, _) in full.d.iter().enumerate().filter(|p| *p.1 > 0.5) {
            area += 1;
            inside += within(i % w, i / w) as usize;
        }
        if area < 16 {
            continue;
        }
        let rating = ratings.get(k).copied().unwrap_or(0.0);
        let worth = if boxed {
            // it should lie in the box and fill a good part of it
            let size = (right - left) * (bottom - top);
            if (inside as f32) < 0.75 * area as f32 {
                continue;
            }
            inside as f32 / (size + (area - inside) as f32) + 0.5 * rating
        } else {
            if full.d[cy as usize * w + cx as usize] <= 0.5 || area * 10 > cw * ch * 9 {
                continue;
            }
            rating
        };
        if best.as_ref().is_none_or(|b| worth > b.0) {
            best = Some((worth, full));
        }
    }
    Ok(best.map(|(_, mut found)| {
        if boxed {
            let slack = 0.03 * (right - left).max(bottom - top);
            for (i, v) in found.d.iter_mut().enumerate() {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                if x < left - slack || x > right + slack || y < top - slack || y > bottom + slack {
                    *v = 0.0;
                }
            }
        }
        follow_colour(rgb, &found, (w / 400).max(2), 2e-4).map(|v| ((v - 0.5) * 1.6 + 0.5).clamp(0.0, 1.0))
    }))
}

/// Trace every object that has an outline, then give the stuff behind them what they leave.
pub fn refine(sam: &Tracer, rgb: &Rgb, objects: &mut [Object], store: &Path, newer_than: &Path) -> Result<()> {
    let _t = crate::prof::span("stage object trace");
    let (w, h) = (rgb[0].w, rgb[0].h);
    let n = objects.len();
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if let (Some(kept), Some(base)) = (made(store), made(newer_than))
        && kept > base
        && let Ok(im) = image::open(store).map(|i| i.into_luma8())
        && (im.width() as usize, im.height() as usize) == (w, h * n)
    {
        for (o, c) in objects.iter_mut().zip(im.into_raw().chunks(w * h)) {
            o.mask = Plane::from_vec(w, h, c.iter().map(|&v| v as f32 / 255.0).collect());
        }
        return Ok(());
    }
    // the whole picture, and four parts for the smaller things
    let (cw, ch) = (w * 3 / 5, h * 3 / 5);
    let mut looks = vec![look(sam, rgb, 0, 0, w, h)?];
    for (x0, y0) in [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)] {
        looks.push(look(sam, rgb, x0, y0, cw, ch)?);
    }
    let bare = objects.iter().filter(|o| is_stuff(o) && !o.name.starts_with("everything")).fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, f32::max));
    let mut taken = Plane::new(w, h, 0.0);
    // the tracings do not depend on each other; they are applied in the objects' order, so the result is the same
    let tracings: Vec<Option<Plane>> = objects.par_iter().map(|o| if is_stuff(o) { Ok(None) } else { one(sam, &looks, o, &bare) }).collect::<Result<_>>()?;
    for (o, traced) in objects.iter_mut().zip(tracings).filter(|p| !is_stuff(p.0)) {
        if let Some(traced) = traced {
            // no further from the rough outline than its own uncertainty, then settled onto the picture's edges
            let reach = gauss(&resize_area(&o.mask, w / 4, h / 4), w as f32 / 140.0);
            let reach = resize_linear(&reach, w, h);
            let held = traced.zip(&reach, |t, r| t * (r * 40.0).min(1.0));
            o.mask = follow_colour(rgb, &held, (w / 400).max(2), 2e-4).map(|v| ((v - 0.5) * 1.6 + 0.5).clamp(0.0, 1.0));
        }
        taken = taken.zip(&o.mask, f32::max);
    }
    for o in objects.iter_mut().filter(|o| is_stuff(o)) {
        o.mask = o.mask.zip(&taken, |m, t| m * (1.0 - t));
    }
    // where a tracing drew back from the rough outline nothing may claim the place any more: it goes to the rest
    let claimed = objects.iter().filter(|o| o.name != "everything else").fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, |a, b| a + b));
    for o in objects.iter_mut().filter(|o| o.name == "everything else") {
        o.mask = claimed.map(|v| (1.0 - v).clamp(0.0, 1.0));
    }
    let bytes: Vec<u8> = objects.iter().flat_map(|o| o.mask.d.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
    image::save_buffer(store, &bytes, w as u32, (h * n) as u32, image::ColorType::L8)?;
    // hand on exactly what was saved, so a rerun from the cache gives the same picture
    for (o, c) in objects.iter_mut().zip(bytes.chunks(w * h)) {
        o.mask = Plane::from_vec(w, h, c.iter().map(|&v| v as f32 / 255.0).collect());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The card must read a picture as the reference code does. Skipped where the model is not installed.
    #[test]
    fn the_card_reads_like_the_processor() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("mask-tracer").join("mobile_sam-tiny-vitt.safetensors");
        if !file.is_file() {
            return;
        }
        let card = crate::trace_gpu::Encoder::load(crate::gpu::init().unwrap(), &file).unwrap();
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[file], DType::F32, &Device::Cpu).unwrap() };
        let sam = Sam::new_tiny(vb).unwrap();
        let (w, h) = (1024, 683);
        let data: Vec<f32> = (0..3 * w * h).map(|i| (((i % w) / 61 + (i / w) / 47) % 5) as f32 * 50.0 + (i % 13) as f32).collect();
        let fast = card.features(&data, w, h).unwrap();
        let reference: Vec<f32> = sam.embeddings(&Tensor::from_vec(data, (3, h, w), &Device::Cpu).unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(fast.len(), reference.len());
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = fast.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 0.01 * scale, "features differ by {worst} of {scale}");
    }
}
