//! Radiance merge of a bracket on the GPU, each frame aligned to the darkest (align.rs, merge.wgsl), and the Sony
//! vignetting correction.

use crate::gpu::Gpu;
use crate::img::{Plane, Rgb};
use crate::io::{self, Shot};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

/// `frames` darkest first.
pub fn merge(gpu: &Gpu, frames: &[Shot]) -> Result<Rgb> {
    let _t = crate::prof::span("stage merge");
    // camera JPEGs: undo the camera's own tone curve, measured from this bracket
    let jpegs = if frames.iter().all(Shot::is_jpeg) {
        Some(frames.par_iter().map(|s| io::jpeg_bytes(&s.path)).collect::<Result<Vec<_>>>()?)
    } else {
        None
    };
    let curve = jpegs.as_ref().map(|images| {
        let samples: Vec<Vec<u8>> = images.iter().map(|im| im.as_raw().iter().step_by(im.as_raw().len() / 60_000 * 3 + 1).copied().collect()).collect();
        let evs: Vec<f32> = frames.iter().map(|s| s.ev).collect();
        crate::response::inverse_curve(&samples, &evs).unwrap_or_else(|| std::array::from_fn(|v| crate::color::decode(v as f32 / 255.0)))
    });
    // each frame is matched to the one before it; the darkest is the reference
    let mut merger = None;
    let mut size = (0, 0);
    let mut previous: Option<crate::align::Small> = None;
    let mut total = crate::align::IDENTITY;
    for (n, shot) in frames.iter().enumerate() {
        let img = match (&jpegs, &curve) {
            (Some(images), Some(curve)) => io::jpeg_linear(&images[n], curve, shot.orientation),
            _ => io::decode(gpu, shot)?,
        };
        let (w, h) = (img[0].w, img[0].h);
        if merger.is_none() {
            (merger, size) = (Some(gpu.merger(w, h)), (w, h));
        }
        ensure!(size == (w, h), "frame sizes differ in one bracket: {}", shot.path.display());
        let gain = (-shot.ev).exp2();
        let small = crate::align::small(&img, gain);
        if let Some(step) = previous.as_ref().and_then(|p| crate::align::between(p, &small, size)) {
            total = crate::align::then(&total, &step);
        }
        previous = Some(small);
        let moved = crate::align::movement(&total, w, h) > 0.0;
        if moved && std::env::var_os("HDR_TIMING").is_some() {
            eprintln!("{}: moved {:.1} px against the darkest frame", shot.path.display(), crate::align::movement(&total, w, h));
        }
        let [r, g, b] = &img;
        merger.as_ref().expect("made above").add([&r.d, &g.d, &b.d], gain, n == 0, moved.then_some(total))?;
    }
    let (w, h) = size;
    let merged = merger.context("a bracket without frames")?.finish()?;
    let mut planes = merged.chunks(w * h).map(|c| Plane::from_vec(w, h, c.to_vec()));
    Ok(std::array::from_fn(|_| planes.next().expect("three planes")))
}

/// Gain by distance from the centre: table[i] / 4096 at i/(n-1) of the half diagonal.
pub fn devignette(hdr: &mut Rgb, table: &[f32]) {
    let (w, h) = (hdr[0].w, hdr[0].h);
    let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
    let corner = cx.hypot(cy);
    for c in hdr.iter_mut() {
        c.d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v *= crate::interp(table, (x as f32 - cx).hypot(y as f32 - cy) / corner) / 4096.0;
            }
        });
    }
}
