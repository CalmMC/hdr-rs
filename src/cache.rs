//! Layer cache: the developed base image and window mask of every bracket, so that changes to the finishing look do not
//! redo merging, tone mapping, geometry and enhancement; and the merged radiance of every bracket, so that changes to
//! window detection and the rest of development do not reread the originals.
//! Both are stored uncompressed: compressing tens of megapixels costs more than reading the extra bytes.

use crate::Developed;
use crate::img::{Plane, Rgb};
use crate::io::Shot;
use crate::settings::Settings;
use anyhow::{ensure, Context, Result};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use serde_json::json;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::path::Path;

/// Code that shapes the cached base image: editing any of it invalidates the cache.
const CODE: [&str; 17] = [
    include_str!("filter.wgsl"),
    include_str!("response.rs"),
    include_str!("panes.rs"),
    include_str!("color.rs"),
    include_str!("demosaic.wgsl"),
    include_str!("enhance.rs"),
    include_str!("geometry.rs"),
    include_str!("gpu.rs"),
    include_str!("img.rs"),
    include_str!("io.rs"),
    include_str!("merge.rs"),
    include_str!("settings.rs"),
    include_str!("tone.rs"),
    include_str!("glass.rs"), include_str!("quad.rs"),
    include_str!("segment.rs"),
    include_str!("warp.wgsl"),
];

/// Code that shapes the merged radiance.
const MERGE_CODE: [&str; 9] = [
    include_str!("align.rs"),
    include_str!("merge.wgsl"),
    include_str!("color.rs"),
    include_str!("demosaic.wgsl"),
    include_str!("gpu.rs"),
    include_str!("img.rs"),
    include_str!("io.rs"),
    include_str!("merge.rs"),
    include_str!("response.rs"),
];

/// Code that shapes what is measured on a developed photo for the set's targets.
const LOOK_CODE: [&str; 4] = [include_str!("finish.rs"), include_str!("masks.rs"), include_str!("color.rs"), include_str!("img.rs")];

/// Whether the room is tiled, and its walls' colour and lightness.
pub type Looked = (bool, Option<(f32, f32, f32)>);

/// What was measured on a developed photo: read back while the developed file, the set targets and the measuring code
/// are all unchanged, so a run does not reread every full-size photo just to set its targets.
pub fn looked(dir: &Path, name: &str, small: bool, inputs: [f32; 4], measure: impl FnOnce() -> Result<Looked>) -> Result<Looked> {
    let tag = if small { ".small" } else { "" };
    let base = std::fs::metadata(dir.join(format!("{name}.base{tag}.bin")))?;
    let mut h = DefaultHasher::new();
    LOOK_CODE.hash(&mut h);
    (base.len(), base.modified()?).hash(&mut h);
    inputs.map(f32::to_bits).hash(&mut h);
    let key = format!("{:016x}", h.finish());
    let path = dir.join(format!("{name}.looked{tag}.json"));
    if let Some((kept, result)) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<(String, Looked)>(&b).ok())
        && kept == key
    {
        return Ok(result);
    }
    let result = measure()?;
    std::fs::write(&path, serde_json::to_vec(&(key, result))?)?;
    Ok(result)
}

/// Pixels converted per task.
const CHUNK: usize = 1 << 16;

pub struct Meta {
    pub stats: (f32, f32),
}

fn hash_files(h: &mut DefaultHasher, frames: &[Shot]) -> Result<()> {
    for f in frames {
        let m = std::fs::metadata(&f.path).with_context(|| format!("stat {}", f.path.display()))?;
        f.path.hash(h);
        m.len().hash(h);
        m.modified()?.hash(h);
    }
    Ok(())
}

pub fn key(frames: &[Shot], set: &Settings) -> Result<String> {
    let mut h = DefaultHasher::new();
    CODE.hash(&mut h);
    format!("{set:?}").hash(&mut h);
    hash_files(&mut h, frames)?;
    Ok(format!("{:016x}", h.finish()))
}

/// The merged radiance of a bracket: read from the cache, or made by `compute` and stored. Half floats keep the whole
/// range of a bracket in half the space; a fresh result is rounded the same way, so both give the same photo.
pub fn merged(dir: &Path, name: &str, frames: &[Shot], fresh: bool, compute: impl FnOnce() -> Result<Rgb>) -> Result<Rgb> {
    let mut h = DefaultHasher::new();
    MERGE_CODE.hash(&mut h);
    hash_files(&mut h, frames)?;
    let key = h.finish();
    let path = dir.join(format!("{name}.merged.bin"));
    if !fresh
        && let Ok((k, w, h, data)) = read_blob::<f16>(&path, 3)
        && k == key
    {
        let _t = crate::prof::span("stage read merged");
        return Ok(std::array::from_fn(|c| {
            let mut out = vec![0f32; w * h];
            out.par_chunks_mut(CHUNK).zip(data[c * w * h..(c + 1) * w * h].par_chunks(CHUNK)).for_each(|(o, i)| i.convert_to_f32_slice(o));
            Plane::from_vec(w, h, out)
        }));
    }
    let mut rgb = compute()?;
    let _t = crate::prof::span("stage store merged");
    let (w, h) = (rgb[0].w, rgb[0].h);
    let mut data = vec![f16::ZERO; w * h * 3];
    for (c, plane) in rgb.iter_mut().enumerate() {
        let part = &mut data[c * w * h..(c + 1) * w * h];
        part.par_chunks_mut(CHUNK).zip(plane.d.par_chunks_mut(CHUNK)).for_each(|(o, i)| {
            o.convert_from_f32_slice(i);
            o.convert_to_f32_slice(i);
        });
    }
    // a cache that cannot be written (full disk) only costs time later
    if let Err(e) = write_blob(&path, key, w, h, &data) {
        eprintln!("merge cache not written for {name}: {e:#}");
    }
    Ok(rgb)
}

/// A file of key, width, height and `channels * width * height` numbers.
fn write_blob<T: bytemuck::Pod>(path: &Path, key: u64, w: usize, h: usize, data: &[T]) -> Result<()> {
    let part = path.with_extension("part");
    let mut f = std::fs::File::create(&part)?;
    f.write_all(bytemuck::cast_slice(&[key, w as u64, h as u64]))?;
    f.write_all(bytemuck::cast_slice(data))?;
    drop(f);
    std::fs::rename(&part, path)?; // a half-written file is never read
    Ok(())
}

fn read_blob<T: bytemuck::Pod>(path: &Path, channels: usize) -> Result<(u64, usize, usize, Vec<T>)> {
    let mut f = std::fs::File::open(path).with_context(|| format!("read {}", path.display()))?;
    let mut head = [0u64; 3];
    f.read_exact(bytemuck::cast_slice_mut(&mut head))?;
    let (w, h) = (head[1] as usize, head[2] as usize);
    let n = channels * w * h;
    ensure!(f.metadata()?.len() == (24 + n * size_of::<T>()) as u64, "damaged cache file {}", path.display());
    let mut data = vec![T::zeroed(); n];
    f.read_exact(bytemuck::cast_slice_mut(&mut data))?;
    Ok((head[0], w, h, data))
}

pub fn meta(dir: &Path, name: &str, key: &str, layers: bool) -> Option<Meta> {
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.json"))).ok()?).ok()?;
    let here = |e: &str| dir.join(format!("{name}{e}")).exists();
    if j["key"].as_str() != Some(key) || !here(".base.bin") || !here(".window.png") || (layers && !(here(".room.bin") && here(".balcony.bin") && here(".background.bin") && here(".far.png"))) {
        return None;
    }
    Some(Meta { stats: (j["p75"].as_f64()? as f32, j["chroma"].as_f64()? as f32) })
}

pub fn store_image(path: &Path, rgb: &Rgb) -> Result<()> {
    let (w, h) = (rgb[0].w, rgb[0].h);
    let mut buf = vec![0u16; w * h * 3];
    buf.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        for c in 0..3 {
            px[c] = (rgb[c].d[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        }
    });
    write_blob(path, 0, w, h, &buf)
}

pub fn load_image(path: &Path) -> Result<Rgb> {
    let (_, w, h, raw) = read_blob::<u16>(path, 3)?;
    Ok(std::array::from_fn(|c| Plane::from_vec(w, h, raw.par_chunks(3).map(|p| p[c] as f32 / 65535.0).collect())))
}

pub fn store(dir: &Path, name: &str, key: &str, d: &Developed, stats: (f32, f32)) -> Result<Meta> {
    let record = dir.join(format!("{name}.json"));
    let _ = std::fs::remove_file(&record); // written last, so a half-written entry is never used
    store_image(&dir.join(format!("{name}.base.bin")), &d.rgb)?;
    for (i, kind) in LAYERS.into_iter().enumerate() {
        let path = dir.join(format!("{name}.{kind}.bin"));
        match &d.layers {
            Some((images, _)) => store_image(&path, &images[i])?,
            None => drop(std::fs::remove_file(path)), // layers of an older development would not match
        }
    }
    let far = dir.join(format!("{name}.far.png"));
    match &d.layers {
        Some((_, plane)) => crate::io::save_mask(&far, plane)?,
        None => drop(std::fs::remove_file(far)),
    }
    crate::io::save_mask(&dir.join(format!("{name}.window.png")), &d.window)?;
    let g = &d.geometry;
    let j = json!({ "key": key, "p75": stats.0, "chroma": stats.1,
                    "pitch": g.pitch, "roll": g.roll, "zoom": g.zoom, "lines": g.lines });
    std::fs::write(record, serde_json::to_string_pretty(&j)?)?;
    Ok(Meta { stats })
}

const LAYERS: [&str; 3] = ["room", "balcony", "background"];

/// The room, balcony and background exposures of a photo, and how much of each place is background.
pub fn load_layers(dir: &Path, name: &str) -> Result<([Rgb; 3], Plane)> {
    let _t = crate::prof::span("stage read layers");
    // side by side: the disk reads several files at once much faster than one after another
    let images: Vec<Rgb> = LAYERS.into_par_iter().map(|kind| load_image(&dir.join(format!("{name}.{kind}.bin")))).collect::<Result<_>>()?;
    let images: [Rgb; 3] = images.try_into().ok().context("three layers")?;
    let far = image::open(dir.join(format!("{name}.far.png")))?.into_luma8();
    let far = Plane::from_vec(images[0][0].w, images[0][0].h, far.into_raw().into_iter().map(|v| v as f32 / 255.0).collect());
    Ok((images, far))
}

/// A picture with one mask beside it, kept exactly.
pub fn write_picture(path: &Path, rgb: &Rgb, mask: &Plane) -> Result<()> {
    let data: Vec<f32> = rgb.iter().chain([mask]).flat_map(|p| p.d.iter().copied()).collect();
    write_blob(path, 0, mask.w, mask.h, &data)
}

pub fn read_picture(path: &Path) -> Result<(Rgb, Plane)> {
    let (_, w, h, data) = read_blob::<f32>(path, 4)?;
    let plane = |c: usize| Plane::from_vec(w, h, data[c * w * h..(c + 1) * w * h].to_vec());
    Ok((std::array::from_fn(plane), plane(3)))
}

/// The preview pipeline: the small copy of one developed picture and its mask, made from the full-size ones only
/// when those are newer. Drafts then never read the full-size files again.
fn small(dir: &Path, name: &str, kind: &str, full: impl FnOnce() -> Result<(Rgb, Plane)>) -> Result<(Rgb, Plane)> {
    let path = dir.join(format!("{name}.{kind}.small.bin"));
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if let (Some(kept), Some(source)) = (made(&path), made(&dir.join(format!("{name}.json"))))
        && kept >= source
        && let Ok(found) = read_picture(&path)
    {
        return Ok(found);
    }
    let (rgb, mask) = full()?;
    let (rgb, mask): (Rgb, Plane) = (std::array::from_fn(|c| crate::shrink(&rgb[c])), crate::shrink(&mask));
    if let Err(e) = write_picture(&path, &rgb, &mask) {
        eprintln!("preview copy not written for {name}: {e:#}");
    }
    Ok((rgb, mask))
}

pub fn load_small(dir: &Path, name: &str) -> Result<(Rgb, Plane)> {
    small(dir, name, "base", || load(dir, name))
}

pub fn load_layers_small(dir: &Path, name: &str) -> Result<([Rgb; 3], Plane)> {
    let mut full = None;
    let mut images = Vec::new();
    let mut far = None;
    for (i, kind) in LAYERS.into_iter().enumerate() {
        let (rgb, mask) = small(dir, name, kind, || {
            if full.is_none() {
                full = Some(load_layers(dir, name)?);
            }
            let (images, far) = full.as_ref().context("layers")?;
            Ok((images[i].clone(), far.clone()))
        })?;
        images.push(rgb);
        far = Some(mask);
    }
    let images: [Rgb; 3] = images.try_into().ok().context("three layers")?;
    Ok((images, far.context("three layers")?))
}

pub fn load(dir: &Path, name: &str) -> Result<(Rgb, Plane)> {
    let _t = crate::prof::span("stage read base");
    let rgb = load_image(&dir.join(format!("{name}.base.bin")))?;
    let m = image::open(dir.join(format!("{name}.window.png")))?.into_luma8();
    let window = Plane::from_vec(rgb[0].w, rgb[0].h, m.into_raw().into_iter().map(|v| v as f32 / 255.0).collect());
    Ok((rgb, window))
}
