//! Reading photos (ARW / JPEG, read-only), grouping them into exposure brackets and writing results.

use crate::gpu::Gpu;
use crate::img::{Plane, Rgb};
use anyhow::{anyhow, bail, Context, Result};
use rawler::imgop::xyz::Illuminant;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Shot {
    pub path: PathBuf,
    pub ev: f32,
    pub focal35: f32,
    pub orientation: u32,
    /// Size of the picture, for the memory it will need.
    pub pixels: u64,
    taken: String,
    /// how long the shutter was open, in seconds
    open: f64,
    lens_key: (String, String),
    /// no camera data at all (a picture that was sent or re-saved): a photo of its own, never part of a bracket
    bare: bool,
}

impl Shot {
    /// Focal length the lens reported, in millimetres.
    pub fn focal(&self) -> Option<f32> {
        self.lens_key.1.split_whitespace().next()?.parse().ok()
    }

    pub fn read(path: &Path) -> Result<Shot> {
        use exif::{In, Tag, Value};
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let data = match exif::Reader::new().read_from_container(&mut std::io::BufReader::new(file)) {
            Ok(data) => data,
            Err(_) if matches!(extension(path).as_str(), "jpg" | "jpeg") => return Shot::without_exif(path),
            Err(e) => return Err(e).with_context(|| format!("EXIF of {}", path.display())),
        };
        let field = |t: Tag| data.get_field(t, In::PRIMARY);
        let number = |t: Tag| {
            field(t).and_then(|f| match &f.value {
                Value::Rational(v) => v.first().map(|r| r.to_f64() as f32),
                Value::SRational(v) => v.first().map(|r| r.to_f64() as f32),
                v => v.get_uint(0).map(|u| u as f32),
            })
        };
        let text = |t: Tag| field(t).map(|f| f.display_value().to_string()).unwrap_or_default();
        Ok(Shot {
            path: path.to_path_buf(),
            ev: number(Tag::ExposureBiasValue).unwrap_or(0.0),
            focal35: number(Tag::FocalLengthIn35mmFilm).filter(|&f| f > 0.0).or_else(|| number(Tag::FocalLength)).unwrap_or(16.0),
            pixels: {
                let side = |a: Tag, b: Tag| field(a).or_else(|| field(b)).and_then(|f| f.value.get_uint(0)).map(u64::from);
                match (side(Tag::PixelXDimension, Tag::ImageWidth), side(Tag::PixelYDimension, Tag::ImageLength)) {
                    (Some(w), Some(h)) if w * h > 1_000_000 => w * h,
                    // not stated: take a large camera, so memory is not overrun
                    _ => image::image_dimensions(path).map_or(24_000_000, |(w, h)| w as u64 * h as u64),
                }
            },
            orientation: field(Tag::Orientation).and_then(|f| f.value.get_uint(0)).unwrap_or(1),
            taken: text(Tag::DateTimeOriginal),
            open: data.get_field(Tag::ExposureTime, In::PRIMARY).map_or(0.0, |f| match &f.value {
                Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => v[0].to_f64(),
                _ => 0.0,
            }),
            lens_key: (text(Tag::FNumber), text(Tag::FocalLength)),
            bare: false,
        })
    }

    /// Upright, unexposed-compensated, and seen through a phone's usual wide lens (26 mm on a full frame), which the
    /// straightening needs. No focal length is reported, so no lens profile is applied to it.
    fn without_exif(path: &Path) -> Result<Shot> {
        let (w, h) = image::image_dimensions(path).with_context(|| format!("read {}", path.display()))?;
        Ok(Shot {
            path: path.to_path_buf(),
            ev: 0.0,
            focal35: 26.0,
            orientation: 1,
            pixels: w as u64 * h as u64,
            taken: String::new(),
            open: 0.0,
            lens_key: Default::default(),
            bare: true,
        })
    }

    #[cfg(test)]
    pub fn synthetic(path: PathBuf, ev: f32) -> Shot {
        Shot { path, ev, focal35: 16.0, orientation: 1, pixels: 2_160_000, taken: String::new(), open: 0.0, lens_key: Default::default(), bare: false }
    }

    pub fn is_jpeg(&self) -> bool {
        matches!(extension(&self.path).as_str(), "jpg" | "jpeg")
    }
}

fn extension(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// File names compared with their numbers as numbers: (2) before (10).
fn natural(p: &Path) -> Vec<(u64, String)> {
    let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut out: Vec<(u64, String)> = Vec::new();
    let mut digits = None::<bool>;
    for c in name.chars() {
        let d = c.is_ascii_digit();
        if digits != Some(d) {
            out.push((0, String::new()));
            digits = Some(d);
        }
        let last = out.last_mut().expect("pushed");
        match c.to_digit(10) {
            Some(v) => last.0 = last.0.saturating_mul(10) + v as u64,
            None => last.1.push(c),
        }
    }
    out
}

/// A new bracket starts when an exposure value repeats or the aperture / focal length changes. Frames come back darkest first.
pub fn brackets(folder: &Path) -> Result<Vec<Vec<Shot>>> {
    let mut shots = Vec::new();
    for entry in std::fs::read_dir(folder).with_context(|| format!("read {}", folder.display()))? {
        let path = entry?.path();
        if path.is_file() && matches!(extension(&path).as_str(), "arw" | "jpg" | "jpeg") {
            shots.push(Shot::read(&path)?);
        }
    }
    Ok(group(shots))
}

fn group(mut shots: Vec<Shot>) -> Vec<Vec<Shot>> {
    shots.sort_by_cached_key(|s| (s.taken.clone(), natural(&s.path)));
    let mut groups: Vec<Vec<Shot>> = Vec::new();
    for s in shots {
        match groups.last_mut() {
            Some(g) if !s.bare && !g[0].bare && !g.iter().any(|x| x.ev == s.ev) && g[0].lens_key == s.lens_key && !pause(g.last().expect("group"), &s) => g.push(s),
            _ => groups.push(vec![s]),
        }
    }
    // a frame left on its own among real brackets (the rest of its set was deleted) is not a view of anything
    if groups.iter().any(|g| g.len() > 1) {
        groups.retain(|g| {
            if g.len() == 1 && !g[0].bare {
                println!("left out {}: a single frame that belongs to no bracket", g[0].path.display());
            }
            g.len() > 1 || g[0].bare
        });
    }
    for g in &mut groups {
        g.sort_by(|a, b| a.ev.total_cmp(&b.ev));
    }
    groups
}

/// The seconds of the day a `YYYY:MM:DD HH:MM:SS` time says.
fn seconds(taken: &str) -> Option<(&str, f64)> {
    let (day, time) = taken.split_once(' ')?;
    let mut parts = time.split(':').map(|p| p.parse::<f64>().ok());
    Some((day, parts.next()?? * 3600.0 + parts.next()?? * 60.0 + parts.next()??))
}

/// Whether so long passed between two frames that they cannot be of one bracket: the camera takes one straight after
/// another, so only the two exposures and a moment for saving lie between them.
fn pause(before: &Shot, after: &Shot) -> bool {
    let (Some((day, from)), Some((later, to))) = (seconds(&before.taken), seconds(&after.taken)) else { return false };
    day == later && to - from > before.open + after.open + 20.0
}

/// Name of a bracket: the stem of its first file in natural order.
pub fn bracket_name(g: &[Shot]) -> String {
    let first = g.iter().min_by_key(|s| natural(&s.path)).expect("non-empty bracket");
    first.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// EXIF orientation 1..8 applied to a plane.
fn orient(p: Plane, o: u32) -> Plane {
    let (w, h) = (p.w, p.h);
    let at = |x: usize, y: usize| p.d[y * w + x];
    match o {
        2 => Plane::from_fn(w, h, |x, y| at(w - 1 - x, y)),
        3 => Plane::from_fn(w, h, |x, y| at(w - 1 - x, h - 1 - y)),
        4 => Plane::from_fn(w, h, |x, y| at(x, h - 1 - y)),
        5 => Plane::from_fn(h, w, |x, y| at(y, x)),
        6 => Plane::from_fn(h, w, |x, y| at(y, h - 1 - x)),
        7 => Plane::from_fn(h, w, |x, y| at(w - 1 - y, h - 1 - x)),
        8 => Plane::from_fn(h, w, |x, y| at(w - 1 - y, x)),
        _ => p,
    }
}

/// Linear-light RGB of one frame, 1.0 = sensor clipping.
pub fn decode(gpu: &Gpu, shot: &Shot) -> Result<Rgb> {
    let _t = crate::prof::span("stage decode");
    let rgb = if shot.is_jpeg() { decode_jpeg(&shot.path)? } else { decode_raw(gpu, &shot.path)? };
    Ok(rgb.map(|p| orient(p, shot.orientation)))
}

/// Camera JPEG pixels as stored (interleaved RGB).
pub fn jpeg_bytes(path: &Path) -> Result<image::RgbImage> {
    let _t = crate::prof::span("stage read jpeg");
    Ok(image::open(path).with_context(|| format!("decode {}", path.display()))?.into_rgb8())
}

/// Linear light from camera JPEG pixels through an inverse tone curve, upright.
pub fn jpeg_linear(im: &image::RgbImage, curve: &[f32; 256], orientation: u32) -> Rgb {
    let (w, h) = (im.width() as usize, im.height() as usize);
    let raw = im.as_raw();
    let rgb: Rgb = std::array::from_fn(|c| Plane::from_vec(w, h, raw.par_chunks(3).map(|px| curve[px[c] as usize]).collect()));
    rgb.map(|p| orient(p, orientation))
}

fn decode_jpeg(path: &Path) -> Result<Rgb> {
    let lut: [f32; 256] = std::array::from_fn(|v| crate::color::decode(v as f32 / 255.0));
    Ok(jpeg_linear(&jpeg_bytes(path)?, &lut, 1))
}

fn inverse3(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let cof = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det: f32 = (0..3).map(|c| m[0][c] * cof(0, c)).sum();
    std::array::from_fn(|r| std::array::from_fn(|c| cof(c, r) / det))
}

/// Camera -> linear sRGB, built the way LibRaw does: rows of camera-from-sRGB normalised so that white stays white.
fn camera_matrix(raw: &rawler::RawImage) -> Result<[[f32; 3]; 3]> {
    const XYZ_RGB: [[f32; 3]; 3] = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
    let flat: Vec<f32> = match raw.color_matrix.get(&Illuminant::D65) {
        Some(m) if m.len() >= 9 => m.clone(),
        _ => raw.xyz_to_cam.iter().take(3).flatten().copied().collect(),
    };
    if flat.len() < 9 || flat.iter().all(|&v| v == 0.0) {
        bail!("no colour matrix for {} {}", raw.clean_make, raw.clean_model);
    }
    let mut cam_rgb: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| flat[3 * r + k] * XYZ_RGB[k][c]).sum()));
    for row in &mut cam_rgb {
        let s: f32 = row.iter().sum();
        row.iter_mut().for_each(|v| *v /= s);
    }
    Ok(inverse3(cam_rgb))
}

/// Camera white balance, sRGB primaries, linear, no auto brightening; demosaiced on the GPU.
fn decode_raw(gpu: &Gpu, path: &Path) -> Result<Rgb> {
    let raw = rawler::decode_file(path).map_err(|e| anyhow!("RAW decode {}: {e}", path.display()))?;
    let cfa = match &raw.photometric {
        rawler::rawimage::RawPhotometricInterpretation::Cfa(c) => c.cfa.clone(),
        _ => bail!("{} is not a Bayer RAW", path.display()),
    };
    let area = raw.crop_area.or(raw.active_area).context("RAW without an image area")?;
    let (x0, y0, w, h) = (area.p.x, area.p.y, area.d.w, area.d.h);
    let data = raw.data.as_f32();
    let black = raw.blacklevel.as_bayer_array();
    let white = raw.whitelevel.as_bayer_array();
    let colours: [usize; 4] = std::array::from_fn(|i| cfa.color_at(y0 + i / 2, x0 + i % 2));
    let wb = raw.wb_coeffs;
    let smallest = wb[..3].iter().copied().filter(|v| v.is_finite() && *v > 0.0).fold(f32::MAX, f32::min);
    let mul: [f32; 4] = std::array::from_fn(|i| {
        let c = colours[i];
        let v = if c == 3 && !(wb[3].is_finite() && wb[3] > 0.0) { wb[1] } else { wb[c] };
        v / smallest
    });
    // black/white levels are indexed by the position in the sensor's 2x2 cell
    let cell: [(f32, f32); 4] = std::array::from_fn(|i| {
        let j = ((y0 + i / 2) & 1) * 2 + ((x0 + i % 2) & 1);
        (black[j], mul[i] / (white[j] - black[j]))
    });
    let mut plane = vec![0.0f32; w * h];
    plane.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            let (b, s) = cell[(y & 1) * 2 + (x & 1)];
            *v = ((data[(y0 + y) * raw.width + x0 + x] - b) * s).clamp(0.0, 1.0);
        }
    });
    let m = camera_matrix(&raw)?;
    let mut params = vec![w as u32, h as u32];
    params.extend(colours.map(|c| c as u32));
    params.extend(m.iter().flatten().map(|v| v.to_bits()));
    let out = gpu.run(include_str!("demosaic.wgsl"), &plane, 3 * w * h, &params, ((w as u32).div_ceil(8), (h as u32).div_ceil(8)))?;
    Ok(std::array::from_fn(|c| Plane::from_vec(w, h, out[c * w * h..(c + 1) * w * h].to_vec())))
}

fn to_bytes(rgb: &Rgb) -> image::RgbImage {
    let (w, h) = (rgb[0].w, rgb[0].h);
    let mut buf = vec![0u8; w * h * 3];
    buf.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        for c in 0..3 {
            px[c] = (rgb[c].d[i] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    });
    image::RgbImage::from_raw(w as u32, h as u32, buf).expect("buffer size")
}

pub fn save_jpeg(path: &Path, rgb: &Rgb, quality: u8) -> Result<()> {
    let _t = crate::prof::span("stage save jpeg");
    let mut out = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?);
    let im = to_bytes(rgb);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality).encode_image(&im)?;
    Ok(())
}

pub fn save_mask(path: &Path, m: &Plane) -> Result<()> {
    let buf: Vec<u8> = m.d.par_iter().map(|&v| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8).collect();
    image::GrayImage::from_raw(m.w as u32, m.h as u32, buf).expect("buffer size").save(path)?;
    Ok(())
}

#[cfg(test)]
mod grouping {
    use super::*;

    #[test]
    fn a_long_pause_ends_a_bracket_but_long_shutters_do_not() {
        let shot = |taken: &str, open: f64| Shot { path: "a.arw".into(), ev: 0.0, focal35: 16.0, orientation: 1, pixels: 1, taken: taken.into(), open, lens_key: Default::default(), bare: false };
        assert!(pause(&shot("2026:01:01 13:22:05", 0.025), &shot("2026:01:01 13:24:20", 30.0)));
        assert!(!pause(&shot("2026:01:01 13:24:45", 0.125), &shot("2026:01:01 13:25:15", 30.0)));
        assert!(!pause(&shot("", 0.1), &shot("", 0.1)));
    }

    #[test]
    fn single_photos_are_kept_and_pictures_without_camera_data_never_join_a_bracket() {
        let shot = |name: &str, ev: f32, bare: bool| Shot { bare, ..Shot::synthetic(name.into(), ev) };
        let sizes = |shots| group(shots).iter().map(Vec::len).collect::<Vec<_>>();
        assert_eq!(sizes(vec![shot("1.jpg", 0.0, false)]), [1]);
        assert_eq!(sizes(vec![shot("1.jpg", 0.0, false), shot("2.jpg", 0.0, false)]), [1, 1]);
        // among real brackets a lone camera frame is a leftover, a picture without camera data is not
        let mixed = vec![shot("1.arw", -2.0, false), shot("2.arw", 0.0, false), shot("3.arw", 0.0, false), shot("sent.jpg", 0.0, true)];
        let mut got = sizes(mixed);
        got.sort();
        assert_eq!(got, [1, 2]);
    }
}
