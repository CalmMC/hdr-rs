//! The server of the pages (on this computer only). The editing page has sliders over the draft preview held on the
//! graphics card. `Save` keeps the settings for later runs; `Full size` makes the final photo with them. The pictures
//! saved by `--watch` are shown below as they arrive.

use crate::adjust::{self, Held, Settings};
use crate::gui::App;
use crate::objects::Object;
use crate::img::{Plane, Rgb};
use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// The finished picture before the user's adjustments, and its window mask, kept for this window and for full size.
pub fn keep(cache: &Path, name: &str, kind: &str, picture: &Rgb, glass: &Plane) -> Result<()> {
    let glass = if (glass.w, glass.h) == (picture[0].w, picture[0].h) { glass.clone() } else { crate::img::resize_linear(glass, picture[0].w, picture[0].h) };
    crate::cache::write_picture(&cache.join(format!("{name}.{kind}.bin")), picture, &glass)
}

/// Whether the pictures of a photo with one profile (`tag`) are in the cache and newer than its development.
pub fn prepared(cache: &Path, name: &str, tag: &str) -> bool {
    let made = |file: String| std::fs::metadata(cache.join(file)).and_then(|m| m.modified()).ok();
    match (made(format!("{name}.ready{tag}.bin")), made(format!("{name}.preview{tag}.bin"))) {
        (Some(ready), Some(preview)) => {
            ready + std::time::Duration::from_secs(60) >= preview && made(format!("{name}.base.bin")).is_none_or(|base| ready >= base)
        }
        _ => false,
    }
}

/// The preview without a profile, or any there is: enough to trace outlines on.
fn any_preview(cache: &Path, name: &str) -> Result<PathBuf> {
    let plain = cache.join(format!("{name}.preview.bin"));
    if plain.is_file() {
        return Ok(plain);
    }
    let start = format!("{name}.preview@");
    std::fs::read_dir(cache)?.flatten().find(|e| e.file_name().to_string_lossy().starts_with(&start)).map(|e| e.path()).context("no preview of this photo")
}

/// The names and masks of a photo's objects, for adjusting them one by one.
pub fn keep_masks(cache: &Path, name: &str, objects: &[Object]) -> Result<()> {
    let Some(first) = objects.first() else { return Ok(()) };
    let (w, h) = (first.mask.w, first.mask.h);
    let names: Vec<&str> = objects.iter().map(|o| o.name.as_str()).collect();
    let bytes: Vec<u8> = objects.iter().flat_map(|o| o.mask.d.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
    image::save_buffer(cache.join(format!("{name}.masks.png")), &bytes, w as u32, (h * objects.len()) as u32, image::ColorType::L8)?;
    std::fs::write(cache.join(format!("{name}.masks.json")), serde_json::to_string(&names)?)?;
    Ok(())
}

/// The objects found in a photo and, after them, those traced on request.
pub fn masks(cache: &Path, output: &Path, name: &str) -> Result<Vec<(String, Plane)>> {
    Ok(with_added(found(cache, name)?, added(output, name)?))
}

/// The detected objects with the traced ones: one of a detected object's name is that object's corrected outline.
pub fn with_added(mut all: Vec<(String, Plane)>, added: Vec<(String, Plane)>) -> Vec<(String, Plane)> {
    for (name, mask) in added {
        match all.iter_mut().find(|o| o.0 == name) {
            Some(o) => o.1 = mask,
            None => all.push((name, mask)),
        }
    }
    all
}

/// Objects traced on request, one mask file each in `<output>/added/<photo>`. Later runs leave them alone.
pub fn added(output: &Path, photo: &str) -> Result<Vec<(String, Plane)>> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(output.join("added").join(photo)).into_iter().flatten() {
        let file = entry?.path();
        let Some(object) = file.file_stem().and_then(|s| s.to_str()).filter(|_| file.extension().is_some_and(|e| e == "png")) else { continue };
        let im = image::open(&file)?.into_luma8();
        let (w, h) = (im.width() as usize, im.height() as usize);
        all.push((object.to_string(), Plane::from_vec(w, h, im.into_raw().into_iter().map(|v| v as f32 / 255.0).collect())));
    }
    all.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(all)
}

/// What a box or spot does to the outlines.
#[derive(Clone, Copy, PartialEq)]
pub enum Trace {
    /// makes a new object
    New,
    /// joins what is there to an object's outline
    Add,
    /// takes what is there out of an object's outline
    Cut,
}

impl Trace {
    pub fn named(text: &str) -> Result<Trace> {
        match text {
            "" | "new" => Ok(Trace::New),
            "add" => Ok(Trace::Add),
            "cut" => Ok(Trace::Cut),
            _ => anyhow::bail!("mode is new, add or cut"),
        }
    }
}

/// The off-colour pixels inside a box, softly edged, and the warmth and tint that would bring them to the colour of
/// the plain surfaces just around it. Only hue counts, not lightness, so a stain in a shadow is found too.
fn stain(picture: &Rgb, place: [f32; 4]) -> Result<(Plane, f32, f32, f32)> {
    let (w, h) = (picture[0].w, picture[0].h);
    let at = |v: f32, size: usize| ((v.clamp(0.0, 1.0) * size as f32) as usize).min(size);
    let (x0, x1) = (at(place[0].min(place[2]), w), at(place[0].max(place[2]), w));
    let (y0, y1) = (at(place[1].min(place[3]), h), at(place[1].max(place[3]), h));
    anyhow::ensure!(x1 > x0 + 2 && y1 > y0 + 2, "drag a box over the stain");
    let [l, a, b] = crate::color::to_lab(picture);
    let inside = |x: usize, y: usize| x >= x0 && x < x1 && y >= y0 && y < y1;
    let (mx, my) = (((x1 - x0) / 2).max(w / 50), ((y1 - y0) / 2).max(h / 50));
    let ring: Vec<usize> = (y0.saturating_sub(my)..(y1 + my).min(h))
        .flat_map(|y| (x0.saturating_sub(mx)..(x1 + mx).min(w)).map(move |x| (x, y)))
        .filter(|&(x, y)| !inside(x, y))
        .map(|(x, y)| y * w + x)
        .collect();
    anyhow::ensure!(!ring.is_empty(), "leave some clean surface around the box");
    let plain: Vec<usize> = ring.iter().copied().filter(|&i| a.d[i].hypot(b.d[i]) < 14.0).collect();
    let around = if plain.len() > 50 { &plain } else { &ring };
    let median = |p: &Plane| {
        let mut v: Vec<f32> = around.iter().map(|&i| p.d[i]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let (ra, rb) = (median(&a), median(&b));
    let step = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mask = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        if !inside(x, y) {
            return 0.0;
        }
        // what is strongly coloured is a thing of its own, not a stain
        // fading to nothing at the edges of the box, so its outline never shows
        let edge = |v: usize, from: usize, to: usize| step((v - from).min(to - 1 - v) as f32 / (0.18 * (to - from) as f32));
        let soft = edge(x, x0, x1) * edge(y, y0, y1);
        soft * step(((a.d[i] - ra).hypot(b.d[i] - rb) - 2.5) / 4.0) * (1.0 - step((a.d[i].hypot(b.d[i]) - 45.0) / 15.0))
    });
    let mask = crate::img::gauss(&mask, (w as f32 * 0.002).max(1.0));
    let (warmth, tint, colour) = correction(picture, &l, &mask, ra, rb)?;
    Ok((mask, warmth, tint, colour))
}

/// The warmth, tint and colour that bring the masked pixels to the hue (`ra`, `rb`) of a clean surface.
fn correction(picture: &Rgb, l: &Plane, mask: &Plane, ra: f32, rb: f32) -> Result<(f32, f32, f32)> {
    let (w, h) = (picture[0].w, picture[0].h);
    let (mut sum, mut lightness, mut total) = ([0.0f32; 3], 0.0, 0.0);
    for i in 0..w * h {
        let m = mask.d[i];
        if m > 0.05 {
            for c in 0..3 {
                sum[c] += m * crate::color::decode(picture[c].d[i]);
            }
            lightness += m * l.d[i];
            total += m;
        }
    }
    anyhow::ensure!(total > 4.0, "nothing off-colour there next to what surrounds it");
    let is = sum.map(|v| (v / total).max(1e-4));
    let want = crate::color::lab_to_rgb(lightness / total, ra, rb).map(|v| crate::color::decode(v).max(1e-4));
    let warmth = (((want[0] / want[2]) / (is[0] / is[2])).log2() / 0.5).clamp(-1.0, 1.0);
    let green = |c: [f32; 3]| c[1] / (c[0] * c[2]).sqrt();
    let tint = (-(green(want) / green(is)).log2() / 0.2).clamp(-1.0, 1.0);
    // what white balance cannot reach is taken out of the colour
    let mut balanced = [0.0; adjust::COUNT];
    (balanced[1], balanced[2]) = (warmth, tint);
    let mean = is.map(crate::color::encode);
    let after = adjust::pixel(mean, &balanced);
    let [_, a1, b1] = crate::color::rgb_to_lab(after[0], after[1], after[2]);
    let keep = (a1 * ra + b1 * rb) / (a1 * a1 + b1 * b1).max(1.0);
    let colour = if a1.hypot(b1) < 4.0 { 0.0 } else { keep.clamp(0.3, 1.0) - 1.0 };
    Ok((warmth, tint, colour))
}

/// A patch the finder offers: where it is (shares of the picture), how large, how far off, and its correction.
#[derive(Clone)]
pub struct Found {
    place: [f32; 4],
    share: f32,
    off: f32,
    warmth: f32,
    tint: f32,
    colour: f32,
}

/// Off-colour patches of the walls and ceilings, strongest first, each with its mask. Only hue is compared, against
/// the clean wall and ceiling pixels of the whole photo; things standing in front are left out.
fn find_stains(picture: &Rgb, surfaces: &Plane, taken: &Plane) -> Result<Vec<(Plane, Found)>> {
    let (w, h) = (picture[0].w, picture[0].h);
    let [l, a, b] = crate::color::to_lab(picture);
    let wall: Vec<bool> = (0..w * h).map(|i| surfaces.d[i] > 0.6 && taken.d[i] < 0.3 && l.d[i] > 20.0 && l.d[i] < 96.0).collect();
    let clean: Vec<usize> = (0..w * h).filter(|&i| wall[i] && a.d[i].hypot(b.d[i]) < 14.0).collect();
    anyhow::ensure!(clean.len() > w * h / 100, "not enough plain wall or ceiling in this photo to compare with");
    let median = |p: &Plane| {
        let mut v: Vec<f32> = clean.iter().map(|&i| p.d[i]).collect();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let (ra, rb) = (median(&a), median(&b));
    // texture and grain must not count
    let sigma = (w as f32 * 0.004).max(1.0);
    let (sa, sb) = (crate::img::gauss(&a, sigma), crate::img::gauss(&b, sigma));
    // a stain is faint: strong colour is a thing of its own, and so is the fringe around it
    let strong = Plane::from_fn(w, h, |x, y| (a.d[y * w + x].hypot(b.d[y * w + x]) > 28.0) as u8 as f32);
    let near = crate::img::gauss(&strong, (w as f32 * 0.008).max(1.0));
    let off: Vec<f32> = (0..w * h).map(|i| if wall[i] && near.d[i] < 0.08 && sa.d[i].hypot(sb.d[i]) < 28.0 { (sa.d[i] - ra).hypot(sb.d[i] - rb) } else { 0.0 }).collect();
    // thin lines (edges, grout, fringes) are not patches
    let marked = Plane::from_fn(w, h, |x, y| (off[y * w + x] >= 5.0) as u8 as f32);
    let thick = crate::img::gauss(&marked, (w as f32 * 0.007).max(1.0));
    let patchy: Vec<bool> = (0..w * h).map(|i| off[i] >= 5.0 && thick.d[i] > 0.45).collect();
    let mut seen = vec![false; w * h];
    let mut all = Vec::new();
    for first in 0..w * h {
        if seen[first] || !patchy[first] {
            continue;
        }
        seen[first] = true;
        let (mut patch, mut next) = (vec![first], 0);
        while next < patch.len() {
            let i = patch[next];
            next += 1;
            let (x, y) = (i % w, i / w);
            for (j, inside) in [(i.wrapping_sub(1), x > 0), (i + 1, x + 1 < w), (i.wrapping_sub(w), y > 0), (i + w, y + 1 < h)] {
                if inside && !seen[j] && patchy[j] {
                    seen[j] = true;
                    patch.push(j);
                }
            }
        }
        if patch.len() * 700 < w * h {
            continue;
        }
        let mut binary = Plane::new(w, h, 0.0);
        let (mut x0, mut y0, mut x1, mut y1, mut sum) = (w, h, 0, 0, 0.0);
        for &i in &patch {
            binary.d[i] = 1.0;
            (x0, y0, x1, y1) = (x0.min(i % w), y0.min(i / w), x1.max(i % w + 1), y1.max(i / w + 1));
            sum += off[i];
        }
        // soft inside the surface, and never onto what stands in front of it
        let soft = crate::img::gauss(&binary, (w as f32 * 0.006).max(1.0));
        let mask = soft.zip(surfaces, |m, s| (m * 1.6).min(1.0) * s).zip(taken, |m, t| m * (1.0 - t));
        let Ok((warmth, tint, colour)) = correction(picture, &l, &mask, ra, rb) else { continue };
        let found = Found {
            place: [x0 as f32 / w as f32, y0 as f32 / h as f32, x1 as f32 / w as f32, y1 as f32 / h as f32],
            share: patch.len() as f32 / (w * h) as f32,
            off: sum / patch.len() as f32,
            warmth,
            tint,
            colour,
        };
        all.push((mask, found));
    }
    all.sort_by(|a, b| (b.1.share * b.1.off).total_cmp(&(a.1.share * a.1.off)));
    all.truncate(10);
    Ok(all)
}

/// Look for stains and keep what is found beside the cache until it is taken or looked for again.
pub fn look_for_stains(cache: &Path, output: &Path, photo: &str) -> Result<serde_json::Value> {
    let (picture, _) = crate::cache::read_picture(&any_preview(cache, photo)?)?;
    let (w, h) = (picture[0].w, picture[0].h);
    let (mut surfaces, mut taken) = (Plane::new(w, h, 0.0), Plane::new(w, h, 0.0));
    for (name, mask) in masks(cache, output, photo)? {
        let mask = if (mask.w, mask.h) == (w, h) { mask } else { crate::img::resize_linear(&mask, w, h) };
        let surface = name.starts_with("wall") || name.starts_with("ceiling");
        // earlier stain fixes are not offered again; other outlines of the user's are not things in the way
        if surface {
            surfaces = surfaces.zip(&mask, f32::max);
        } else if name.starts_with("stain ") || (!name.starts_with("added ") && name != "everything else") {
            taken = taken.zip(&mask, f32::max);
        }
    }
    let mut list = Vec::new();
    for (i, (mask, f)) in find_stains(&picture, &surfaces, &taken)?.into_iter().enumerate() {
        crate::io::save_mask(&cache.join(format!("{photo}.found{i}.png")), &mask)?;
        list.push(serde_json::json!({ "id": i, "place": f.place, "share": f.share, "off": f.off, "warmth": f.warmth, "tint": f.tint, "colour": f.colour }));
    }
    Ok(list.into())
}

fn found_mask(cache: &Path, photo: &str, id: &str) -> Result<PathBuf> {
    let id: usize = id.parse()?;
    let file = cache.join(format!("{photo}.found{id}.png"));
    anyhow::ensure!(file.is_file(), "look for stains again");
    Ok(file)
}

/// A see-through picture marking one find.
fn found_overlay(cache: &Path, photo: &str, id: &str) -> Result<Vec<u8>> {
    let mask = image::open(found_mask(cache, photo, id)?)?.to_luma8();
    let marked = image::RgbaImage::from_fn(mask.width(), mask.height(), |x, y| image::Rgba([255, 40, 200, (mask.get_pixel(x, y)[0] as u16 * 3 / 5) as u8]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    marked.write_to(&mut bytes, image::ImageFormat::Png)?;
    Ok(bytes.into_inner())
}

/// Turn a find into a stain object. Returns its name.
pub fn take_stain(cache: &Path, output: &Path, photo: &str, id: &str) -> Result<String> {
    let found = found_mask(cache, photo, id)?;
    let have = added(output, photo)?;
    let name = (1..).map(|n| format!("stain {n}")).find(|n| have.iter().all(|h| &h.0 != n)).expect("a free number");
    let folder = output.join("added").join(photo);
    std::fs::create_dir_all(&folder)?;
    std::fs::rename(found, folder.join(format!("{name}.png")))?;
    Ok(name)
}

/// Make a stain object from a box and give it its starting correction. Returns its name.
pub fn add_stain(cache: &Path, output: &Path, photo: &str, place: [f32; 4]) -> Result<(String, f32, f32, f32)> {
    let (picture, _) = crate::cache::read_picture(&any_preview(cache, photo)?)?;
    let (mask, warmth, tint, colour) = stain(&picture, place)?;
    let have = added(output, photo)?;
    let name = (1..).map(|n| format!("stain {n}")).find(|n| have.iter().all(|h| &h.0 != n)).expect("a free number");
    let folder = output.join("added").join(photo);
    std::fs::create_dir_all(&folder)?;
    crate::io::save_mask(&folder.join(format!("{name}.png")), &mask)?;
    Ok((name, warmth, tint, colour))
}

/// Trace what is at `place` (a box or a spot, see `trace::outline`) and make or correct the object called `object`.
pub fn add_object(cache: &Path, output: &Path, photo: &str, object: &str, place: [f32; 4], how: Trace) -> Result<String> {
    let taken: Vec<String> = found(cache, photo)?.into_iter().map(|o| o.0).collect();
    let mut object = object.trim().to_string();
    anyhow::ensure!(object.len() <= 40 && object.chars().all(|c| c.is_ascii_alphanumeric() || " -_".contains(c)), "a name is up to 40 letters, digits, spaces, - or _");
    if object.is_empty() && how == Trace::New {
        let have = added(output, photo)?;
        object = (1..).map(|n| format!("added {n}")).find(|n| have.iter().all(|h| &h.0 != n)).expect("a free number");
    }
    let present = if how == Trace::New {
        anyhow::ensure!(!taken.contains(&object), "{object} is already the name of a detected object");
        None
    } else {
        let all = masks(cache, output, photo)?;
        Some(all.into_iter().find(|o| o.0 == object).ok_or_else(|| anyhow!("choose the object to correct first"))?.1)
    };
    let (picture, _) = crate::cache::read_picture(&any_preview(cache, photo)?)?;
    crate::gpu::init()?;
    let tracer = crate::trace::shared().ok_or_else(|| anyhow!("the tracing model is not installed"))?;
    let mut traced = crate::trace::outline(tracer, &picture, place)?;
    // a part drawn as a box is meant, whether or not the tracer finds an edge in it
    let (w, h) = (picture[0].w, picture[0].h);
    let [x0, y0, x1, y1] = [place[0].min(place[2]), place[1].min(place[3]), place[0].max(place[2]), place[1].max(place[3])];
    if traced.is_none() && how != Trace::New && x1 > x0 && y1 > y0 {
        traced = Some(Plane::from_fn(w, h, |x, y| {
            let (x, y) = (x as f32 / w as f32, y as f32 / h as f32);
            (x >= x0 && x <= x1 && y >= y0 && y <= y1) as u8 as f32
        }));
    }
    let traced = traced.ok_or_else(|| anyhow!("nothing could be outlined there; try another box or spot"))?;
    let mask = match present {
        None => traced,
        Some(old) => {
            let part = if (traced.w, traced.h) == (old.w, old.h) { traced } else { crate::img::resize_linear(&traced, old.w, old.h) };
            // a part the user asked for counts fully, however unsure the tracer is of it
            let part = part.map(|p| ((p - 0.15) / 0.35).clamp(0.0, 1.0));
            old.zip(&part, |o, p| if how == Trace::Add { o.max(p) } else { o * (1.0 - p) })
        }
    };
    let folder = output.join("added").join(photo);
    std::fs::create_dir_all(&folder)?;
    crate::io::save_mask(&folder.join(format!("{object}.png")), &mask)?;
    Ok(object)
}

/// Give every other photo these whole-photo values; the values of single objects stay their own. What a photo had is
/// kept in `settings/before_copy`.
pub fn copy_whole(cache: &Path, output: &Path, from: &str, settings: &Settings) -> Result<usize> {
    let others: Vec<String> = photos(cache).into_iter().filter(|p| p != from).collect();
    let folder = output.join("settings");
    std::fs::create_dir_all(folder.join("before_copy"))?;
    for photo in &others {
        let file = folder.join(format!("{photo}.json"));
        if file.exists() {
            std::fs::copy(&file, folder.join("before_copy").join(format!("{photo}.json")))?;
        }
        let mut theirs = adjust::load(output, photo)?;
        theirs.whole = settings.whole;
        theirs.look = settings.look.clone();
        adjust::save(output, photo, &theirs)?;
    }
    Ok(others.len())
}

/// Forget a traced object, or the correction of a detected one.
pub fn remove_object(output: &Path, photo: &str, object: &str) -> Result<()> {
    anyhow::ensure!(added(output, photo)?.iter().any(|o| o.0 == object), "{object} is not an added object");
    std::fs::remove_file(output.join("added").join(photo).join(format!("{object}.png")))?;
    Ok(())
}

fn is_detected(cache: &Path, photo: &str, object: &str) -> bool {
    std::fs::read_to_string(cache.join(format!("{photo}.masks.json")))
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<String>>(&t).ok())
        .is_some_and(|names| names.iter().any(|n| n == object))
}

fn found(cache: &Path, name: &str) -> Result<Vec<(String, Plane)>> {
    let file = cache.join(format!("{name}.masks.json"));
    if !file.exists() {
        return Ok(Vec::new());
    }
    let names: Vec<String> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let all = image::open(cache.join(format!("{name}.masks.png")))?.into_luma8();
    let (w, h) = (all.width() as usize, all.height() as usize / names.len().max(1));
    let raw = all.into_raw();
    Ok(names.into_iter().zip(raw.chunks(w * h)).map(|(n, c)| (n, Plane::from_vec(w, h, c.iter().map(|&v| v as f32 / 255.0).collect()))).collect())
}

pub fn photos(cache: &Path) -> Vec<String> {
    let mut all: Vec<String> = std::fs::read_dir(cache)
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let file = e.ok()?.file_name().into_string().ok()?;
            let (name, rest) = file.split_once(".preview")?;
            (rest == ".bin" || (rest.starts_with('@') && rest.ends_with(".bin"))).then(|| name.to_string())
        })
        .collect();
    all.sort_by_key(|n| (n.len(), n.clone()));
    all.dedup();
    all
}

fn steps(output: &Path) -> Vec<String> {
    let mut all: Vec<String> = std::fs::read_dir(output.join("steps"))
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".jpg"))
        .collect();
    all.sort();
    all
}

fn decode(text: &str) -> String {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        match (b[i], b.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok())) {
            (b'%', Some(v)) => {
                out.push(v);
                i += 3;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn jpeg(picture: &Rgb) -> Result<Vec<u8>> {
    let (w, h) = (picture[0].w, picture[0].h);
    let bytes: Vec<u8> = (0..w * h).flat_map(|i| [0, 1, 2].map(|c| (picture[c].d[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88).encode(&bytes, w as u32, h as u32, image::ExtendedColorType::Rgb8)?;
    Ok(out)
}

/// One preview with its settings, as a JPEG.
pub fn render(cache: &Path, output: &Path, name: &str, settings: &Settings, mark: Option<&str>) -> Result<Vec<u8>> {
    let tag = crate::style::tag(if settings.look.early { settings.look.style.as_deref().unwrap_or_default() } else { "" })?;
    let file = cache.join(format!("{name}.preview{tag}.bin"));
    anyhow::ensure!(file.is_file(), "not prepared");
    let (mut picture, glass) = crate::cache::read_picture(&file)?;
    settings.look.lay_profile(&mut picture)?;
    let card = Held::new(crate::gpu::init()?, &picture, &glass);
    shown(&card, &masks(cache, output, name)?, settings, mark, Some((cache, name)))
}

/// One wall colour for each room of the set: the colour of every photo's walls is judged, photos whose walls are close
/// in colour are taken to show the same paint (a bathroom apart from the rest), and each is given the middle one of its
/// group, keeping its own light. `off` puts back what the photos had before.
fn match_walls(cache: &Path, output: &Path, style: &str, off: bool) -> Result<String> {
    let kept = output.join("wall_match.json");
    let mut before: serde_json::Map<String, serde_json::Value> = std::fs::read_to_string(&kept).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if off {
        for (name, room) in &before {
            let mut settings = adjust::load(output, name)?;
            settings.room = if room.is_null() { Default::default() } else { adjust::Room::from_json(room) };
            adjust::save(output, name, &settings)?;
        }
        let _ = std::fs::remove_file(&kept);
        return Ok(format!("wall matching taken off {} photos", before.len()));
    }
    struct Seen {
        name: String,
        bath: bool,
        colour: [f32; 2],
        count: usize,
    }
    let mut seen = Vec::new();
    for name in photos(cache) {
        let file = cache.join(format!("{name}.preview.bin"));
        if !file.is_file() {
            continue;
        }
        let mut settings = adjust::load(output, &name)?;
        settings.room = Default::default();
        settings.look.style = settings.look.style.take().or_else(|| Some(style.to_string()));
        let objects = masks(cache, output, &name)?;
        let (mut picture, glass) = crate::cache::read_picture(&file)?;
        settings.look.lay_profile(&mut picture)?;
        let card = Held::new(crate::gpu::init()?, &picture, &glass);
        let jpeg = shown(&card, &objects, &settings, None, Some((cache, &name)))?;
        let im = image::load_from_memory(&jpeg)?.into_rgb8();
        let (w, h) = (im.width() as usize, im.height() as usize);
        let picture: Rgb = std::array::from_fn(|c| Plane::from_vec(w, h, im.pixels().map(|p| p.0[c] as f32 / 255.0).collect()));
        let area = |kind: &str| objects.iter().filter(|o| o.0.starts_with(kind)).map(|o| o.1.d.iter().sum::<f32>() / o.1.d.len() as f32).sum::<f32>();
        let bath = area("bathroom fitting") > 0.02 && area("bed ") < 0.04;
        if let Some((colour, count)) = adjust::Room::wall_colour(&picture, &objects) {
            seen.push(Seen { name, bath, colour, count });
        }
    }
    // the photos with the most wall speak first
    seen.sort_by_key(|s| std::cmp::Reverse(s.count));
    let mut rooms: Vec<Vec<&Seen>> = Vec::new();
    for s in &seen {
        match rooms.iter_mut().find(|r| r[0].bath == s.bath && (r[0].colour[0] - s.colour[0]).hypot(r[0].colour[1] - s.colour[1]) < 7.0) {
            Some(room) => room.push(s),
            None => rooms.push(vec![s]),
        }
    }
    let mut said = Vec::new();
    for room in &rooms {
        let middle = |k: usize| {
            let mut v: Vec<f32> = room.iter().map(|s| s.colour[k]).collect();
            v.sort_by(f32::total_cmp);
            (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
        };
        let (a, b) = (middle(0), middle(1));
        for s in room {
            let mut settings = adjust::load(output, &s.name)?;
            if !before.contains_key(&s.name) {
                let had = if settings.room == Default::default() { serde_json::Value::Null } else { settings.room.to_json() };
                before.insert(s.name.clone(), had);
            }
            let v = &mut settings.room.values;
            v[0] = 1.0;
            (v[2], v[3], v[6]) = (1.0, 1.0, 0.0);
            v[4] = (b.atan2(a) / std::f32::consts::TAU).rem_euclid(1.0);
            v[5] = (a.hypot(b) / 80.0).min(1.0);
            adjust::save(output, &s.name, &settings)?;
        }
        said.push(format!("{} photos to a {:.1}, b {:.1}", room.len(), a, b));
    }
    std::fs::write(&kept, serde_json::to_string_pretty(&before)?)?;
    Ok(format!("{} wall colour(s) learned: {}", rooms.len(), said.join("; ")))
}

fn shown(card: &Held, objects: &[(String, Plane)], settings: &Settings, mark: Option<&str>, plain: Option<(&Path, &str)>) -> Result<Vec<u8>> {
    let seen_from = plain;
    let mut out = card.apply(crate::gpu::init()?, &settings.whole)?;
    settings.look.lay(&mut out);
    let plain = match plain {
        Some((cache, name)) if settings.restores() => {
            let mut plain = adjust::original(cache, name, true)?;
            anyhow::ensure!((plain[0].w, plain[0].h) == (card.w, card.h), "process {name} again to use `original`");
            settings.look.lay_profile(&mut plain)?;
            settings.look.lay(&mut plain);
            Some(plain)
        }
        _ => None,
    };
    // while walls are chosen and no paint is on yet (otherwise the paint itself shows), what would be painted is tinted: found by painting a copy a strong colour and seeing
    // where it changes, so that the tint never claims more or less than the paint does
    let chosen = (mark == Some("walls") && settings.room.values[2] == 0.0).then(|| {
        let mut probe = settings.room.clone();
        probe.values[2..9].copy_from_slice(&[1.0, 1.0, 0.72, 0.6, 0.6, 0.0, 0.0]);
        probe
    });
    adjust::lay_objects(&mut out, plain.as_ref(), objects, settings);
    if let (true, Some((cache, name))) = (settings.windowed(), seen_from) {
        crate::view::lay(&mut out, cache, name, &card.glass, objects, settings)?;
    }
    crate::heal::apply(&mut out, &settings.spots);
    if let Some(probe) = chosen {
        let mut painted = out.clone();
        probe.lay(&mut painted, objects);
        let change = |c: usize| painted[c].zip(&out[c], |p, v| (p - v).abs());
        let m = change(0).zip(&change(1), f32::max).zip(&change(2), f32::max).map(|v| (v / 0.08).min(1.0));
        for (c, colour) in [0.1, 0.9, 1.0].into_iter().enumerate() {
            out[c] = out[c].zip(&m, |v, k| v + 0.4 * k * (colour - v));
        }
    }
    // the chosen object is shown tinted
    if let Some((_, m)) = mark.and_then(|mark| objects.iter().find(|o| o.0 == mark))
        && (m.w, m.h) == (card.w, card.h)
    {
        for (c, colour) in [1.0, 0.2, 0.8].into_iter().enumerate() {
            out[c] = out[c].zip(m, |v, k| v + 0.55 * k * (colour - v));
        }
    }
    jpeg(&out)
}

/// A small picture of a photo for the strip under the editing view.
fn thumbnail(cache: &Path, photo: &str) -> Result<Vec<u8>> {
    let source = any_preview(cache, photo)?;
    let kept = cache.join(format!("{photo}.thumb.jpg"));
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if made(&kept).is_none_or(|k| made(&source).is_some_and(|s| s > k)) {
        let (picture, _) = crate::cache::read_picture(&source)?;
        let (w, h) = (picture[0].w, picture[0].h);
        let (tw, th) = (180, (180 * h / w).max(1));
        let small: Rgb = std::array::from_fn(|c| crate::img::resize_area(&picture[c], tw, th));
        std::fs::write(&kept, jpeg(&small)?)?;
    }
    Ok(std::fs::read(&kept)?)
}

/// An object's mask as a see-through red picture.
fn mask_overlay(cache: &Path, output: &Path, photo: &str, object: &str) -> Result<Vec<u8>> {
    let all = masks(cache, output, photo)?;
    let mask = &all.iter().find(|o| o.0 == object).context("no such object")?.1;
    let marked = image::RgbaImage::from_fn(mask.w as u32, mask.h as u32, |x, y| image::Rgba([255, 45, 45, (mask.d[y as usize * mask.w + x as usize].clamp(0.0, 1.0) * 140.0) as u8]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    marked.write_to(&mut bytes, image::ImageFormat::Png)?;
    Ok(bytes.into_inner())
}

/// Paint brush strokes on an object's mask (a new object when none is named). Returns its name, and the file written with
/// what it held before.
fn brush(cache: &Path, output: &Path, photo: &str, j: &serde_json::Value) -> Result<(String, (PathBuf, Option<Vec<u8>>))> {
    let strokes: Vec<crate::heal::Stroke> = j["strokes"].as_array().into_iter().flatten().filter_map(crate::heal::Stroke::from_json).collect();
    anyhow::ensure!(!strokes.is_empty(), "nothing was painted");
    let mut object = j["object"].as_str().unwrap_or_default().trim().to_string();
    anyhow::ensure!(object.len() <= 40 && object.chars().all(|c| c.is_ascii_alphanumeric() || " -_".contains(c)), "a name is up to 40 letters, digits, spaces, - or _");
    let (picture, _) = crate::cache::read_picture(&any_preview(cache, photo)?)?;
    let present = masks(cache, output, photo)?.into_iter().find(|o| o.0 == object).map(|o| o.1);
    if object.is_empty() {
        let have = added(output, photo)?;
        object = (1..).map(|n| format!("added {n}")).find(|n| have.iter().all(|h| &h.0 != n)).expect("a free number");
    }
    let mut mask = present.unwrap_or_else(|| Plane::new(picture[0].w, picture[0].h, 0.0));
    let sized: Rgb = if (mask.w, mask.h) == (picture[0].w, picture[0].h) { picture } else { std::array::from_fn(|c| crate::img::resize_linear(&picture[c], mask.w, mask.h)) };
    for stroke in &strokes {
        stroke.paint(&mut mask, Some(&sized));
    }
    let folder = output.join("added").join(photo);
    std::fs::create_dir_all(&folder)?;
    let file = folder.join(format!("{object}.png"));
    let before = std::fs::read(&file).ok();
    crate::io::save_mask(&file, &mask)?;
    Ok((object, (file, before)))
}

/// The page, with the names of the settings written in.
fn page() -> String {
    include_str!("live.html").replacen("/*NAMES*/null", &crate::adjust::names_for_page(), 1)
}

/// Things whose true colour is known: `<name>.json` with `colours` and a `note`, and maybe `<name>.jpg`. Those of the
/// owner are in `config/references`, those of one set's room in `<set>/references`; the room's come first and win.
/// They are shown in the app, to judge a photo against and to give a mask that colour.
fn reference_files(output: Option<&Path>) -> Vec<(String, PathBuf)> {
    let folders = [output.map(|o| o.join("references")), crate::find_config().ok().map(|c| c.join("references"))];
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    for folder in folders.into_iter().flatten() {
        for path in std::fs::read_dir(folder).into_iter().flatten().filter_map(|e| Some(e.ok()?.path())) {
            let Some(name) = path.file_stem().map(|s| s.to_string_lossy().into_owned()) else { continue };
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) && !found.iter().any(|f| f.0 == name) {
                found.push((name, path));
            }
        }
    }
    found.sort();
    found
}

fn references(output: Option<&Path>) -> Vec<serde_json::Value> {
    reference_files(output)
        .into_iter()
        .filter_map(|(name, path)| {
            let mut entry: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).ok()?).ok()?;
            let all = entry.as_object_mut()?;
            all.insert("name".into(), name.into());
            all.insert("picture".into(), path.with_extension("jpg").is_file().into());
            Some(entry)
        })
        .collect()
}

/// The picture of a reference: only of one that is listed, so that no other file can be asked for.
fn reference_picture(output: Option<&Path>, name: &str) -> Result<PathBuf> {
    let found = reference_files(output).into_iter().find(|f| f.0 == name).with_context(|| format!("no reference called {name}"))?;
    Ok(found.1.with_extension("jpg"))
}

/// Keep the colour a thing has in this photo (as it looks now) as this room's colour for it.
fn keep_colour(cache: &Path, output: &Path, photo: &str, object: &str, label: &str, settings: &Settings) -> Result<String> {
    anyhow::ensure!(!label.is_empty() && label.len() <= 40 && label.chars().all(|c| c.is_ascii_alphanumeric() || " -_".contains(c)), "a name is up to 40 letters, digits, spaces, - or _");
    let picture = image::load_from_memory(&render(cache, output, photo, settings, None)?)?.into_rgb8();
    let all = masks(cache, output, photo)?;
    let mask = &all.iter().find(|o| o.0 == object).context("choose a mask first")?.1;
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let mut channels: [Vec<u8>; 3] = Default::default();
    for (x, y, pixel) in picture.enumerate_pixels() {
        if mask.d[y as usize * mask.h / h * mask.w + x as usize * mask.w / w] > 0.5 {
            (0..3).for_each(|c| channels[c].push(pixel.0[c]));
        }
    }
    anyhow::ensure!(!channels[0].is_empty(), "the mask is empty");
    let [r, g, b] = channels.map(|mut v| {
        let middle = v.len() / 2;
        *v.select_nth_unstable(middle).1
    });
    let hex = format!("#{r:02x}{g:02x}{b:02x}");
    let folder = output.join("references");
    std::fs::create_dir_all(&folder)?;
    let entry = serde_json::json!({ "note": format!("Kept from {photo} for this room."), "colours": [{ "label": label, "hex": hex }] });
    std::fs::write(folder.join(format!("{label}.json")), serde_json::to_string_pretty(&entry)?)?;
    Ok(hex)
}

#[cfg(test)]
mod page_tests {
    #[test]
    fn page_gets_the_names() {
        let page = super::page();
        assert!(!page.contains("/*NAMES*/") && page.contains("\"develop\":[\"exposure\""));
    }
}

/// Where the page is served: this computer only.
pub const PAGE: &str = "127.0.0.1:8765";

pub fn serve(mut app: App, listener: std::net::TcpListener) -> Result<()> {
    println!("open in your browser: http://{PAGE}  (close this window to end the program)");
    let mut generation = app.generation;
    // what each brush pass wrote over, to take it back
    let mut brushed: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
    // the previews on the card, with the time of the file each came from
    let mut held: HashMap<String, (std::time::SystemTime, Held, Vec<(String, Plane)>)> = HashMap::new();
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut reader = BufReader::new(&stream);
        let mut lines = (&mut reader).lines().map_while(|l| l.ok());
        let Some(request) = lines.next() else { continue };
        let headers: Vec<String> = lines.take_while(|l| !l.is_empty()).map(|l| l.to_ascii_lowercase()).collect();
        let target = request.split(' ').nth(1).unwrap_or("/");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let asked: HashMap<&str, String> = query.split('&').filter_map(|p| p.split_once('=')).map(|(k, v)| (k, decode(v))).collect();
        let settings = asked.get("s").and_then(|s| serde_json::from_str(s).ok()).map_or_else(Settings::default, |j| Settings::from_json(&j));
        // previews belong to one set
        if generation != app.generation {
            generation = app.generation;
            held.clear();
        }
        // another web page must not be able to drive this one: the host is checked, and anything that writes needs a
        // header such a page cannot send
        let local = headers.iter().any(|h| h == "host: 127.0.0.1:8765");
        let own = headers.iter().any(|h| h == "x-live: 1");
        // only a profile file being imported is sent as a body, and only our own page may send one
        let length = headers.iter().find_map(|h| h.strip_prefix("content-length: ")?.parse::<u64>().ok()).unwrap_or(0);
        let mut body = Vec::new();
        if local && own && (path == "/profile-import" && length <= 40_000_000 || path == "/brush" && length <= 2_000_000) {
            let _ = std::io::Read::read_to_end(&mut std::io::Read::take(&mut reader, length), &mut body);
        }
        let mut quit = false;
        let reply = crate::recover::caught(|| -> Result<(&str, Vec<u8>)> {
            anyhow::ensure!(local, "not from this computer");
            match path {
                "/" if app.wizard => return Ok(("text/html; charset=utf-8", include_str!("gui.html").into())),
                "/" | "/edit" => return Ok(("text/html; charset=utf-8", page().into_bytes())),
                "/references" => return Ok(("application/json", serde_json::to_vec(&references(app.set.as_ref().map(|s| s.output.as_path())))?)),
                "/reference-image" => return Ok(("image/jpeg", std::fs::read(reference_picture(app.set.as_ref().map(|s| s.output.as_path()), asked.get("name").map_or("", String::as_str))?)?)),
                "/styles" => return Ok(("application/json", serde_json::to_vec(&serde_json::json!({ "all": crate::style::names(), "chosen": app.style() }))?)),
                "/filters" => return Ok(("application/json", serde_json::to_vec(&crate::style::names().into_iter().filter(|n| crate::style::is_filter(n)).collect::<Vec<_>>())?)),
                "/pico.css" => return Ok(("text/css", include_str!("vendor/pico.min.css").into())),
                "/api/quit" if own => {
                    app.stop();
                    quit = true;
                    return Ok(("application/json", b"\"closing\"".to_vec()));
                }
                p if p.starts_with("/api/") => return app.handle(p, &asked, own),
                _ => {}
            }
            let window = app.set.clone().ok_or_else(|| anyhow!("choose a set first"))?;
            let name = asked.get("name").filter(|n| photos(&window.cache).contains(n));
            Ok(match (path, name) {
                ("/list", _) => {
                    let skipped: Vec<String> = std::fs::read_to_string(window.output.join("skip.txt")).unwrap_or_default().lines().map(|l| l.trim().to_string()).collect();
                    ("application/json", serde_json::to_vec(&serde_json::json!({ "photos": photos(&window.cache), "skipped": skipped, "steps": steps(&window.output), "wizard": app.wizard }))?)
                }
                ("/view-layers", Some(n)) => ("application/json", crate::view::count(&window.cache, n).to_string().into_bytes()),
                ("/thumb", Some(n)) => ("image/jpeg", thumbnail(&window.cache, n)?),
                ("/mask", Some(n)) => ("image/png", mask_overlay(&window.cache, &window.output, n, asked.get("object").map_or("", String::as_str))?),
                ("/brush", Some(n)) if own => {
                    let j: serde_json::Value = serde_json::from_slice(&body).context("the strokes did not arrive")?;
                    let (object, before) = brush(&window.cache, &window.output, n, &j)?;
                    brushed.push(before);
                    if brushed.len() > 100 {
                        brushed.remove(0);
                    }
                    held.clear();
                    ("text/plain; charset=utf-8", object.into_bytes())
                }
                ("/brush-undo", _) if own => {
                    let (file, before) = brushed.pop().context("no brush pass to take back")?;
                    match before {
                        Some(bytes) => std::fs::write(&file, bytes)?,
                        None => std::fs::remove_file(&file)?,
                    }
                    held.clear();
                    ("text/plain", b"taken back".to_vec())
                }
                ("/keep-colour", Some(n)) if own => {
                    let text = |k: &str| asked.get(k).map_or("", String::as_str).trim();
                    ("text/plain; charset=utf-8", keep_colour(&window.cache, &window.output, n, text("object"), text("label"), &settings)?.into_bytes())
                }
                ("/heal-source", Some(n)) => {
                    let spot = asked.get("spot").and_then(|s| serde_json::from_str(s).ok()).and_then(|j| crate::heal::Spot::from_json(&j)).context("no spot given")?;
                    let (picture, _) = crate::cache::read_picture(&any_preview(&window.cache, n)?)?;
                    ("application/json", serde_json::to_vec(&crate::heal::choose_source(&picture, &spot))?)
                }
                ("/values", Some(n)) => ("application/json", serde_json::to_vec(&adjust::load(&window.output, n)?.to_json())?),
                // the objects of a photo, the largest first
                ("/objects", Some(n)) => {
                    let mut all: Vec<(f32, String)> = masks(&window.cache, &window.output, n)?.into_iter().map(|(name, m)| (m.d.iter().sum(), name)).collect();
                    all.sort_by(|a, b| b.0.total_cmp(&a.0));
                    ("application/json", serde_json::to_vec(&all.into_iter().map(|a| a.1).collect::<Vec<_>>())?)
                }
                // the object at a place given as shares of the width and height
                ("/pick", Some(n)) => {
                    let at = |k: &str| asked.get(k).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).clamp(0.0, 1.0);
                    // the smallest of the things strongly there, so that a traced part wins over what it lies on
                    let found = masks(&window.cache, &window.output, n)?
                        .into_iter()
                        .map(|(name, m)| (m.d[((at("y") * (m.h - 1) as f32) as usize) * m.w + (at("x") * (m.w - 1) as f32) as usize], name))
                        .filter(|p| p.0 > 0.2)
                        .collect::<Vec<_>>();
                    let traced = added(&window.output, n)?;
                    let found = found.iter().find(|f| f.1.starts_with("added ") || traced.iter().any(|t| t.0 == f.1 && !is_detected(&window.cache, n, &t.0))).or_else(|| found.iter().max_by(|a, b| a.0.total_cmp(&b.0)));
                    ("text/plain; charset=utf-8", found.map_or_else(String::new, |f| f.1.clone()).into_bytes())
                }
                ("/render", Some(n)) => {
                    // a profile being tried is laid on the photo like a chosen one
                    let trying = asked.get("try").map(|j| -> Result<_> {
                        let j: serde_json::Value = serde_json::from_str(j)?;
                        crate::style::Style::parse(&crate::style::edited(j["base"].as_str().unwrap_or_default(), &j["values"])?)
                    });
                    let trying = trying.transpose()?;
                    let mut settings = settings.clone();
                    settings.look.style = settings.look.style.take().or_else(|| Some(app.style()));
                    let early = settings.look.early && trying.is_none();
                    let tag = if early { crate::style::tag(settings.look.style.as_deref().unwrap_or_default())? } else { String::new() };
                    let file = window.cache.join(format!("{n}.preview{tag}.bin"));
                    anyhow::ensure!(file.is_file() && (tag.is_empty() || prepared(&window.cache, n, &tag)), "not prepared");
                    let made = std::fs::metadata(&file)?.modified()?;
                    let under = if trying.is_some() { String::new() } else { settings.look.under_key()? };
                    let key = format!("{n}{tag}|{under}");
                    let on_card = |trying: Option<&crate::style::Style>| -> Result<Held> {
                        let (mut picture, glass) = crate::cache::read_picture(&file)?;
                        match trying {
                            Some(style) => crate::style::apply(&mut picture, Some(style), 1.0, 0.0, 0.0),
                            None => settings.look.lay_profile(&mut picture)?,
                        }
                        Ok(Held::new(crate::gpu::init()?, &picture, &glass))
                    };
                    let mark = asked.get("mark").map(String::as_str);
                    if let Some(style) = &trying {
                        ("image/jpeg", shown(&on_card(Some(style))?, &masks(&window.cache, &window.output, n)?, &settings, mark, Some((&window.cache, n)))?)
                    } else {
                        if held.get(&key).is_none_or(|h| h.0 != made) {
                            // only a few are kept on the card at a time
                            if held.len() >= 12 {
                                held.clear();
                            }
                            held.insert(key.clone(), (made, on_card(None)?, masks(&window.cache, &window.output, n)?));
                        }
                        let (_, card, objects) = &held[&key];
                        ("image/jpeg", shown(card, objects, &settings, mark, Some((&window.cache, n)))?)
                    }
                }
                ("/step", _) => {
                    let file = asked.get("file").filter(|f| steps(&window.output).contains(f)).ok_or_else(|| anyhow!("no such step"))?;
                    ("image/jpeg", std::fs::read(window.output.join("steps").join(file))?)
                }
                ("/stains", Some(n)) if own => ("application/json", serde_json::to_vec(&look_for_stains(&window.cache, &window.output, n)?)?),
                ("/stain-show", Some(n)) => ("image/png", found_overlay(&window.cache, n, asked.get("id").map_or("", String::as_str))?),
                ("/stain-take", Some(n)) if own => {
                    let name = take_stain(&window.cache, &window.output, n, asked.get("id").map_or("", String::as_str))?;
                    held.clear();
                    ("text/plain; charset=utf-8", name.into_bytes())
                }
                ("/add", Some(n)) if own => {
                    let numbers: Vec<f32> = asked.get("place").map_or("", String::as_str).split(',').filter_map(|v| v.parse().ok()).collect();
                    let place: [f32; 4] = numbers.try_into().map_err(|_| anyhow!("give a box as four numbers"))?;
                    if asked.get("mode").map(String::as_str) == Some("stain") {
                        let (name, warmth, tint, colour) = add_stain(&window.cache, &window.output, n, place)?;
                        held.clear();
                        return Ok(("text/plain; charset=utf-8", format!("{name}|{warmth}|{tint}|{colour}").into_bytes()));
                    }
                    let how = Trace::named(asked.get("mode").map_or("", String::as_str))?;
                    let object = add_object(&window.cache, &window.output, n, asked.get("object").map_or("", String::as_str), place, how)?;
                    held.clear();
                    ("text/plain; charset=utf-8", object.into_bytes())
                }
                ("/remove", Some(n)) if own => {
                    remove_object(&window.output, n, asked.get("object").map_or("", String::as_str))?;
                    held.clear();
                    ("text/plain", b"removed".to_vec())
                }
                ("/match-walls", _) if own => ("text/plain; charset=utf-8", match_walls(&window.cache, &window.output, &app.style(), asked.contains_key("off"))?.into_bytes()),
                ("/copy", Some(n)) if own => {
                    adjust::save(&window.output, n, &settings)?;
                    let count = copy_whole(&window.cache, &window.output, n, &settings)?;
                    ("text/plain", format!("whole-photo sliders copied to {count} photos").into_bytes())
                }
                ("/save", Some(n)) if own => {
                    adjust::save(&window.output, n, &settings)?;
                    ("text/plain", b"saved".to_vec())
                }
                ("/prepare", Some(n)) if own => {
                    app.prepare(Some(n), &[asked.get("style").cloned().unwrap_or_default()])?;
                    ("text/plain", b"started".to_vec())
                }
                ("/prepare-all", _) if own => {
                    let mut all = vec![String::new()];
                    all.extend(crate::style::names());
                    app.prepare(None, &all)?;
                    ("text/plain", b"started".to_vec())
                }
                ("/profile", _) => {
                    let values = crate::style::values(asked.get("style").map_or("", String::as_str))?;
                    ("application/json", serde_json::to_vec(&values)?)
                }
                ("/profile-save", _) if own => {
                    let part = |k: &str| asked.get(k).map_or("", String::as_str);
                    let values = serde_json::from_str(part("values"))?;
                    crate::style::save(part("style"), &crate::style::edited(part("base"), &values)?)?;
                    held.clear();
                    ("text/plain", b"saved".to_vec())
                }
                ("/profile-import", _) if own => {
                    let part = |k: &str| asked.get(k).map_or("", String::as_str);
                    anyhow::ensure!(!body.is_empty(), "the file did not arrive");
                    crate::style::keep(part("style"), part("kind"), &body)?;
                    held.clear();
                    ("text/plain", b"imported".to_vec())
                }
                ("/profile-delete", _) if own => {
                    crate::style::delete(asked.get("style").map_or("", String::as_str))?;
                    ("text/plain", b"deleted".to_vec())
                }
                ("/full", Some(n)) if own => {
                    adjust::save(&window.output, n, &settings)?;
                    app.export_one(n)?;
                    ("text/plain", window.output.join("final_toggled").display().to_string().into_bytes())
                }
                _ => anyhow::bail!("not found"),
            })
        });
        let (status, kind, body) = match reply {
            Ok((kind, body)) => ("200 OK", kind, body),
            Err(e) => ("404 Not Found", "text/plain; charset=utf-8", format!("{e:#}").into_bytes()),
        };
        let head = format!("HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len());
        let _ = stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(&body));
        // the port is given up on return, for the new process to take
        if quit || crate::gpu::lost() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod stains {
    use super::*;

    #[test]
    fn a_blue_patch_on_grey_is_found_and_countered() {
        let picture: Rgb = [0.6f32, 0.6, 0.6].map(|_| Plane::from_fn(100, 100, |_, _| 0.6));
        let mut picture = picture;
        for y in 40..60 {
            for x in 40..60 {
                picture[2].d[y * 100 + x] = 0.7;
            }
        }
        let (mask, warmth, _, _) = stain(&picture, [0.3, 0.3, 0.7, 0.7]).unwrap();
        assert!(mask.d[50 * 100 + 50] > 0.9 && mask.d[35 * 100 + 35] < 0.05 && warmth > 0.2);
    }
}

#[cfg(test)]
mod finder {
    use super::*;

    #[test]
    fn a_yellow_patch_of_wall_is_found_and_a_thing_in_front_is_not() {
        let mut picture: Rgb = std::array::from_fn(|_| Plane::new(200, 100, 0.65));
        for y in 30..60 {
            for x in 40..80 {
                picture[2].d[y * 200 + x] = 0.55;
            }
            for x in 120..160 {
                picture[2].d[y * 200 + x] = 0.55;
            }
        }
        let surfaces = Plane::new(200, 100, 1.0);
        let taken = Plane::from_fn(200, 100, |x, _| (x >= 100) as u8 as f32);
        let found = find_stains(&picture, &surfaces, &taken).unwrap();
        assert_eq!(found.len(), 1);
        assert!(found[0].1.place[0] < 0.3 && found[0].1.place[2] < 0.5 && found[0].1.warmth < -0.2);
    }
}
