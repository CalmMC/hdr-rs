//! The server of the pages (on this computer only). The editing page has sliders over the draft preview held on the
//! graphics card. `Save` keeps the settings for later runs; `Full size` makes the final photo with them. The pictures
//! saved by `--watch` are shown below as they arrive.

use crate::adjust::{self, Held, Settings};
use crate::gui::App;
use crate::objects::Object;
use crate::img::{Plane, Rgb};
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// The finished picture before the user's adjustments, and its window mask, kept for this window and for full size.
pub fn keep(cache: &Path, name: &str, kind: &str, picture: &Rgb, glass: &Plane) -> Result<()> {
    let glass = if (glass.w, glass.h) == (picture[0].w, picture[0].h) { glass.clone() } else { crate::img::resize_linear(glass, picture[0].w, picture[0].h) };
    crate::cache::write_picture(&cache.join(format!("{name}.{kind}.bin")), picture, &glass)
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
    let (picture, _) = crate::cache::read_picture(&cache.join(format!("{photo}.preview.bin")))?;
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
        .filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".preview.bin").map(str::to_string))
        .collect();
    all.sort_by_key(|n| (n.len(), n.clone()));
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
    let (picture, glass) = crate::cache::read_picture(&cache.join(format!("{name}.preview.bin")))?;
    let card = Held::new(crate::gpu::init()?, &picture, &glass);
    shown(&card, &masks(cache, output, name)?, settings, mark)
}

fn shown(card: &Held, objects: &[(String, Plane)], settings: &Settings, mark: Option<&str>) -> Result<Vec<u8>> {
    let mut out = card.apply(crate::gpu::init()?, &settings.whole)?;
    adjust::lay_objects(&mut out, objects, settings);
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

/// Where the page is served: this computer only.
pub const PAGE: &str = "127.0.0.1:8765";

pub fn serve(mut app: App, listener: std::net::TcpListener) -> Result<()> {
    println!("open in your browser: http://{PAGE}  (close this window to end the program)");
    let mut generation = app.generation;
    // the previews on the card, with the time of the file each came from
    let mut held: HashMap<String, (std::time::SystemTime, Held, Vec<(String, Plane)>)> = HashMap::new();
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut lines = BufReader::new(&stream).lines().map_while(|l| l.ok());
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
        let mut quit = false;
        let reply = crate::recover::caught(|| -> Result<(&str, Vec<u8>)> {
            anyhow::ensure!(local, "not from this computer");
            match path {
                "/" if app.wizard => return Ok(("text/html; charset=utf-8", include_str!("gui.html").into())),
                "/" | "/edit" => return Ok(("text/html; charset=utf-8", include_str!("live.html").into())),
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
                ("/list", _) => ("application/json", serde_json::to_vec(&serde_json::json!({ "photos": photos(&window.cache), "steps": steps(&window.output), "wizard": app.wizard }))?),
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
                    let file = window.cache.join(format!("{n}.preview.bin"));
                    let made = std::fs::metadata(&file)?.modified()?;
                    if held.get(n.as_str()).is_none_or(|h| h.0 != made) {
                        let (picture, glass) = crate::cache::read_picture(&file)?;
                        held.insert(n.clone(), (made, Held::new(crate::gpu::init()?, &picture, &glass), masks(&window.cache, &window.output, n)?));
                    }
                    let (_, card, objects) = &held[n.as_str()];
                    ("image/jpeg", shown(card, objects, &settings, asked.get("mark").map(String::as_str))?)
                }
                ("/step", _) => {
                    let file = asked.get("file").filter(|f| steps(&window.output).contains(f)).ok_or_else(|| anyhow!("no such step"))?;
                    ("image/jpeg", std::fs::read(window.output.join("steps").join(file))?)
                }
                ("/add", Some(n)) if own => {
                    let numbers: Vec<f32> = asked.get("place").map_or("", String::as_str).split(',').filter_map(|v| v.parse().ok()).collect();
                    let place: [f32; 4] = numbers.try_into().map_err(|_| anyhow!("give a box as four numbers"))?;
                    let how = Trace::named(asked.get("mode").map_or("", String::as_str))?;
                    let object = add_object(&window.cache, &window.output, n, asked.get("object").map_or("", String::as_str), place, how)?;
                    held.remove(n.as_str());
                    ("text/plain; charset=utf-8", object.into_bytes())
                }
                ("/remove", Some(n)) if own => {
                    remove_object(&window.output, n, asked.get("object").map_or("", String::as_str))?;
                    held.remove(n.as_str());
                    ("text/plain", b"removed".to_vec())
                }
                ("/copy", Some(n)) if own => {
                    adjust::save(&window.output, n, &settings)?;
                    let count = copy_whole(&window.cache, &window.output, n, &settings)?;
                    ("text/plain", format!("whole-photo sliders copied to {count} photos").into_bytes())
                }
                ("/save", Some(n)) if own => {
                    adjust::save(&window.output, n, &settings)?;
                    ("text/plain", b"saved".to_vec())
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
