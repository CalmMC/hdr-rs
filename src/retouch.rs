//! Retouching that carries over. Each draft PSD gets a guide naming its layers. On the next run, masks painted and
//! layers hidden in that PSD are read back, kept as files under `<output>/edits`, and applied by drafts and full runs
//! alike. Nothing here depends on which photo it is.

use crate::img::Plane;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

pub const WINDOWS: &str = "all windows";
pub const BALCONY: &str = "balcony items";
/// Ends of layer names that are instructions to the reader, not part of the name.
const HINT: &str = " (paint this mask)";

/// A layer read from a PSD: its name, whether it is shown, and its mask over the whole picture.
pub struct Read {
    pub name: String,
    pub visible: bool,
    pub mask: Option<Vec<u8>>,
}

struct Cursor<'a> {
    d: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.d.len()).context("PSD file ends early")?;
        let out = &self.d[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into()?))
    }
    fn rect(&mut self) -> Result<[i32; 4]> {
        let mut r = [0; 4];
        for v in &mut r {
            *v = self.u32()? as i32;
        }
        Ok(r)
    }
}

/// One channel of `w` by `h` bytes, stored raw or run-length packed (what this program and Photoshop write at 8 bits).
fn channel(data: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    let mut c = Cursor { d: data, at: 0 };
    match c.u16()? {
        0 => Ok(c.take(w * h)?.to_vec()),
        1 => {
            let rows: Vec<usize> = (0..h).map(|_| c.u16().map(usize::from)).collect::<Result<_>>()?;
            let mut out = Vec::with_capacity(w * h);
            for n in rows {
                let mut row = Cursor { d: c.take(n)?, at: 0 };
                let start = out.len();
                while row.at < row.d.len() {
                    let k = row.u8()? as i8;
                    if k >= 0 {
                        out.extend_from_slice(row.take(k as usize + 1)?);
                    } else if k != -128 {
                        let v = row.u8()?;
                        out.extend(std::iter::repeat_n(v, 1 - k as isize as usize));
                    }
                }
                ensure!(out.len() - start == w, "a packed row has the wrong length");
            }
            Ok(out)
        }
        other => bail!("compression {other} is not supported: save the PSD with 8 bits per channel"),
    }
}

/// The layers of an 8-bit PSD, bottom first, with the picture's size.
pub fn read(path: &Path) -> Result<(usize, usize, Vec<Read>)> {
    let bytes = std::fs::read(path)?;
    let mut c = Cursor { d: &bytes, at: 0 };
    ensure!(c.take(4)? == b"8BPS" && c.u16()? == 1, "not a PSD file");
    c.take(8)?;
    let (h, w) = (c.u32()? as usize, c.u32()? as usize);
    ensure!(c.u16()? == 8, "only 8 bits per channel can be read back");
    c.take(2)?;
    for _ in 0..2 {
        let n = c.u32()? as usize;
        c.take(n)?;
    }
    c.take(8)?; // lengths of the layer section and of its layer part
    let count = (c.u16()? as i16).unsigned_abs() as usize;
    struct Record {
        name: String,
        visible: bool,
        channels: Vec<(i16, usize)>,
        mask: Option<([i32; 4], u8, bool)>,
    }
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        c.rect()?;
        let n = c.u16()?;
        let channels = (0..n).map(|_| Ok((c.u16()? as i16, c.u32()? as usize))).collect::<Result<Vec<_>>>()?;
        c.take(8)?; // signature and blend mode
        c.take(2)?;
        let flags = c.u8()?;
        c.take(1)?;
        let extra = c.u32()? as usize;
        let mut x = Cursor { d: c.take(extra)?, at: 0 };
        let mask_len = x.u32()? as usize;
        let mask = if mask_len >= 18 {
            let mut m = Cursor { d: x.take(mask_len)?, at: 0 };
            let r = m.rect()?;
            let (outside, mask_flags) = (m.u8()?, m.u8()?);
            Some((r, outside, mask_flags & 2 != 0))
        } else {
            x.take(mask_len)?;
            None
        };
        let ranges = x.u32()? as usize;
        x.take(ranges)?;
        let len = x.u8()? as usize;
        let mut name = String::from_utf8_lossy(x.take(len)?).into_owned();
        x.take((4 - (len + 1) % 4) % 4)?;
        // Photoshop also stores the full name in UTF-16
        while x.at + 12 <= x.d.len() {
            x.take(4)?;
            let key = x.take(4)?;
            let n = x.u32()? as usize;
            let body = x.take(n.min(x.d.len() - x.at))?;
            if key == b"luni" && body.len() >= 4 {
                let units: Vec<u16> = body[4..].chunks_exact(2).map(|p| u16::from_be_bytes([p[0], p[1]])).take(u32::from_be_bytes(body[..4].try_into()?) as usize).collect();
                name = String::from_utf16_lossy(&units).trim_end_matches('\0').to_string();
            }
        }
        records.push(Record { name, visible: flags & 2 == 0, channels, mask });
    }
    let mut out = Vec::with_capacity(count);
    for r in records {
        let mut mask = None;
        for (id, len) in r.channels {
            let data = c.take(len)?;
            if id != -2 {
                continue;
            }
            let Some((rect, outside, disabled)) = r.mask else { continue };
            let [top, left, bottom, right] = rect;
            let (mw, mh) = ((right - left).max(0) as usize, (bottom - top).max(0) as usize);
            let part = if mw * mh == 0 { Vec::new() } else { channel(data, mw, mh)? };
            let mut full = vec![if disabled { 255 } else { outside }; w * h];
            if !disabled {
                for y in 0..mh {
                    for x in 0..mw {
                        let (px, py) = (left + x as i32, top + y as i32);
                        if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                            full[py as usize * w + px as usize] = part[y * mw + x];
                        }
                    }
                }
            }
            mask = Some(full);
        }
        out.push(Read { name: r.name, visible: r.visible, mask });
    }
    Ok((w, h, out))
}

fn hash(bytes: &[u8]) -> String {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    format!("{:016x}", h.finish())
}

fn stamp(path: &Path) -> Result<String> {
    let m = std::fs::metadata(path)?;
    let t = m.modified()?.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    Ok(format!("{} {}", m.len(), t.as_nanos()))
}

fn short(name: &str) -> &str {
    name.strip_suffix(HINT).unwrap_or(name)
}

/// A layer name as a file name.
fn file_name(name: &str) -> String {
    name.chars().map(|c| if c.is_alphanumeric() || " -_()".contains(c) { c } else { '_' }).collect()
}

fn state_file(output: &Path, photo: &str) -> PathBuf {
    output.join("draft").join("state").join(format!("{photo}.json"))
}

fn masks_folder(output: &Path, photo: &str) -> PathBuf {
    output.join("edits").join(format!("{photo}.layers"))
}

fn load_json(path: &Path) -> Result<Value> {
    match std::fs::read_to_string(path) {
        Ok(s) => serde_json::from_str(&s).with_context(|| format!("{} is not valid JSON", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(json!({})),
        Err(e) => Err(e.into()),
    }
}

fn store_json(path: &Path, v: &Value) -> Result<()> {
    std::fs::create_dir_all(path.parent().context("no folder")?)?;
    std::fs::write(path, serde_json::to_string_pretty(v)?)?;
    Ok(())
}

/// Take in what was changed in this photo's PSD since it was written. Returns the names of the layers taken in.
/// The changed file itself is copied aside first, so nothing done in it is lost when it is written again.
pub fn collect(output: &Path, photo: &str) -> Result<Vec<String>> {
    let psd = output.join("draft").join("psd").join(format!("{photo}.psd"));
    let mut state = load_json(&state_file(output, photo))?;
    let Some(written) = state["stamp"].as_str().map(str::to_string) else { return Ok(Vec::new()) };
    if !psd.exists() || stamp(&psd)? == written {
        return Ok(Vec::new());
    }
    let aside = output.join("draft").join("psd").join("_retouched");
    std::fs::create_dir_all(&aside)?;
    std::fs::copy(&psd, aside.join(format!("{photo}.{}.psd", state["iteration"].as_u64().unwrap_or(0))))?;
    let (w, h, layers) = read(&psd).with_context(|| format!("read your changes from {}", psd.display()))?;
    let choices_file = output.join("draft").join("choices").join(format!("{photo}.json"));
    let mut choices: Map<String, Value> = load_json(&choices_file)?.as_object().cloned().unwrap_or_default();
    let mut taken = Vec::new();
    let mut chosen = false;
    for l in layers {
        let name = short(&l.name).to_string();
        let before = &state["layers"][&name];
        if let Some(mask) = &l.mask
            && before["hash"].as_str() != Some(hash(mask).as_str())
        {
            let folder = masks_folder(output, photo);
            std::fs::create_dir_all(&folder)?;
            image::save_buffer(folder.join(format!("{}.png", file_name(&name))), mask, w as u32, h as u32, image::ColorType::L8)?;
            taken.push(name.clone());
        }
        if let Some(shown) = before["visible"].as_bool()
            && shown != l.visible
            && name != WINDOWS
            && name != BALCONY
        {
            if l.visible {
                choices.remove(&name);
            } else {
                choices.insert(name.clone(), json!("keep"));
            }
            chosen = true;
            if !taken.contains(&name) {
                taken.push(name);
            }
        }
    }
    if chosen {
        store_json(&choices_file, &Value::Object(choices))?;
    }
    state["stamp"] = json!(stamp(&psd)?); // taken in: not to be read twice if this run stops early
    store_json(&state_file(output, photo), &state)?;
    Ok(taken)
}

/// Whether the user switched a layer off in an earlier PSD of this photo.
pub fn hidden(output: &Path, photo: &str, layer: &str) -> Result<bool> {
    let choices = load_json(&output.join("draft").join("choices").join(format!("{photo}.json")))?;
    Ok(choices[layer].as_str() == Some("keep"))
}

/// The hand-painted masks of a photo, by layer name, at the size asked for.
pub fn painted(output: &Path, photo: &str, w: usize, h: usize) -> Result<Vec<(String, Plane)>> {
    let folder = masks_folder(output, photo);
    let Ok(entries) = std::fs::read_dir(&folder) else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for e in entries {
        let path = e?.path();
        if path.extension().is_none_or(|x| x != "png") {
            continue;
        }
        let name = path.file_stem().context("no name")?.to_string_lossy().into_owned();
        let im = image::open(&path).with_context(|| format!("open {}", path.display()))?.into_luma8();
        let mask = Plane::from_vec(im.width() as usize, im.height() as usize, im.into_raw().iter().map(|&v| v as f32 / 255.0).collect());
        let mask = if (mask.w, mask.h) == (w, h) { mask } else { crate::img::resize_linear(&mask, w, h) };
        out.push((name, mask));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// What the guide says about one layer.
pub struct Entry {
    pub name: String,
    pub treatment: &'static str,
}

fn place(mask: &[u8], w: usize, h: usize) -> (f32, String) {
    let (mut n, mut sx, mut sy) = (0usize, 0usize, 0usize);
    for (i, _) in mask.iter().enumerate().filter(|p| *p.1 > 127) {
        (n, sx, sy) = (n + 1, sx + i % w, sy + i / w);
    }
    if n == 0 {
        return (0.0, "empty".into());
    }
    let third = |v: usize, size: usize, names: [&'static str; 3]| names[(v * 3 / n / size).min(2)];
    let at = format!("{} {}", third(sy, h, ["top", "middle", "bottom"]), third(sx, w, ["left", "centre", "right"]));
    (100.0 * n as f32 / (w * h) as f32, at)
}

/// Record the PSD just written and write its guide.
pub fn record(output: &Path, photo: &str, entries: &[Entry], taken: &[String]) -> Result<()> {
    let psd = output.join("draft").join("psd").join(format!("{photo}.psd"));
    let (w, h, layers) = read(&psd)?;
    let old = load_json(&state_file(output, photo))?;
    let iteration = old["iteration"].as_u64().unwrap_or(0) + 1;
    let mut history: Vec<Value> = old["history"].as_array().cloned().unwrap_or_default();
    history.push(json!(match taken.is_empty() {
        true => format!("run {iteration}: no new retouching"),
        false => format!("run {iteration}: took in your changes to {}", taken.join(", ")),
    }));
    let mut kept = Map::new();
    for l in &layers {
        kept.insert(short(&l.name).to_string(), json!({ "hash": l.mask.as_ref().map(|m| hash(m)), "visible": l.visible }));
    }
    store_json(&state_file(output, photo), &json!({ "iteration": iteration, "stamp": stamp(&psd)?, "layers": kept, "history": history }))?;

    let painted: Vec<String> = painted(output, photo, w, h)?.into_iter().map(|p| p.0).collect();
    let mut rows = String::new();
    for l in layers.iter().rev() {
        let name = short(&l.name);
        let treatment = entries.iter().find(|e| e.name == name).map_or("", |e| e.treatment);
        let (share, at) = l.mask.as_ref().map_or((100.0, "whole picture".into()), |m| place(m, w, h));
        let by_hand = if painted.contains(&file_name(name)) { "yes" } else { "" };
        rows += &format!("| {} | {treatment} | {share:.1}% | {at} | {} | {by_hand} |\n", l.name, if l.visible { "shown" } else { "hidden" });
    }
    let past: String = history.iter().filter_map(Value::as_str).map(|s| format!("- {s}\n")).collect();
    let guide = format!(
        "# Retouching {photo}\n\nRun {iteration}. File to edit: `{photo}.psd` in this folder.\n\n{}\n## Layers, top first\n\n| Layer | Treatment | Covers | Where | State | Painted by hand |\n|---|---|---|---|---|---|\n{rows}\n## History\n\n{past}",
        HOW.replace("<photo>", photo)
    );
    std::fs::write(psd.with_extension("retouch.md"), guide)?;
    Ok(())
}

const HOW: &str = "## How to retouch

1. Open the PSD, click a layer's **mask** (the black and white thumbnail) and paint: white adds to that part, black takes
   away. Keep the layer names.
2. To leave one part as it was developed, hide its layer.
3. **all windows** is the one mask for everything seen through glass. **balcony items** starts empty: paint the
   furniture and rails into it.
4. To add a part that has no layer, make a new layer with a mask and name it by its kind and a free number, such as
   `wall 90`, `door 90`, `bed 90` or `picture 90`.
5. Save as PSD, 8 bits per channel, under the same name. Then run the draft again, or the full run.

What the next run keeps: **masks and hidden layers**. Brush strokes on the picture itself and adjustment layers are not
read; your saved file is copied to `_retouched` before it is rewritten. Painted masks are stored in
`edits/<photo>.layers/`; delete a PNG there to return that part to automatic. To change a part's treatment, edit
`choices/<photo>.json`, for example {\"door 1\": \"keep\"}. Treatments: white, ceiling, own, picture, lamp, rest, keep.

A layer's picture reaches a little beyond its mask. Painting further out than that shows no change in Photoshop, but the
next run still applies it.
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::img::Rgb;
    use crate::psd;

    fn draw(folder: &Path, mask: &Plane, shown: bool) {
        let rgb: Rgb = std::array::from_fn(|c| Plane::new(mask.w, mask.h, 0.2 * (c + 1) as f32));
        let layers = [
            psd::Layer { name: "room exposure", rgb: &rgb, mask: None, visible: true },
            psd::Layer { name: "door 1", rgb: &rgb, mask: Some(mask), visible: shown },
        ];
        psd::write(&folder.join("draft").join("psd").join("p.psd"), &rgb, &layers).unwrap();
    }

    #[test]
    fn painting_and_hiding_are_taken_into_the_next_run() {
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("retouch_test");
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(out.join("draft").join("psd")).unwrap();
        let square = |x0: usize| Plane::from_fn(300, 200, |x, y| (x >= x0 && x < x0 + 50 && (60..120).contains(&y)) as u8 as f32);
        draw(&out, &square(40), true);
        record(&out, "p", &[Entry { name: "door 1".into(), treatment: "own" }], &[]).unwrap();
        assert!(collect(&out, "p").unwrap().is_empty(), "an untouched file was read as retouched");
        std::thread::sleep(std::time::Duration::from_millis(20));
        draw(&out, &square(170), false);
        assert_eq!(collect(&out, "p").unwrap(), ["door 1"]);
        let masks = painted(&out, "p", 300, 200).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!((masks[0].1.d[80 * 300 + 180], masks[0].1.d[80 * 300 + 50]), (1.0, 0.0));
        let choices = std::fs::read_to_string(out.join("draft").join("choices").join("p.json")).unwrap();
        assert!(choices.contains("keep"), "hiding was not taken in: {choices}");
        assert!(out.join("draft").join("psd").join("_retouched").join("p.1.psd").exists());
    }

    #[test]
    fn packed_channels_unpack() {
        // two rows of four: a run of one value, then four literal bytes
        let data = [0, 1, 0, 2, 0, 5, 253, 7, 3, 1, 2, 3, 4];
        assert_eq!(channel(&data, 4, 2).unwrap(), [7, 7, 7, 7, 1, 2, 3, 4]);
    }
}
