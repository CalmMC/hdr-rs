//! Styles read from Lightroom preset files (`config/styles/*.xmp`) or look-up tables (`*.cube`, HaldCLUT `*.png`), and the whites and blacks sliders. They lie on top
//! of the finished photo with the other adjustments. Adobe does not publish its formulas: these follow what each slider
//! is for, not Adobe's numbers, so a preset looks alike here rather than the same.

use crate::img::{gauss, Plane, Rgb};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::path::PathBuf;

/// A preset is written for one raw file. Merging the brackets has already held the highlights and opened the shadows,
/// so only this share of those two sliders is applied again.
const AFTER_MERGE: f32 = 0.35;

const BANDS: [(&str, f32); 8] =
    [("Red", 0.0), ("Orange", 30.0), ("Yellow", 60.0), ("Green", 120.0), ("Aqua", 180.0), ("Blue", 240.0), ("Purple", 275.0), ("Magenta", 315.0)];

/// The sliders of a preset, each as a share of its full range (-1 to 1).
#[derive(Clone, Debug, Default)]
pub struct Style {
    contrast: f32,
    highlights: f32,
    shadows: f32,
    whites: f32,
    blacks: f32,
    texture: f32,
    clarity: f32,
    dehaze: f32,
    vibrance: f32,
    saturation: f32,
    /// parametric curve: shadows, darks, lights, highlights
    regions: [f32; 4],
    /// point curve, from and to, 0 to 1
    curve: Vec<(f32, f32)>,
    /// hue shift, saturation, luminance per band
    bands: [[f32; 3]; 8],
    /// colour put into the shadows and into the highlights: hue in degrees, strength
    tint: [(f32, f32); 2],
    /// a look-up table used as it is, in place of the sliders
    lut: Option<std::sync::Arc<Lut>>,
}

/// The kinds of file a profile can be.
pub const KINDS: [&str; 3] = ["xmp", "cube", "png"];

/// What colour each colour becomes: size³ entries, red changing fastest, for inputs from `low` to `high`.
#[derive(Debug)]
struct Lut {
    size: usize,
    low: [f32; 3],
    high: [f32; 3],
    d: Vec<[f32; 3]>,
}

impl Lut {
    fn cube(text: &str) -> Result<Lut> {
        let (mut size, mut low, mut high, mut d) = (0, [0.0; 3], [1.0; 3], Vec::new());
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (first, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            let three = |text: &str| -> Result<[f32; 3]> {
                let v: Vec<f32> = text.split_whitespace().map(str::parse).collect::<std::result::Result<_, _>>()?;
                v.try_into().ok().filter(|v: &[f32; 3]| v.iter().all(|v| v.is_finite())).context("three numbers were expected")
            };
            match first {
                "TITLE" => {}
                "LUT_1D_SIZE" => anyhow::bail!("only 3D tables are supported"),
                "LUT_3D_SIZE" => size = rest.trim().parse()?,
                "DOMAIN_MIN" => low = three(rest)?,
                "DOMAIN_MAX" => high = three(rest)?,
                _ if first.starts_with(|c: char| c.is_ascii_alphabetic()) => {}
                _ => d.push(three(line)?),
            }
        }
        anyhow::ensure!((2..=144).contains(&size) && d.len() == size * size * size, "not a complete .cube table");
        anyhow::ensure!((0..3).all(|c| high[c] > low[c]), "the table's domain is empty");
        Ok(Lut { size, low, high, d })
    }

    /// A HaldCLUT: a square picture of side level³ holding a table of level² per colour.
    fn hald(bytes: &[u8]) -> Result<Lut> {
        let picture = image::load_from_memory(bytes)?.to_rgb16();
        let side = picture.width();
        let level = (side as f64).cbrt().round() as u32;
        anyhow::ensure!(picture.height() == side && (2..=12).contains(&level) && level.pow(3) == side, "not a HaldCLUT picture");
        let d = picture.pixels().map(|p| p.0.map(|v| v as f32 / 65535.0)).collect();
        Ok(Lut { size: (level * level) as usize, low: [0.0; 3], high: [1.0; 3], d })
    }

    /// Between the eight nearest entries.
    fn at(&self, c: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let place: [(usize, f32); 3] = std::array::from_fn(|k| {
            let v = ((c[k] - self.low[k]) / (self.high[k] - self.low[k])).clamp(0.0, 1.0) * (n - 1) as f32;
            let i = (v as usize).min(n - 2);
            (i, v - i as f32)
        });
        let mut out = [0.0; 3];
        for corner in 0..8 {
            let (mut index, mut weight, mut step) = (0, 1.0, 1);
            for (k, &(i, t)) in place.iter().enumerate() {
                let up = corner >> k & 1;
                index += (i + up) * step;
                weight *= if up == 1 { t } else { 1.0 - t };
                step *= n;
            }
            for k in 0..3 {
                out[k] += weight * self.d[index][k];
            }
        }
        out.map(|v| v.clamp(0.0, 1.0))
    }
}

/// `crs:Name="value"` or `<crs:Name>value</crs:Name>`.
fn value(text: &str, name: &str) -> Option<f32> {
    let found = [(format!("crs:{name}=\""), '"'), (format!("<crs:{name}>"), '<')]
        .iter()
        .find_map(|(start, end)| text.split_once(start.as_str())?.1.split(*end).next())?;
    found.trim().trim_start_matches('+').parse().ok().filter(|v: &f32| v.is_finite())
}

impl Style {
    /// Read a profile file of one of the `KINDS`.
    pub fn read(bytes: &[u8], kind: &str) -> Result<Style> {
        let table = match kind.to_ascii_lowercase().as_str() {
            "cube" => Lut::cube(&String::from_utf8_lossy(bytes))?,
            "png" => Lut::hald(bytes)?,
            _ => return Style::parse(&String::from_utf8_lossy(bytes)),
        };
        Ok(Style { lut: Some(std::sync::Arc::new(table)), ..Default::default() })
    }

    pub fn parse(text: &str) -> Result<Style> {
        anyhow::ensure!(text.contains("camera-raw-settings"), "not a Lightroom preset");
        let share = |name: &str| (value(text, name).unwrap_or(0.0) / 100.0).clamp(-1.0, 1.0);
        let curve = text
            .split_once("<crs:ToneCurvePV2012>")
            .and_then(|(_, rest)| rest.split_once("</crs:ToneCurvePV2012>"))
            .map(|(list, _)| {
                list.split("<rdf:li>")
                    .skip(1)
                    .filter_map(|item| {
                        let (x, y) = item.split('<').next()?.split_once(',')?;
                        Some((x.trim().parse::<f32>().ok()? / 255.0, y.trim().parse::<f32>().ok()? / 255.0))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Ok(Style {
            contrast: share("Contrast2012"),
            highlights: share("Highlights2012"),
            shadows: share("Shadows2012"),
            whites: share("Whites2012"),
            blacks: share("Blacks2012"),
            texture: share("Texture"),
            clarity: share("Clarity2012"),
            dehaze: share("Dehaze"),
            vibrance: share("Vibrance"),
            saturation: share("Saturation"),
            regions: ["ParametricShadows", "ParametricDarks", "ParametricLights", "ParametricHighlights"].map(share),
            curve: if curve.windows(2).all(|p| p[1].0 > p[0].0) { curve } else { Vec::new() },
            bands: BANDS.map(|(band, _)| ["Hue", "Saturation", "Luminance"].map(|what| share(&format!("{what}Adjustment{band}")))),
            tint: [("SplitToningShadowHue", "SplitToningShadowSaturation"), ("SplitToningHighlightHue", "SplitToningHighlightSaturation")]
                .map(|(hue, much)| (value(text, hue).unwrap_or(0.0), share(much).max(0.0))),
            lut: None,
        })
    }

    /// The window's own whole-photo sliders as a style, at their full strength (see `adjust::DEVELOP`).
    pub fn from_develop(v: &[f32; crate::adjust::DEVELOP_COUNT]) -> Style {
        Style {
            contrast: v[1],
            highlights: v[2] / AFTER_MERGE,
            shadows: v[3] / AFTER_MERGE,
            texture: v[4],
            clarity: v[5],
            dehaze: v[6],
            vibrance: v[7],
            saturation: v[8],
            regions: [v[11], v[12], v[13], v[14]],
            tint: [(v[15] * 360.0, v[16].max(0.0)), (v[17] * 360.0, v[18].max(0.0))],
            bands: std::array::from_fn(|i| [v[19 + 3 * i], v[20 + 3 * i], v[21 + 3 * i]]),
            ..Default::default()
        }
    }

    /// Where a brightness (0 to 1, as shown) ends up.
    fn tone(&self, v: f32) -> f32 {
        let bump = |centre: f32, width: f32| (-((v - centre) / width).powi(2)).exp() * (4.0 * v * (1.0 - v)).min(1.0);
        let mut out = v + self.contrast * 0.6 * v * (1.0 - v) * (v - 0.5) * 2.0;
        out += AFTER_MERGE * 0.22 * (self.highlights * bump(0.75, 0.18) + self.shadows * bump(0.25, 0.18));
        out += [0.125, 0.375, 0.625, 0.875].iter().zip(self.regions).map(|(&c, r)| 0.12 * r * bump(c, 0.14)).sum::<f32>();
        out = curve(&self.curve, out.clamp(0.0, 1.0));
        ends(out, self.whites, self.blacks)
    }
}

/// Whites moves the bright end and blacks the dark end; each fades out towards the other.
fn ends(v: f32, whites: f32, blacks: f32) -> f32 {
    (v + whites * 0.12 * v.powi(4) + blacks * 0.12 * (1.0 - v).powi(4)).clamp(0.0, 1.0)
}

/// Straight lines between the points of the curve.
fn curve(points: &[(f32, f32)], v: f32) -> f32 {
    match points.windows(2).find(|p| v >= p[0].0 && v <= p[1].0) {
        Some(p) => p[0].1 + (v - p[0].0) / (p[1].0 - p[0].0) * (p[1].1 - p[0].1),
        None => v,
    }
}

fn hue_of([r, g, b]: [f32; 3]) -> (f32, f32) {
    let (high, low) = (r.max(g).max(b), r.min(g).min(b));
    let span = high - low;
    if span < 1e-5 {
        return (0.0, 0.0);
    }
    let h = if high == r { (g - b) / span } else if high == g { (b - r) / span + 2.0 } else { (r - g) / span + 4.0 };
    ((h * 60.0).rem_euclid(360.0), span / high.max(1e-5))
}

/// A fully coloured pixel of one hue, less its own brightness.
fn colour_of(hue: f32) -> [f32; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let c = [0.0, 4.0, 2.0].map(|shift| (((h + shift) % 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0));
    let l = luma(c);
    c.map(|v| v - l)
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The colour sliders of one pixel: the mixer per band, then vibrance and saturation.
fn colours(style: &Style, c: [f32; 3]) -> [f32; 3] {
    let l = luma(c);
    let (hue, much) = hue_of(c);
    // the two bands on either side of the hue share it
    let n = BANDS.len();
    let i = (0..n).rev().find(|&i| hue >= BANDS[i].1).unwrap_or(n - 1);
    let (from, to) = (BANDS[i].1, BANDS[(i + 1) % n].1);
    let t = (hue - from).rem_euclid(360.0) / (to - from).rem_euclid(360.0);
    let mixed: [f32; 3] = std::array::from_fn(|k| style.bands[i][k] * (1.0 - t) + style.bands[(i + 1) % n][k] * t);
    // greys and whites have no hue to speak of: the mixer leaves them alone
    let coloured = (much * 3.0).min(1.0);
    let mut chroma = c.map(|v| v - l);
    if mixed[0] != 0.0 {
        let (s, k) = (mixed[0] * coloured * 30f32.to_radians()).sin_cos();
        let grey = 0.57735;
        let cross = [grey * (chroma[2] - chroma[1]), grey * (chroma[0] - chroma[2]), grey * (chroma[1] - chroma[0])];
        let along = grey * grey * (chroma[0] + chroma[1] + chroma[2]);
        chroma = std::array::from_fn(|j| chroma[j] * k + cross[j] * s + along * (1.0 - k));
    }
    let strength = (1.0 + mixed[1] * coloured) * (1.0 + style.saturation) * (1.0 + style.vibrance * (1.0 - much));
    let light = l + 0.2 * mixed[2] * coloured * 4.0 * l * (1.0 - l);
    chroma.map(|v| light + v * strength.max(0.0))
}

/// Lay a style on the picture at `amount` (0 to 1), then the whites and blacks sliders.
pub fn apply(picture: &mut Rgb, style: Option<&Style>, amount: f32, whites: f32, blacks: f32) {
    let (w, h) = (picture[0].w, picture[0].h);
    let amount = amount.clamp(0.0, 1.0);
    let style = style.filter(|_| amount > 0.0);
    if style.is_none() && whites == 0.0 && blacks == 0.0 {
        return;
    }
    // local contrast is measured on the picture as it came, at sizes that follow the picture's own
    let brightness = Plane::from_vec(w, h, (0..w * h).into_par_iter().map(|i| luma([0, 1, 2].map(|c| picture[c].d[i]))).collect());
    let local = style.filter(|s| s.texture != 0.0 || s.clarity != 0.0).map(|_| (gauss(&brightness, w as f32 * 0.0015), gauss(&brightness, w as f32 * 0.015)));
    let table: Vec<f32> = (0..=1024)
        .map(|i| {
            let v = i as f32 / 1024.0;
            let styled = style.map_or(v, |s| v + amount * (s.tone(v) - v));
            ends(styled, whites, blacks)
        })
        .collect();
    let out: Vec<[f32; 3]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut c = [0, 1, 2].map(|p| picture[p].d[i]);
            let l = brightness.d[i];
            if let Some(s) = style {
                let mut styled = s.lut.as_ref().map_or(c, |t| t.at(c));
                if let Some((fine, wide)) = &local {
                    // limited, so that strong edges get no halo
                    let detail = 0.8 * s.texture * (l - fine.d[i]).clamp(-0.08, 0.08) + 0.6 * s.clarity * (l - wide.d[i]).clamp(-0.1, 0.1) * 4.0 * l * (1.0 - l);
                    styled = styled.map(|v| v + detail);
                }
                if s.dehaze != 0.0 {
                    let black = 0.04 * s.dehaze;
                    styled = styled.map(|v| (v - black) / (1.0 - black));
                }
                styled = colours(s, styled);
                for ((hue, much), weight) in s.tint.into_iter().zip([(1.0 - l) * (1.0 - l), l * l]) {
                    let add = colour_of(hue);
                    styled = std::array::from_fn(|p| styled[p] + add[p] * much * 0.2 * weight);
                }
                c = std::array::from_fn(|p| c[p] + amount * (styled[p] - c[p]));
            }
            // the tone moves the brightness and keeps the colour
            let now = luma(c).clamp(0.0, 1.0);
            let at = now * 1024.0;
            let k = (at as usize).min(1023);
            let step = table[k] + (table[k + 1] - table[k]) * (at - k as f32) - now;
            c.map(|v| (v + step).clamp(0.0, 1.0))
        })
        .collect();
    for (p, plane) in picture.iter_mut().enumerate() {
        plane.d.par_iter_mut().zip(&out).for_each(|(v, c)| *v = c[p]);
    }
}

/// Whether a profile is a filter (a look-up table) and not a preset of sliders.
pub fn is_filter(name: &str) -> bool {
    file_of(name).is_ok_and(|f| !is_preset(&f))
}

/// The folder of preset files beside the program.
fn folder() -> Option<PathBuf> {
    Some(crate::find_config().ok()?.join("styles"))
}

/// The styles there are, by file name.
pub fn names() -> Vec<String> {
    let mut all: Vec<String> = folder()
        .and_then(|f| std::fs::read_dir(f).ok())
        .into_iter()
        .flatten()
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|e| KINDS.iter().any(|k| e.eq_ignore_ascii_case(k))))
        .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .collect();
    all.sort();
    all.dedup();
    all
}

pub fn named(name: &str) -> Result<Style> {
    let file = file_of(name)?;
    let kind = file.extension().and_then(|e| e.to_str()).unwrap_or_default().to_string();
    Style::read(&std::fs::read(&file).with_context(|| format!("read {}", file.display()))?, &kind)
}

/// Put every JPEG of a folder through a profile, into another folder. The originals are only read.
pub fn folder_to(input: &std::path::Path, output: &std::path::Path, name: &str) -> Result<usize> {
    let style = named(name)?;
    std::fs::create_dir_all(output).with_context(|| format!("create {}", output.display()))?;
    anyhow::ensure!(input.canonicalize()? != output.canonicalize()?, "give another folder for the results");
    let mut done = 0;
    for entry in std::fs::read_dir(input)? {
        let path = entry?.path();
        let jpeg = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
        let Some(file) = path.file_name().filter(|_| jpeg && path.is_file()) else { continue };
        let shot = crate::io::Shot::read(&path).map_or(1, |s| s.orientation);
        let linear: [f32; 256] = std::array::from_fn(|v| v as f32 / 255.0);
        let mut picture = crate::io::jpeg_linear(&crate::io::jpeg_bytes(&path)?, &linear, shot);
        apply(&mut picture, Some(&style), 1.0, 0.0, 0.0);
        crate::io::save_jpeg(&output.join(file), &picture, 95)?;
        done += 1;
    }
    Ok(done)
}

/// The sliders a profile can be made from here.
pub const SLIDERS: [&str; 10] = ["Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Texture", "Clarity2012", "Dehaze", "Vibrance", "Saturation"];

const BLANK: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
   xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Normal">
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"#;

/// The text of a profile with some sliders set: `base` (a profile's name, or empty for a blank one) keeps everything
/// else it has, such as its curve and colour mixer.
pub fn edited(base: &str, values: &serde_json::Value) -> Result<String> {
    let mut text = if base.is_empty() {
        BLANK.to_string()
    } else {
        let file = file_of(base)?;
        anyhow::ensure!(is_preset(&file), "a LUT filter is used as it is; choose None or a preset to make your own");
        std::fs::read_to_string(file)?
    };
    for key in SLIDERS {
        let Some(v) = values[key].as_f64() else { continue };
        let v = format!("{:+}", v.clamp(-100.0, 100.0).round() as i32);
        let mut replaced = false;
        for (start, end) in [(format!("crs:{key}=\""), '"'), (format!("<crs:{key}>"), '<')] {
            if let Some(from) = text.find(&start).map(|at| at + start.len())
                && let Some(length) = text[from..].find(end)
            {
                text.replace_range(from..from + length, &v);
                replaced = true;
                break;
            }
        }
        if !replaced {
            let at = text.find("<rdf:Description").map(|at| at + "<rdf:Description".len()).context("not a Lightroom preset")?;
            text.insert_str(at, &format!(" crs:{key}=\"{v}\""));
        }
    }
    Ok(text)
}

/// A profile's slider values, for starting a new one from it.
pub fn values(name: &str) -> Result<serde_json::Value> {
    let file = if name.is_empty() { None } else { Some(file_of(name)?) };
    let text = match file.filter(|f| is_preset(f)) {
        Some(f) => std::fs::read_to_string(f)?,
        None => String::new(),
    };
    Ok(SLIDERS.iter().map(|k| (k.to_string(), serde_json::json!(value(&text, k).unwrap_or(0.0)))).collect::<serde_json::Map<_, _>>().into())
}

fn file_of(name: &str) -> Result<PathBuf> {
    anyhow::ensure!(names().iter().any(|n| n == name), "there is no profile called {name} in config/styles");
    let folder = folder().context("no config folder")?;
    KINDS.iter().map(|k| folder.join(format!("{name}.{k}"))).find(|f| f.is_file()).context("the profile's file is gone")
}

fn is_preset(file: &std::path::Path) -> bool {
    file.extension().is_some_and(|e| e.eq_ignore_ascii_case("xmp"))
}

/// Keep a profile under a name, over one of that name.
pub fn save(name: &str, text: &str) -> Result<()> {
    keep(name, "xmp", text.as_bytes())
}

/// Keep a profile file of one of the `KINDS`, over one of that name and kind.
pub fn keep(name: &str, kind: &str, bytes: &[u8]) -> Result<()> {
    let name = name.trim();
    let kind = kind.to_ascii_lowercase();
    anyhow::ensure!(KINDS.contains(&kind.as_str()), "a profile is an .xmp, a .cube or a HaldCLUT .png");
    anyhow::ensure!(!name.is_empty() && name.len() <= 40 && name.chars().all(|c| c.is_alphanumeric() || " -_&".contains(c)), "a name is up to 40 letters, digits, spaces, &, - or _");
    Style::read(bytes, &kind)?;
    let folder = folder().context("no config folder")?;
    anyhow::ensure!(KINDS.iter().all(|k| *k == kind || !folder.join(format!("{name}.{k}")).is_file()), "another kind of profile already has that name");
    std::fs::create_dir_all(&folder)?;
    std::fs::write(folder.join(format!("{name}.{kind}")), bytes)?;
    Ok(())
}

pub fn delete(name: &str) -> Result<()> {
    Ok(std::fs::remove_file(file_of(name)?)?)
}

/// What the cached pictures of a profile are called: its name and a mark of its contents, so that changing the profile
/// makes them anew. Nothing for no profile.
pub fn tag(name: &str) -> Result<String> {
    use std::hash::{Hash, Hasher};
    if name.is_empty() {
        return Ok(String::new());
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::read(file_of(name)?)?.hash(&mut h);
    include_str!("style.rs").hash(&mut h);
    Ok(format!("@{name}-{:08x}", h.finish() as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRESET: &str = r#"<x xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Whites2012="+50" crs:Saturation="-100">
        <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 140</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012></x>"#;

    fn picture() -> Rgb {
        [0.8, 0.5, 0.2].map(|v| Plane::new(16, 8, v))
    }

    #[test]
    fn a_preset_is_read_and_scales_with_its_amount() {
        let style = Style::parse(PRESET).unwrap();
        assert_eq!((style.whites, style.saturation, style.curve.len()), (0.5, -1.0, 3));
        let mut full = picture();
        apply(&mut full, Some(&style), 1.0, 0.0, 0.0);
        assert!((full[0].d[0] - full[2].d[0]).abs() < 1e-4, "saturation -100 leaves grey");
        let mut none = picture();
        apply(&mut none, Some(&style), 0.0, 0.0, 0.0);
        assert_eq!(none[0].d[0], 0.8);
    }

    #[test]
    fn a_profile_is_made_from_sliders() {
        let text = edited("", &serde_json::json!({ "Contrast2012": 25, "Vibrance": -300 })).unwrap();
        let style = Style::parse(&text).unwrap();
        assert_eq!((style.contrast, style.vibrance), (0.25, -1.0));
    }

    #[test]
    fn whites_and_blacks_move_their_own_end() {
        assert!(ends(0.9, 1.0, 0.0) - 0.9 > 0.05 && ends(0.1, 1.0, 0.0) - 0.1 < 0.001);
        assert!(0.1 - ends(0.1, 0.0, -1.0) > 0.05 && 0.9 - ends(0.9, 0.0, -1.0) < 0.001);
    }

    #[test]
    fn a_look_up_table_is_read_and_applied() {
        // red and blue change places
        let mut cube = String::from("TITLE \"swap\"\nLUT_3D_SIZE 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    cube += &format!("{b} {g} {r}\n");
                }
            }
        }
        let style = Style::read(cube.as_bytes(), "CUBE").unwrap();
        let mut out = picture();
        apply(&mut out, Some(&style), 1.0, 0.0, 0.0);
        assert!((out[0].d[0] - 0.2).abs() < 1e-3 && (out[2].d[0] - 0.8).abs() < 1e-3);
        assert!(Style::read(b"LUT_3D_SIZE 3\n0 0 0\n", "cube").is_err());
    }
}
