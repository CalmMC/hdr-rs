//! Look settings: the same JSON files the Python version reads (preset and lens profile).

use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Settings {
    pub wall: f32,
    pub hl: f32,
    pub cap: f32,
    pub detail: f32,
    pub shadows: f32,
    pub contrast: f32,
    pub clarity: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub sharpen: f32,
    pub nr: f32,
    pub defringe: f32,
    pub window: f32,
    pub win_dn: f32,
    pub reflections: f32,
    pub dehaze: f32,
    pub view_level: f32,
    /// (band centre in degrees, hue shift, saturation, luminance)
    pub hsl: Vec<(f32, f32, f32, f32)>,
    pub lamps: String,
    pub distortion: Vec<f32>,
    pub vignetting: Vec<f32>,
    /// Focal length of the lens the two tables were measured on; other lenses are left uncorrected.
    pub lens_focal: Option<f32>,
}

impl Settings {
    /// The settings for one bracket: without the lens tables if it was taken with another lens.
    pub fn for_lens(&self, focal: Option<f32>) -> Settings {
        let mut own = self.clone();
        if let Some(measured) = self.lens_focal
            && !focal.is_some_and(|f| (f - measured).abs() <= 0.03 * measured)
        {
            own.distortion.clear();
            own.vignetting.clear();
        }
        own
    }
}

const HSL_CENTERS: [(&str, f32); 8] =
    [("red", 40.0), ("orange", 65.0), ("yellow", 100.0), ("green", 140.0), ("aqua", 195.0), ("blue", 270.0), ("purple", 315.0), ("magenta", 350.0)];

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

impl Settings {
    /// `dir` holds preset_realestate.json and lens_profile.json.
    pub fn load(dir: &Path, lamps: &str) -> Result<Settings> {
        let p = read_json(&dir.join("preset_realestate.json"))?;
        let get = |k: &str, d: f32| p.get(k).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(d);
        let hsl = HSL_CENTERS
            .iter()
            .filter_map(|&(name, centre)| {
                let band = p.get("hsl")?.get(name)?;
                let v = |k: &str| band.get(k).and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let (h, s, l) = (v("hue"), v("sat"), v("lum"));
                (h != 0.0 || s != 0.0 || l != 0.0).then_some((centre, h, s, l))
            })
            .collect();
        let lens = read_json(&dir.join("lens_profile.json")).ok();
        let table = |k: &str| -> Vec<f32> {
            lens.as_ref()
                .and_then(|j| j.get(k))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).map(|v| v as f32).collect())
                .unwrap_or_default()
        };
        Ok(Settings {
            wall: get("wall", 0.80),
            hl: get("hl", 0.6),
            cap: get("cap", 0.40),
            detail: get("detail", 1.05),
            shadows: get("shadows", 0.78),
            contrast: get("contrast", 0.10),
            clarity: get("clarity", 0.25),
            vibrance: get("vibrance", 0.18),
            saturation: get("saturation", 1.0),
            sharpen: get("sharpen", 0.55),
            nr: get("nr", 0.7),
            defringe: get("defringe", 0.85),
            window: get("window", 0.9),
            win_dn: get("win_dn", 1.0),
            reflections: get("reflections", 0.9),
            dehaze: get("dehaze", 0.0),
            view_level: get("view_level", 0.85),
            hsl,
            lamps: lamps.to_string(),
            distortion: table("distortion16"),
            vignetting: table("vignetting32"),
            lens_focal: lens.as_ref().and_then(|j| j.get("focal_length_mm")).and_then(Value::as_f64).map(|v| v as f32),
        })
    }
}
