//! Adjustments the user sets (in the live window or `<output>/settings/<photo>.json`). They lie on top of the finished
//! photo, so changing one redoes nothing before it. All zero leaves the photo untouched.

use crate::gpu::Gpu;
use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wgpu::util::DeviceExt;

pub const NAMES: [&str; 7] = ["room_light", "room_warmth", "window_light", "window_warmth", "window_colour", "colour", "shadows"];

/// One number per name in `NAMES`, each from -1 to 1.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Values(pub [f32; NAMES.len()]);

impl Values {
    pub fn untouched(&self) -> bool {
        self.0.iter().all(|&v| v == 0.0)
    }

    pub fn from(get: impl Fn(&str) -> Option<f32>) -> Values {
        Values(NAMES.map(|n| get(n).filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0)))
    }
}

/// The profile a photo starts from (a preset in `config/styles`, laid on before our own clean-ups; None follows the
/// set's choice, empty is none) and the two sliders that lie on top.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Look {
    pub style: Option<String>,
    /// lay the profile before the clean-ups instead of on their result. The clean-ups then take some of its calmer
    /// colours for stains, so this is not the usual way.
    pub early: bool,
    /// white balance: warmer to the right, and towards magenta
    pub temperature: f32,
    pub tint: f32,
    pub whites: f32,
    pub blacks: f32,
    /// how strongly the profile is laid, 1 when not given
    pub amount: Option<f32>,
    /// a filter (look-up table) over the profile, and how strongly, 1 when not given
    pub filter: Option<String>,
    pub filter_amount: Option<f32>,
    /// the further whole-photo sliders, in the order of `DEVELOP`
    pub develop: Develop,
}

/// The whole-photo sliders beside white balance, whites and blacks, each -1 to 1 (the grading hues 0 to 1).
pub const DEVELOP: [&str; DEVELOP_COUNT] = [
    "exposure", "contrast", "highlights", "shadow_tones", "texture", "clarity", "dehaze", "vibrance", "saturation", "sharpen", "vignette",
    "curve_shadows", "curve_darks", "curve_lights", "curve_highlights",
    "grade_shadow_hue", "grade_shadow_sat", "grade_high_hue", "grade_high_sat",
    "hsl_red_hue", "hsl_red_sat", "hsl_red_lum", "hsl_orange_hue", "hsl_orange_sat", "hsl_orange_lum",
    "hsl_yellow_hue", "hsl_yellow_sat", "hsl_yellow_lum", "hsl_green_hue", "hsl_green_sat", "hsl_green_lum",
    "hsl_aqua_hue", "hsl_aqua_sat", "hsl_aqua_lum", "hsl_blue_hue", "hsl_blue_sat", "hsl_blue_lum",
    "hsl_purple_hue", "hsl_purple_sat", "hsl_purple_lum", "hsl_magenta_hue", "hsl_magenta_sat", "hsl_magenta_lum",
];
pub const DEVELOP_COUNT: usize = 43;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Develop(pub [f32; DEVELOP_COUNT]);

impl Default for Develop {
    fn default() -> Develop {
        Develop([0.0; DEVELOP_COUNT])
    }
}

pub const LOOK_NAMES: [&str; 9] = ["style", "before_cleanups", "temperature", "tint", "whites", "blacks", "amount", "filter", "filter_amount"];

/// The sliders of `Look` the page shows as sliders of their own, beside those of `DEVELOP`.
pub const LOOK_SLIDERS: [&str; 4] = ["temperature", "tint", "whites", "blacks"];

/// Every setting's name, for the page: it keeps no lists of its own.
pub fn names_for_page() -> String {
    serde_json::json!({ "whole": NAMES, "look": LOOK_SLIDERS, "develop": DEVELOP[..], "own": OBJECT_NAMES[..], "room": ROOM_NAMES }).to_string()
}

impl Look {
    pub fn untouched(&self) -> bool {
        self.whites == 0.0 && self.blacks == 0.0 && self.temperature == 0.0 && self.tint == 0.0 && self.develop == Develop::default()
    }

    /// The profile that still has to go on a finished picture, under everything else.
    pub fn under(&self) -> &str {
        match &self.style {
            Some(name) if !self.early => name,
            _ => "",
        }
    }

    pub fn filter(&self) -> &str {
        self.filter.as_deref().unwrap_or_default()
    }

    /// What tells apart two pictures with different things laid under the adjustments.
    pub fn under_key(&self) -> Result<String> {
        Ok(format!("{}*{:?}+{}*{:?}", crate::style::tag(self.under())?, self.amount, crate::style::tag(self.filter())?, self.filter_amount))
    }

    /// Lay the profile and the filter under the other adjustments.
    pub fn lay_profile(&self, picture: &mut Rgb) -> Result<()> {
        if !self.under().is_empty() {
            crate::style::apply(picture, Some(&crate::style::named(self.under())?), self.amount.unwrap_or(1.0), 0.0, 0.0);
        }
        if !self.filter().is_empty() {
            crate::style::apply(picture, Some(&crate::style::named(self.filter())?), self.filter_amount.unwrap_or(1.0), 0.0, 0.0);
        }
        Ok(())
    }

    /// Lay the sliders on the picture; they come after the other whole-photo sliders and before the objects' own.
    pub fn lay(&self, picture: &mut Rgb) {
        if self.temperature != 0.0 || self.tint != 0.0 {
            let gain = [0.3 * self.temperature, -0.25 * self.tint, -0.3 * self.temperature].map(f32::exp2);
            for (plane, gain) in picture.iter_mut().zip(gain) {
                *plane = plane.map(|v| crate::color::encode(crate::color::decode(v) * gain));
            }
        }
        let v = &self.develop.0;
        if v[0] != 0.0 {
            let gain = (1.5 * v[0]).exp2();
            for plane in picture.iter_mut() {
                *plane = plane.map(|p| {
                    let mut x = crate::color::decode(p) * gain;
                    // what a brighter setting would push past white rolls off instead of clipping
                    if gain > 1.0 && x > 0.8 {
                        x = 0.8 + 0.2 * ((x - 0.8) / 0.2).tanh();
                    }
                    crate::color::encode(x)
                });
            }
        }
        let style = self.develop.0[1..].iter().any(|&v| v != 0.0).then(|| crate::style::Style::from_develop(v));
        if style.is_some() || self.whites != 0.0 || self.blacks != 0.0 {
            crate::style::apply(picture, style.as_ref(), 1.0, self.whites, self.blacks);
        }
        sharpen_and_vignette(picture, v[9], v[10]);
    }
}

fn sharpen_and_vignette(picture: &mut Rgb, sharpen: f32, vignette: f32) {
    let (w, h) = (picture[0].w, picture[0].h);
    if sharpen != 0.0 {
        let luma = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            0.2126 * picture[0].d[i] + 0.7152 * picture[1].d[i] + 0.0722 * picture[2].d[i]
        });
        let soft = crate::img::gauss(&luma, (w as f32 * 0.0006).max(0.7));
        for plane in picture.iter_mut() {
            for ((v, l), s) in plane.d.iter_mut().zip(&luma.d).zip(&soft.d) {
                *v = (*v + 1.3 * sharpen * (l - s).clamp(-0.12, 0.12)).clamp(0.0, 1.0);
            }
        }
    }
    if vignette != 0.0 {
        for plane in picture.iter_mut() {
            for (i, v) in plane.d.iter_mut().enumerate() {
                let (x, y) = ((i % w) as f32 / w as f32 - 0.5, (i / w) as f32 / h as f32 - 0.5);
                let t = ((x.hypot(y) * std::f32::consts::SQRT_2 - 0.35) / 0.65).clamp(0.0, 1.0);
                *v = (*v * (1.0 + 0.6 * vignette * t * t * (3.0 - 2.0 * t))).clamp(0.0, 1.0);
            }
        }
    }
}

/// The part of the picture that is kept: left, top, right and bottom as shares.
pub fn crop(picture: &Rgb, place: Option<[f32; 4]>) -> Rgb {
    let Some([x0, y0, x1, y1]) = place else { return picture.clone() };
    let (w, h) = (picture[0].w, picture[0].h);
    let (a, b) = ((x0 * w as f32).round() as usize, (y0 * h as f32).round() as usize);
    let (cw, ch) = ((((x1 - x0) * w as f32).round() as usize).clamp(1, w - a.min(w - 1)), (((y1 - y0) * h as f32).round() as usize).clamp(1, h - b.min(h - 1)));
    std::array::from_fn(|c| Plane::from_fn(cw, ch, |x, y| picture[c].d[(y + b) * w + x + a]))
}

pub fn file(output: &Path, photo: &str) -> PathBuf {
    output.join("settings").join(format!("{photo}.json"))
}

/// What one object can be given, each from -1 to 1.
/// `original` (0 to 1) brings back the thing as it was before the clean-ups, for where they got it wrong.
/// `recolour` (0 to 1) paints the thing with the colour of `hue` (a share of the circle) and `richness`, keeping its
/// own light and shade.
/// `paint` and `even` repaint a wall or ceiling (`paint.rs`); with `paint`, `recolour` swaps the paint and keeps the
/// light, and `paint_light` is the new paint's lightness. Those in between are the hue filter: for each band of hues how
/// much colour and light the thing's pixels of that hue get.
pub const OBJECT_NAMES: [&str; COUNT] = [
    "light", "warmth", "tint", "colour", "contrast", "shadows", "original", "hue", "richness", "recolour", "paint", "even",
    "red_colour", "red_light", "orange_colour", "orange_light", "yellow_colour", "yellow_light", "green_colour", "green_light",
    "aqua_colour", "aqua_light", "blue_colour", "blue_light", "purple_colour", "purple_light", "magenta_colour", "magenta_light", "paint_light",
];
pub const COUNT: usize = 29;
/// The middle of each hue band, in degrees, in the order of their names.
const BANDS: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0];

/// One setting for all walls and ceilings at once. A surface is left out by tracing it as an object whose name starts
/// with `LEFT_OUT`.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Room {
    /// `ROOM_NAMES`, each 0 to 1
    pub values: [f32; ROOM_NAMES.len()],
}

pub const LEFT_OUT: &str = "leave out ";

/// The kinds of found things that are never part of a wall or ceiling.
const THINGS: [&str; 28] = [
    "screen", "television", "clock", "picture", "painting", "mirror", "signboard", "cupboard", "furniture", "sofa", "bed", "pillow", "towel", "curtain",
    "appliance", "lamp", "door", "chair", "stool", "flower", "pot", "bottle", "vase", "box", "counter", "stone", "sink", "floor",
];

/// `walls` and `ceilings` say which of the two take part. `bedding` (0 to 1) gives bedsheets and pillows the colour of
/// `bed_hue`, `bed_richness` and `bed_light`. A `paint_light` of 0 keeps each wall's own lightness.
pub const ROOM_NAMES: [&str; 14] = ["walls", "ceilings", "paint", "recolour", "hue", "richness", "paint_light", "shadow_fill", "bedding", "bed_hue", "bed_richness", "bed_light", "smooth", "renew"];

/// Takes out of a wall's outline the small, flat pieces low in the picture that are not joined to the rest.
fn drop_strips(surface: Plane) -> Plane {
    let (labels, stats) = crate::img::components(&surface);
    let (w, h) = (surface.w, surface.h);
    let mut extent = vec![(w, 0, h, 0, 0usize); stats.len()];
    for (i, &l) in labels.iter().enumerate().filter(|p| *p.1 > 0) {
        let (e, x, y) = (&mut extent[l as usize], i % w, i / w);
        *e = (e.0.min(x), e.1.max(x), e.2.min(y), e.3.max(y), e.4 + 1);
    }
    let strip: Vec<bool> = extent.iter().map(|e| e.4 > 0 && e.4 * 100 < w * h && e.1 - e.0 > 2 * (e.3 - e.2) && (e.2 + e.3) * 10 > 13 * h).collect();
    if !strip.contains(&true) {
        return surface;
    }
    // with its soft outskirts
    let gone = Plane::from_vec(w, h, labels.iter().map(|&l| (l > 0 && strip[l as usize]) as u8 as f32).collect());
    let gone = crate::img::box_mean(&gone, (w / 200).max(1));
    surface.zip(&gone, |s, g| s * (1.0 - (g * 6.0).min(1.0)))
}

/// Takes out of a surface what is much darker than it: an open door or a cabinet the outline ran over.
fn without_dark(picture: &Rgb, mask: &mut Plane) {
    let light = |i: usize| crate::color::rgb_to_lab(picture[0].d[i], picture[1].d[i], picture[2].d[i])[0];
    let mut seen: Vec<f32> = (0..mask.d.len()).step_by(97).filter(|&i| mask.d[i] > 0.9).map(light).collect();
    if seen.len() < 20 {
        return;
    }
    seen.sort_by(f32::total_cmp);
    let usual = seen[seen.len() * 3 / 4];
    let (w, h) = (mask.w, mask.h);
    let lit = Plane::from_fn(w, h, |x, y| if mask.d[y * w + x] > 0.0 { ((light(y * w + x) - usual * 0.58) / (usual * 0.12)).clamp(0.0, 1.0) } else { 1.0 });
    // thin dark lines (cracks, joints) stay: only what is dark over some width is taken out
    let lit = crate::img::box_mean(&lit, (w / 300).max(1)).map(|v| ((v - 0.35) / 0.4).clamp(0.0, 1.0));
    *mask = mask.zip(&lit, |m, l| m * l);
}

impl Room {
    pub fn untouched(&self) -> bool {
        let [walls, ceilings, paint, _, _, _, _, fill, bedding, .., smooth, renew] = self.values;
        ((walls == 0.0 && ceilings == 0.0) || (paint == 0.0 && fill == 0.0 && smooth == 0.0)) && bedding == 0.0 && renew == 0.0
    }

    /// The bedsheets and pillows as one, without what lies on them.
    fn bedding(masks: &[(String, Plane)]) -> Option<Plane> {
        let of = |kinds: &[&str]| {
            masks.iter().filter(|m| kinds.iter().any(|k| m.0.strip_prefix(k).is_some_and(|rest| rest.starts_with(' ')))).map(|m| m.1.clone()).reduce(|a, b| a.zip(&b, f32::max))
        };
        // an outline that is only half sure of a pillow would colour it in blotches
        let cloth = of(&["bed", "pillow"])?.map(|v| ((v - 0.06) / 0.2).clamp(0.0, 1.0));
        Some(match of(&["towel", "flower", "pot", "vase", "bottle", "box", "lamp", "chair", "leave out"]) {
            Some(on_it) if (on_it.w, on_it.h) == (cloth.w, cloth.h) => cloth.zip(&crate::img::box_mean(&on_it, (on_it.w / 300).max(1)), |c, t| c * (1.0 - (t * 4.0).min(1.0))),
            _ => cloth,
        })
    }

    /// The colour most likely meant for the walls of one photo: that of the least coloured third of them, which lamps
    /// and furniture have not stained. With it, how many places it was judged from.
    pub fn wall_colour(picture: &Rgb, masks: &[(String, Plane)]) -> Option<([f32; 2], usize)> {
        let walls = Room::from_json(&serde_json::json!({ "walls": 1 })).surfaces(picture, masks);
        let mask = walls.first().filter(|m| (m.w, m.h) == (picture[0].w, picture[0].h))?;
        let mut lab: Vec<[f32; 3]> = (0..mask.d.len())
            .filter(|&i| mask.d[i] > 0.9)
            .map(|i| crate::color::rgb_to_lab(picture[0].d[i], picture[1].d[i], picture[2].d[i]))
            .filter(|v| v[0] > 40.0 && v[0] < 93.0)
            .collect();
        let mut seen: Vec<[f32; 2]> = lab.drain(..).map(|v| [v[1], v[2]]).collect();
        if seen.len() < mask.d.len() / 100 {
            return None;
        }
        seen.sort_by(|p, q| p[0].hypot(p[1]).total_cmp(&q[0].hypot(q[1])));
        seen.truncate(seen.len() / 3);
        let middle = |k: usize| {
            let mut v: Vec<f32> = seen.iter().map(|p| p[k]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        };
        Some(([middle(0), middle(1)], seen.len()))
    }

    /// Everything the chosen surfaces cover: walls and ceilings apart, so that each is split into its own faces.
    /// What was found standing on or in front of them (a screen, a picture, a cupboard) is taken out, as the outline of a
    /// wall often runs across it.
    pub fn surfaces(&self, picture: &Rgb, masks: &[(String, Plane)]) -> Vec<Plane> {
        let thing = |name: &str| THINGS.iter().any(|t| name.strip_prefix(t).is_some_and(|rest| rest.strip_prefix(' ').is_some_and(|n| n.parse::<u32>().is_ok())));
        // an outline traced by hand stops short of its edges, so what is left out is widened a little
        let wider = |m: &(String, Plane)| if m.0.starts_with(LEFT_OUT) { crate::img::box_mean(&m.1, (m.1.w / 150).max(1)).map(|v| (v * 4.0).min(1.0)) } else { m.1.clone() };
        let things = masks.iter().filter(|m| thing(&m.0) || m.0.starts_with(LEFT_OUT)).map(wider).reduce(|a, b| a.zip(&b, f32::max));
        let of = |start: &str| masks.iter().filter(|m| m.0.starts_with(start)).map(|m| m.1.clone()).reduce(|a, b| a.zip(&b, f32::max));
        let mut given = false;
        let (mut walls, mut ceilings) = (of("wall "), of("ceiling "));
        if let (Some(a), Some(b)) = (&walls, &ceilings)
            && (a.w, a.h) == (picture[0].w, picture[0].h)
        {
            let (a, b) = crate::paint::meet(picture, a, b);
            (walls, ceilings) = (Some(a), Some(b));
        }
        // the outlines of two surfaces often leave a sliver unclaimed where they meet, which would stay the old colour
        // as a line along the corner. Narrow gaps are given to the surface beside them; the corner keeps its shading
        let slivers = [&walls, &ceilings].into_iter().flatten().cloned().reduce(|a, b| a.zip(&b, f32::max)).map(|all| {
            let r = (all.w / 150).max(1);
            let near = |p: &Plane, over: f32| crate::img::box_mean(p, r).map(|v| (v > over) as u8 as f32);
            let solid = all.map(|v| (v > 0.5) as u8 as f32);
            let closed = near(&near(&solid, 0.02), 0.98);
            closed.zip(&all, |c, v| c * (1.0 - v))
        });
        [(walls, self.values[0]), (ceilings, self.values[1])]
            .into_iter()
            .filter(|s| s.1 > 0.0)
            .filter_map(|s| s.0)
            .map(|surface| match &slivers {
                // to one surface only, so that a gap is not painted twice
                Some(gaps) if !given && (gaps.w, gaps.h) == (surface.w, surface.h) => {
                    given = true;
                    let beside = crate::img::box_mean(&surface, (surface.w / 150).max(1));
                    Plane::from_vec(surface.w, surface.h, (0..surface.d.len()).map(|i| surface.d[i].max(gaps.d[i] * (beside.d[i] * 8.0).min(1.0))).collect())
                }
                _ => surface,
            })
            .map(|surface| match &things {
                Some(t) if (t.w, t.h) == (surface.w, surface.h) => surface.zip(t, |s, t| s * (1.0 - t)),
                _ => surface,
            })
            .map(drop_strips)
            .collect()
    }

    pub fn lay(&self, picture: &mut Rgb, masks: &[(String, Plane)]) {
        if self.untouched() {
            return;
        }
        let (w, h) = (picture[0].w, picture[0].h);
        let [walls, ceilings, paint, recolour, hue, richness, light, fill, bedding, bed_hue, bed_richness, bed_light, smooth, renew] = self.values;
        if bedding > 0.0
            && let Some(cloth) = Room::bedding(masks)
        {
            let cloth = if (cloth.w, cloth.h) == (w, h) { cloth } else { crate::img::resize_linear(&cloth, w, h) };
            crate::paint::dye(picture, &cloth, &crate::paint::Coat::of(bedding, bed_hue, bed_richness, bed_light));
        }
        if renew > 0.0 {
            for (_, sofa) in masks.iter().filter(|m| m.0.starts_with("sofa ")) {
                let sofa = if (sofa.w, sofa.h) == (w, h) { sofa.clone() } else { crate::img::resize_linear(sofa, w, h) };
                // a second pass takes what the first one bared
                crate::paint::renew(picture, &sofa, renew);
                crate::paint::renew(picture, &sofa, renew);
            }
        }
        if (walls == 0.0 && ceilings == 0.0) || (paint == 0.0 && fill == 0.0 && smooth == 0.0) {
            return;
        }
        let coat = (paint > 0.0 && recolour > 0.0).then(|| crate::paint::Coat::of(recolour, hue, richness, light));
        // walls and ceilings take the same paint, so they are painted as one: apart, they overlap where they meet and
        // the strip there took the paint twice
        let all = self.surfaces(picture, masks).into_iter().reduce(|a, b| a.zip(&b, f32::max));
        for mask in all {
            let mut mask = if (mask.w, mask.h) == (w, h) { mask } else { crate::img::resize_linear(&mask, w, h) };
            without_dark(picture, &mut mask);
            if smooth > 0.0 {
                crate::paint::unmark(picture, &mask, smooth);
                crate::paint::even_out(picture, &mask, smooth);
            }
            if paint > 0.0 || fill > 0.0 {
                crate::paint::lay(picture, &mask, paint, 0.0, coat.as_ref(), fill);
            }
        }
    }

    pub fn from_json(j: &serde_json::Value) -> Room {
        if !j.is_object() {
            return Room::default();
        }
        let values = ROOM_NAMES.map(|n| j[n].as_f64().map(|v| v as f32).or_else(|| j[n].as_bool().map(|v| v as u8 as f32)).filter(|v| v.is_finite()).unwrap_or(if n == "walls" { 1.0 } else { 0.0 }).clamp(0.0, 1.0));
        Room { values }
    }

    pub fn to_json(&self) -> serde_json::Value {
        ROOM_NAMES.iter().zip(self.values).map(|(&n, v)| (n.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>().into()
    }
}

/// The settings of one photo: those of the whole picture, and those of single objects by name.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Settings {
    pub whole: Values,
    pub look: Look,
    pub room: Room,
    pub objects: BTreeMap<String, [f32; COUNT]>,
    /// healed and cloned spots, laid over everything else
    pub spots: Vec<crate::heal::Spot>,
    /// applied when the photo is written
    pub crop: Option<[f32; 4]>,
    /// the window view built from the exposures, with each layer's controls by its number (1 is the darkest); None
    /// leaves the windows as developed (`view.rs`)
    pub view: Option<BTreeMap<String, ViewLayer>>,
    /// what the balcony furniture seen through the glass is to look like (`furniture.rs`); None leaves it
    pub furniture: Option<String>,
}

/// One exposure as a layer of the window view.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct ViewLayer {
    pub look: Look,
    /// 0 to 1; unasked when None
    pub opacity: Option<f32>,
}

impl Settings {
    pub fn untouched(&self) -> bool {
        self.whole.untouched() && self.look.untouched() && self.look.under().is_empty() && self.room.untouched() && self.objects.values().flatten().all(|&v| v == 0.0) && self.spots.is_empty() && self.crop.is_none() && !self.windowed()
    }

    /// Whether the glass is filled from the exposures.
    pub fn windowed(&self) -> bool {
        self.view.is_some() || self.furniture.is_some()
    }

    /// Whether any object is brought back to how it was before the clean-ups.
    pub fn restores(&self) -> bool {
        self.objects.values().any(|v| v[6] > 0.0)
    }

    /// `{"room_light": 0.2, "objects": {"sofa 1": {"colour": -0.3}}}`; what is left out is zero.
    pub fn from_json(j: &serde_json::Value) -> Settings {
        let number = |v: &serde_json::Value| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
        let objects = j["objects"].as_object().into_iter().flatten().map(|(name, v)| (name.clone(), OBJECT_NAMES.map(|n| number(&v[n])))).filter(|o| o.1.iter().any(|&v| v != 0.0)).collect();
        let look = Look { style: j["style"].as_str().map(str::to_string), early: j["before_cleanups"].as_bool().unwrap_or(false), temperature: number(&j["temperature"]), tint: number(&j["tint"]), whites: number(&j["whites"]), blacks: number(&j["blacks"]), amount: j["amount"].as_f64().map(|v| (v as f32).clamp(0.0, 1.0)), filter: j["filter"].as_str().filter(|f| !f.is_empty()).map(str::to_string), filter_amount: j["filter_amount"].as_f64().map(|v| (v as f32).clamp(0.0, 1.0)), develop: Develop(DEVELOP.map(|n| number(&j[n]))) };
        let spots = j["spots"].as_array().into_iter().flatten().filter_map(crate::heal::Spot::from_json).collect();
        let crop = j["crop"].as_array().and_then(|a| {
            let v: Vec<f32> = a.iter().filter_map(|v| v.as_f64().map(|v| (v as f32).clamp(0.0, 1.0))).collect();
            <[f32; 4]>::try_from(v).ok().filter(|c| c[2] - c[0] > 0.05 && c[3] - c[1] > 0.05 && (c[2] - c[0] < 0.999 || c[3] - c[1] < 0.999))
        });
        Settings { whole: Values::from(|n| j[n].as_f64().map(|v| v as f32)), look, room: Room::from_json(&j["room"]), objects, spots, crop, view: j["view"].as_object().map(|layers| layers.iter().filter(|l| l.0.parse::<u8>().is_ok()).map(|(n, v)| (n.clone(), ViewLayer { look: Settings::from_json(v).look, opacity: v["opacity"].as_f64().map(|o| (o as f32).clamp(0.0, 1.0)) })).collect()), furniture: j["furniture"].as_str().map(str::trim).filter(|f| !f.is_empty()).map(str::to_string) }
    }

    pub fn to_json(&self) -> serde_json::Value {
        let objects: serde_json::Map<String, serde_json::Value> = self
            .objects
            .iter()
            .map(|(name, v)| (name.clone(), OBJECT_NAMES.iter().zip(v).map(|(&n, &v)| (n.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>().into()))
            .collect();
        let mut all: serde_json::Map<String, serde_json::Value> = NAMES.iter().zip(self.whole.0).map(|(&n, v)| (n.to_string(), serde_json::json!(v))).collect();
        if let Some(style) = &self.look.style {
            all.insert("style".into(), serde_json::json!(style));
        }
        all.insert("before_cleanups".into(), serde_json::json!(self.look.early));
        all.insert("temperature".into(), serde_json::json!(self.look.temperature));
        all.insert("tint".into(), serde_json::json!(self.look.tint));
        all.insert("whites".into(), serde_json::json!(self.look.whites));
        all.insert("blacks".into(), serde_json::json!(self.look.blacks));
        if let Some(amount) = self.look.amount {
            all.insert("amount".into(), serde_json::json!(amount));
        }
        if let Some(filter) = &self.look.filter {
            all.insert("filter".into(), serde_json::json!(filter));
        }
        if let Some(amount) = self.look.filter_amount {
            all.insert("filter_amount".into(), serde_json::json!(amount));
        }
        for (&n, v) in DEVELOP.iter().zip(self.look.develop.0).filter(|p| p.1 != 0.0) {
            all.insert(n.into(), serde_json::json!(v));
        }
        if !self.spots.is_empty() {
            all.insert("spots".into(), self.spots.iter().map(|s| s.to_json()).collect::<Vec<_>>().into());
        }
        if let Some(crop) = self.crop {
            all.insert("crop".into(), serde_json::json!(crop));
        }
        if self.room != Room::default() {
            all.insert("room".into(), self.room.to_json());
        }
        if let Some(layers) = &self.view {
            let side = |layer: &ViewLayer| -> serde_json::Value {
                let look = &layer.look;
                let mut s: serde_json::Map<String, serde_json::Value> = LOOK_SLIDERS.iter().zip([look.temperature, look.tint, look.whites, look.blacks]).filter(|p| p.1 != 0.0).map(|(&n, v)| (n.to_string(), serde_json::json!(v))).collect();
                s.extend(DEVELOP.iter().zip(look.develop.0).filter(|p| p.1 != 0.0).map(|(&n, v)| (n.to_string(), serde_json::json!(v))));
                if let Some(opacity) = layer.opacity {
                    s.insert("opacity".into(), serde_json::json!(opacity));
                }
                s.into()
            };
            all.insert("view".into(), layers.iter().map(|(n, l)| (n.clone(), side(l))).collect::<serde_json::Map<_, _>>().into());
        }
        if let Some(furniture) = &self.furniture {
            all.insert("furniture".into(), serde_json::json!(furniture));
        }
        all.insert("objects".into(), objects.into());
        all.into()
    }
}

/// The picture kept from before the clean-ups; `small` is the preview's.
pub fn original(cache: &Path, photo: &str, small: bool) -> Result<Rgb> {
    let file = cache.join(format!("{photo}.plain{}.jpg", if small { ".small" } else { "" }));
    anyhow::ensure!(file.is_file(), "process {photo} again to use `original`: its picture from before the clean-ups was not kept");
    let linear: [f32; 256] = std::array::from_fn(|v| v as f32 / 255.0);
    Ok(crate::io::jpeg_linear(&crate::io::jpeg_bytes(&file)?, &linear, 1))
}

pub fn load(output: &Path, photo: &str) -> Result<Settings> {
    let path = file(output, photo);
    if !path.exists() {
        return Ok(Settings::default());
    }
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?).with_context(|| format!("read {}", path.display()))?;
    Ok(Settings::from_json(&j))
}

pub fn save(output: &Path, photo: &str, settings: &Settings) -> Result<()> {
    std::fs::create_dir_all(output.join("settings"))?;
    std::fs::write(file(output, photo), serde_json::to_string_pretty(&settings.to_json())?)?;
    Ok(())
}

/// One pixel under one object's settings.
pub fn pixel(c: [f32; 3], v: &[f32; COUNT]) -> [f32; 3] {
    let [light, warmth, tint, colour, contrast, shadows, _, hue, richness, recolour, ..] = *v;
    let gain = [light + 0.25 * warmth, light + 0.2 * -tint, light - 0.25 * warmth].map(f32::exp2);
    let mut out = [0, 1, 2].map(|i| {
        let mut v = crate::color::decode(c[i]) * gain[i];
        if light > 0.0 && v > 0.8 {
            v = 0.8 + 0.2 * ((v - 0.8) / 0.2).tanh();
        }
        let v = crate::color::encode(v.max(0.0));
        // steeper or flatter around the middle tone, with both ends held
        v + contrast * 1.2 * v * (1.0 - v) * (v - 0.5)
    });
    let luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
    let smooth = |a: f32, b: f32| {
        let t = ((luma - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let lift = shadows * 0.25 * (1.0 - smooth(0.0, 0.6)) * smooth(0.0, 0.08);
    for v in &mut out {
        *v = (luma + lift + (*v - luma) * (1.0 + colour)).clamp(0.0, 1.0);
    }
    if recolour > 0.0 {
        let [l, a, b] = crate::color::rgb_to_lab(out[0], out[1], out[2]);
        // paint takes less colour in the deepest shade and in the glare
        let chroma = 80.0 * richness * (1.0 - ((l - 55.0) / 55.0).powi(4)).max(0.0);
        let (s, k) = (hue * std::f32::consts::TAU).sin_cos();
        let t = recolour.min(1.0);
        out = crate::color::lab_to_rgb(l, a + t * (chroma * k - a), b + t * (chroma * s - b));
    }
    if v[12..28].iter().any(|&v| v != 0.0) {
        out = hue_filter(out, &v[12..28]);
    }
    out
}

/// More or less colour and light for the pixels of each hue. A pixel between two bands takes some of both; one with
/// no colour to speak of has no hue, and is left alone.
fn hue_filter(c: [f32; 3], bands: &[f32]) -> [f32; 3] {
    let [r, g, b] = c;
    let (top, low) = (r.max(g).max(b), r.min(g).min(b));
    let spread = top - low;
    if spread <= 0.004 {
        return c;
    }
    let hue = 60.0 * if top == r { ((g - b) / spread).rem_euclid(6.0) } else if top == g { (b - r) / spread + 2.0 } else { (r - g) / spread + 4.0 };
    let i = BANDS.iter().rposition(|&at| hue >= at).unwrap_or(0);
    let j = (i + 1) % BANDS.len();
    let width = (BANDS[j] - BANDS[i]).rem_euclid(360.0);
    let t = ((hue - BANDS[i]) / width).clamp(0.0, 1.0);
    let mix = |k: usize| bands[2 * i + k] * (1.0 - t) + bands[2 * j + k] * t;
    let seen = (spread / 0.12).min(1.0);
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let gain = (0.6 * seen * mix(1)).exp2();
    c.map(|v| ((luma + (v - luma) * (1.0 + mix(0))) * gain).clamp(0.0, 1.0))
}

/// Lay the settings of single objects on the picture, through their masks. Masks are kept at draft size; on a larger
/// picture their edges are settled onto its own.
pub fn lay_objects(picture: &mut Rgb, plain: Option<&Rgb>, masks: &[(String, Plane)], settings: &Settings) {
    let (w, h) = (picture[0].w, picture[0].h);
    for (name, values) in &settings.objects {
        let Some((_, mask)) = masks.iter().find(|m| &m.0 == name) else { continue };
        let mask = if (mask.w, mask.h) == (w, h) {
            mask.clone()
        } else {
            crate::objects::follow_colour(picture, &crate::img::resize_linear(mask, w, h), (w / 600).max(2), 2e-4).map(|v| v.clamp(0.0, 1.0))
        };
        if let Some(plain) = plain.filter(|_| values[6] > 0.0) {
            for i in 0..w * h {
                let share = mask.d[i] * values[6];
                for p in 0..3 {
                    picture[p].d[i] += share * (plain[p].d[i] - picture[p].d[i]);
                }
            }
        }
        if values[10] > 0.0 || values[11] > 0.0 {
            let coat = (values[10] > 0.0 && values[9] > 0.0).then(|| crate::paint::Coat::of(values[9], values[7], values[8], values[28].max(0.0)));
            crate::paint::lay(picture, &mask, values[10], values[11], coat.as_ref(), 0.0);
        }
        // a wall that was given a new coat is not tinted a second time
        let mut values = *values;
        if values[10] > 0.0 {
            values[9] = 0.0;
        }
        let values = &values;
        for i in 0..w * h {
            let m = mask.d[i];
            if m > 0.004 {
                let c = [0, 1, 2].map(|p| picture[p].d[i]);
                let new = pixel(c, values);
                for p in 0..3 {
                    picture[p].d[i] = c[p] + m * (new[p] - c[p]);
                }
            }
        }
    }
    // the walls and ceilings as one come last: a single surface's own cleaning, laid over them afterwards, would
    // take the new colour off again wherever that surface's rough outline reaches
    settings.room.lay(picture, masks);
}

/// A picture and its window mask held on the graphics card, ready to be adjusted over and over.
pub struct Held {
    pub w: usize,
    pub h: usize,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    values: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// where the windows are
    pub glass: Plane,
}

impl Held {
    pub fn new(gpu: &Gpu, picture: &Rgb, glass: &Plane) -> Held {
        let (w, h) = (picture[0].w, picture[0].h);
        let d = &gpu.device;
        let data: Vec<f32> = (0..w * h).flat_map(|i| [picture[0].d[i], picture[1].d[i], picture[2].d[i], glass.d[i]]).collect();
        let size = (w * h * 16) as u64;
        let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let source = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE });
        let values = buffer(32, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let result = buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("adjust.wgsl").into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: result.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: values.as_entire_binding() },
            ],
        });
        Held { glass: glass.clone(), w, h, pipeline, bind, values, result, readback }
    }

    pub fn apply(&self, gpu: &Gpu, values: &Values) -> Result<Rgb> {
        let n = self.w * self.h;
        let mut words: Vec<u32> = values.0.iter().map(|v| v.to_bits()).collect();
        words.push(n as u32);
        gpu.queue.write_buffer(&self.values, 0, bytemuck::cast_slice(&words));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            // rows of groups, so that a full-size photo stays within the number of groups a side may have
            let across = (n.div_ceil(64) as u32).min(4096);
            pass.dispatch_workgroups(across, (n.div_ceil(64) as u32).div_ceil(across), 1);
        }
        encoder.copy_buffer_to_buffer(&self.result, 0, &self.readback, 0, (n * 16) as u64);
        gpu.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = self.readback.slice(..).get_mapped_range()?;
        let out: &[f32] = bytemuck::cast_slice(&view);
        let planes = std::array::from_fn(|c| Plane::from_vec(self.w, self.h, (0..n).map(|i| out[i * 4 + c]).collect()));
        drop(view);
        self.readback.unmap();
        Ok(planes)
    }
}

/// The picture with the adjustments laid on it; `glass` may be of another size.
pub fn lay(gpu: &Gpu, picture: &Rgb, plain: Option<&Rgb>, glass: &Plane, masks: &[(String, Plane)], settings: &Settings) -> Result<Rgb> {
    if settings.untouched() {
        return Ok(picture.clone());
    }
    let (w, h) = (picture[0].w, picture[0].h);
    let mut based = picture.clone();
    settings.look.lay_profile(&mut based)?;
    let picture = &based;
    let mut out = if settings.whole.untouched() {
        picture.clone()
    } else {
        let glass = if (glass.w, glass.h) == (w, h) { glass.clone() } else { crate::img::resize_linear(glass, w, h) };
        Held::new(gpu, picture, &glass).apply(gpu, &settings.whole)?
    };
    settings.look.lay(&mut out);
    // the picture before the clean-ups gets the same profile
    let plain = match plain.filter(|_| settings.restores()) {
        Some(plain) => {
            let mut plain: Rgb = if (plain[0].w, plain[0].h) == (w, h) { plain.clone() } else { std::array::from_fn(|c| crate::img::resize_linear(&plain[c], w, h)) };
            settings.look.lay_profile(&mut plain)?;
            settings.look.lay(&mut plain);
            Some(plain)
        }
        None => None,
    };
    lay_objects(&mut out, plain.as_ref(), masks, settings);
    crate::heal::apply(&mut out, &settings.spots);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_setting_leaves_the_room_and_small_matches_large() {
        let gpu = crate::gpu::init().unwrap();
        let picture = |w: usize| -> Rgb { [0.4, 0.5, 0.6].map(|v| Plane::new(w, 2, v)) };
        let glass = |w: usize| Plane::from_fn(w, 2, |x, _| (x < w / 2) as u8 as f32);
        let values = Values([0.0, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0]);
        let values = Settings { whole: values, ..Default::default() };
        let small = lay(gpu, &picture(8), None, &glass(8), &[], &values).unwrap();
        let large = lay(gpu, &picture(600), None, &glass(600), &[], &values).unwrap();
        assert!((small[0].d[7] - 0.4).abs() < 0.002 && (small[2].d[7] - 0.6).abs() < 0.002);
        assert!(small[2].d[0] < 0.55);
        assert_eq!((small[0].d[0], small[0].d[7]), (large[0].d[0], large[0].d[599]));
    }

    #[test]
    fn an_object_setting_stays_inside_its_mask() {
        let mut picture: Rgb = [0.6, 0.4, 0.2].map(|v| Plane::new(8, 2, v));
        let masks = [("sofa 1".to_string(), Plane::from_fn(8, 2, |x, _| (x < 4) as u8 as f32))];
        let j = serde_json::json!({ "objects": { "sofa 1": { "colour": -1.0 } } });
        lay_objects(&mut picture, None, &masks, &Settings::from_json(&j));
        assert!((picture[0].d[0] - picture[2].d[0]).abs() < 1e-4);
        assert_eq!((picture[0].d[7], picture[2].d[7]), (0.6, 0.2));
    }
}

#[cfg(test)]
mod painting {
    use super::*;

    #[test]
    fn the_hue_filter_takes_one_colour_and_leaves_the_others() {
        let mut v = [0.0; COUNT];
        v[16] = -1.0; // yellow_colour
        let yellow = pixel([0.8, 0.8, 0.2], &v);
        assert!((yellow[0] - yellow[2]).abs() < 0.01);
        for other in [[0.7, 0.1, 0.1], [0.2, 0.3, 0.8], [0.5, 0.5, 0.5]] {
            assert!(pixel(other, &v).iter().zip(other).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }

    #[test]
    fn recolouring_keeps_the_light_and_balance_warms() {
        let mut v = [0.0; COUNT];
        v[7..10].copy_from_slice(&[0.75, 0.5, 1.0]);
        let c = pixel([0.5, 0.4, 0.3], &v);
        let (before, after) = (crate::color::rgb_to_lab(0.5, 0.4, 0.3), crate::color::rgb_to_lab(c[0], c[1], c[2]));
        assert!((before[0] - after[0]).abs() < 0.5 && after[2] < -20.0);
        let mut picture: Rgb = [0.5; 3].map(|v| Plane::new(2, 2, v));
        Look { temperature: 1.0, ..Default::default() }.lay(&mut picture);
        assert!(picture[0].d[0] > 0.54 && picture[2].d[0] < 0.46);
    }
}

#[cfg(test)]
mod room_tests {
    use super::*;

    #[test]
    fn a_sliver_between_two_walls_is_painted_and_a_wide_opening_is_not() {
        let (w, h) = (600, 100);
        let mask = |range: std::ops::Range<usize>| Plane::from_fn(w, h, |x, _| range.contains(&x) as u8 as f32);
        let masks = vec![("wall 1".to_string(), mask(0..200)), ("wall 2".to_string(), mask(205..400)), ("wall 3".to_string(), mask(500..600))];
        let got = Room::from_json(&serde_json::json!({ "walls": 1 })).surfaces(&std::array::from_fn(|_| Plane::new(w, h, 0.5)), &masks);
        assert!(got[0].d[50 * w + 202] > 0.9, "sliver left");
        assert!(got[0].d[50 * w + 450] < 0.1, "opening painted");
    }
}
