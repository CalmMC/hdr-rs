//! Hand corrections to masks, kept beside the outputs (user data, never code). For each photo, either or both of
//! `edits/<name>.json`: {"window": {"add": [polygon, ..], "remove": [polygon, ..]}, "wall": {..}, ..} where a polygon
//! is a list of [x, y] pairs as fractions of the picture's width and height; and
//! `edits/<name>.<mask>.png`: white adds, black removes, mid grey leaves the automatic mask.

use crate::img::{gauss, resize_linear, Plane};
use anyhow::{Context, Result};
use serde_json::Value;
use std::path::Path;

pub const MASKS: [&str; 6] = ["window", "background", "wall", "bedding", "coloured", "lamp"];

pub struct Edit {
    pub add: Plane,
    pub remove: Plane,
}

impl Edit {
    pub fn apply(&self, m: &mut Plane) {
        for ((v, &a), &r) in m.d.iter_mut().zip(&self.add.d).zip(&self.remove.d) {
            *v = v.max(a) * (1.0 - r);
        }
    }
}

fn fill(p: &mut Plane, polygon: &[(f32, f32)]) {
    for y in 0..p.h {
        let fy = y as f32 + 0.5;
        let mut xs: Vec<f32> = (0..polygon.len())
            .filter_map(|i| {
                let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
                ((a.1 <= fy) != (b.1 <= fy)).then(|| a.0 + (fy - a.1) / (b.1 - a.1) * (b.0 - a.0))
            })
            .collect();
        xs.sort_by(f32::total_cmp);
        for pair in xs.chunks_exact(2) {
            let (from, to) = ((pair[0].round().max(0.0) as usize).min(p.w), (pair[1].round().max(0.0) as usize).min(p.w));
            p.d[y * p.w + from..y * p.w + to].fill(1.0);
        }
    }
}

fn polygons(v: &Value, w: usize, h: usize) -> Result<Vec<Vec<(f32, f32)>>> {
    let Some(list) = v.as_array() else { return Ok(Vec::new()) };
    list.iter()
        .map(|poly| {
            poly.as_array()
                .context("a polygon is a list of [x, y]")?
                .iter()
                .map(|p| Ok((p[0].as_f64().context("x")? as f32 * w as f32, p[1].as_f64().context("y")? as f32 * h as f32)))
                .collect()
        })
        .collect()
}

/// The correction to one mask of one photo at `w` x `h`, if there is any.
pub fn load(dir: &Path, name: &str, mask: &str, w: usize, h: usize) -> Result<Option<Edit>> {
    let (mut add, mut remove) = (Plane::new(w, h, 0.0), Plane::new(w, h, 0.0));
    let mut any = false;
    let listed = dir.join(format!("{name}.json"));
    if listed.exists() {
        let j: Value = serde_json::from_str(&std::fs::read_to_string(&listed)?).with_context(|| format!("read {}", listed.display()))?;
        for (key, plane) in [("add", &mut add), ("remove", &mut remove)] {
            for poly in polygons(&j[mask][key], w, h)? {
                fill(plane, &poly);
                any = true;
            }
        }
    }
    let painted = dir.join(format!("{name}.{mask}.png"));
    if painted.exists() {
        let img = image::open(&painted)?.into_luma8();
        let (pw, ph) = (img.width() as usize, img.height() as usize);
        let p = resize_linear(&Plane::from_vec(pw, ph, img.into_raw().into_iter().map(|v| v as f32).collect()), w, h);
        for (i, &v) in p.d.iter().enumerate() {
            if v > 192.0 {
                add.d[i] = 1.0;
                any = true;
            } else if v < 64.0 {
                remove.d[i] = 1.0;
                any = true;
            }
        }
    }
    // about a pixel of softness, so a corrected border does not look cut out
    Ok(any.then(|| Edit { add: gauss(&add, 1.2), remove: gauss(&remove, 1.2) }))
}

pub fn any(dir: &Path, name: &str) -> bool {
    dir.join(format!("{name}.json")).exists() || MASKS.iter().any(|m| dir.join(format!("{name}.{m}.png")).exists())
}
