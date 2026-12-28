//! Each thing in the room on its own mask, and the colour clean-up that suits that kind of thing. Nothing here
//! depends on which photo it is: the model names the things, and each thing's own colour decides what is done to it.

use crate::color::{from_lab, to_lab};
use crate::finish::RoomTarget;
use crate::img::{box_mean, components, gauss, percentile, resize_area, resize_linear, Plane, Rgb};
use crate::segment::{Segmenter, CLASSES};
use anyhow::{Context, Result};
use std::path::Path;

/// What may be done to a kind of thing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Care {
    /// white by nature (paint, linen, sanitary ware): takes the neutral colour of the room
    White,
    /// as `White`, but lamps tint it more strongly
    Ceiling,
    /// keeps its own colour; only light of another colour lying on it is removed
    Own,
    /// printed matter: the cast of the wall around it is taken off it
    Picture,
    /// lamps keep the lamp treatment
    Lamp,
    /// what no thing claims: only a light blue tint is taken off it
    Rest,
    /// left exactly as developed
    Keep,
    /// counters: left as developed, apart from blue sky light lying on the stone
    Stone,
    /// a switched-off screen is a black mirror: the blue it reflects is muted
    Screen,
}

/// (name, model classes, care)
const KINDS: [(&str, &[u8], Care); 20] = [
    ("wall", &[0], Care::White),
    ("ceiling", &[5], Care::Ceiling),
    ("floor", &[3], Care::Own),
    ("bed", &[7, 131], Care::White),
    ("pillow", &[57, 39], Care::White),
    ("towel", &[81], Care::White),
    ("bathroom fitting", &[37, 47, 65, 145], Care::White),
    ("door", &[14, 58], Care::Own),
    ("cupboard", &[10, 35, 44], Care::Own),
    ("furniture", &[15, 19, 24, 31, 33, 64], Care::Own),
    ("window", &[8], Care::Rest), // its white frames; the glass itself is masked off
    ("appliance", &[50, 71, 107, 118, 124], Care::Own),
    ("counter", &[45, 70, 73], Care::Stone), // its speckle is colour, not light
    ("sofa", &[23, 30], Care::Keep),
    ("curtain", &[18, 63], Care::Rest), // only its light fringes
    ("picture", &[22, 100], Care::Picture),
    ("lamp", &[36, 82, 85, 134], Care::Lamp),
    ("mirror", &[27], Care::Rest),
    ("screen", &[89, 130, 141, 143], Care::Screen),
    ("rug", &[28], Care::Keep),
];
const SPECK: usize = 24; // pixels: anything smaller is noise, not a thing; there is no other limit on layers
/// The model's names for its classes, for the things that have no treatment of their own.
const CLASS_NAMES: [&str; CLASSES] = [
    "wall",
    "building",
    "sky",
    "floor",
    "tree",
    "ceiling",
    "road",
    "bed",
    "windowpane",
    "grass",
    "cabinet",
    "sidewalk",
    "person",
    "earth",
    "door",
    "table",
    "mountain",
    "plant",
    "curtain",
    "chair",
    "car",
    "water",
    "painting",
    "sofa",
    "shelf",
    "house",
    "sea",
    "mirror",
    "rug",
    "field",
    "armchair",
    "seat",
    "fence",
    "desk",
    "rock",
    "wardrobe",
    "lamp",
    "bathtub",
    "railing",
    "cushion",
    "base",
    "box",
    "column",
    "signboard",
    "chest of drawers",
    "counter",
    "sand",
    "sink",
    "skyscraper",
    "fireplace",
    "refrigerator",
    "grandstand",
    "path",
    "stairs",
    "runway",
    "case",
    "pool table",
    "pillow",
    "screen door",
    "stairway",
    "river",
    "bridge",
    "bookcase",
    "blind",
    "coffee table",
    "toilet",
    "flower",
    "book",
    "hill",
    "bench",
    "countertop",
    "stove",
    "palm",
    "kitchen island",
    "computer",
    "swivel chair",
    "boat",
    "bar",
    "arcade machine",
    "hovel",
    "bus",
    "towel",
    "light",
    "truck",
    "tower",
    "chandelier",
    "awning",
    "streetlight",
    "booth",
    "television receiver",
    "airplane",
    "dirt track",
    "apparel",
    "pole",
    "land",
    "bannister",
    "escalator",
    "ottoman",
    "bottle",
    "buffet",
    "poster",
    "stage",
    "van",
    "ship",
    "fountain",
    "conveyer belt",
    "canopy",
    "washer",
    "plaything",
    "swimming pool",
    "stool",
    "barrel",
    "basket",
    "waterfall",
    "tent",
    "bag",
    "minibike",
    "cradle",
    "oven",
    "ball",
    "food",
    "step",
    "tank",
    "trade name",
    "microwave",
    "pot",
    "animal",
    "bicycle",
    "lake",
    "dishwasher",
    "screen",
    "blanket",
    "sculpture",
    "hood",
    "sconce",
    "vase",
    "traffic light",
    "tray",
    "ashcan",
    "fan",
    "pier",
    "crt screen",
    "plate",
    "monitor",
    "bulletin board",
    "shower",
    "radiator",
    "glass",
    "clock",
    "flag",
];
const PLANES: usize = KINDS.len() + CLASSES; // one for each kind, then one for each class outside them
const SKY_RED: f32 = 8.0; // sky light on white stays this close to neutral between red and green
const WHITE_CHROMA: f32 = 14.0; // a thing whose middle colour is weaker than this is taken to be white
const MODEL_LONG: usize = 960; // long side of what the room model sees; the short side follows the picture's shape

/// Model input for a picture of this shape, in the multiples of 32 the model takes. Its looks are put together on a
/// grid of half that size.
fn model_size(w: usize, h: usize) -> (usize, usize) {
    let short = ((MODEL_LONG * w.min(h)) as f32 / w.max(h) as f32 / 32.0).round().max(1.0) as usize * 32;
    if w >= h { (MODEL_LONG, short) } else { (short, MODEL_LONG) }
}
const CLOSE: f32 = 0.6; // share of each side a close-up covers
/// Kinds that stand in front of a window and are never part of the view. Chairs and tables are not listed: they are
/// often what stands on the balcony.
const IN_FRONT: [&str; 9] = ["curtain", "bed", "pillow", "towel", "mirror", "screen", "cupboard", "picture", "lamp"];

pub struct Object {
    pub name: String,
    pub care: Care,
    pub mask: Plane,
}

impl Care {
    const NAMES: [(Care, &str); 9] = [
        (Care::White, "white"),
        (Care::Ceiling, "ceiling"),
        (Care::Own, "own"),
        (Care::Picture, "picture"),
        (Care::Lamp, "lamp"),
        (Care::Rest, "rest"),
        (Care::Keep, "keep"),
        (Care::Stone, "stone"),
        (Care::Screen, "screen"),
    ];
    pub fn name(self) -> &'static str {
        Self::NAMES.iter().find(|n| n.0 == self).map_or("keep", |n| n.1)
    }
}

/// Hand choices for one photo: `<folder>/<photo>.json` holds `{"door 1": "keep"}` and the like. What each object got
/// is written beside it as `<photo>.objects.txt`, so the names are there to copy.
pub fn choose(objects: &mut [Object], folder: &Path, photo: &str) -> Result<()> {
    std::fs::create_dir_all(folder)?;
    let file = folder.join(format!("{photo}.json"));
    if file.exists() {
        let wanted: std::collections::HashMap<String, String> = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
        for (object, care) in wanted {
            let care = Care::NAMES.iter().find(|n| n.1 == care).with_context(|| format!("unknown treatment {care}"))?.0;
            objects.iter_mut().find(|o| o.name == object).with_context(|| format!("{photo} has no object {object}"))?.care = care;
        }
    }
    let list: String = objects.iter().map(|o| format!("{}: {}\n", o.name, o.care.name())).collect();
    std::fs::write(folder.join(format!("{photo}.objects.txt")), list)?;
    Ok(())
}

/// How likely each kind is at each place (after them, every other class on its own), from the file beside the cache or from the
/// model: one look at the whole picture and four closer ones, which see small things and edges.
pub fn looks(seg: &Segmenter, rgb: &Rgb, store: &Path, newer_than: &Path) -> Result<Vec<Plane>> {
    let _t = crate::prof::span("stage object looks");
    let (mw, mh) = model_size(rgb[0].w, rgb[0].h);
    let (gw, gh) = (mw / 2, mh / 2);
    let n = PLANES;
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if let (Some(kept), Some(base)) = (made(store), made(newer_than))
        && kept > base
        && let Ok(im) = image::open(store).map(|i| i.into_luma8())
        && (im.width() as usize, im.height() as usize) == (gw, gh * n)
    {
        return Ok(im.into_raw().chunks(gw * gh).map(|c| Plane::from_vec(gw, gh, c.iter().map(|&v| v as f32 / 255.0).collect())).collect());
    }
    let (w, h) = (rgb[0].w, rgb[0].h);
    let mut sum = vec![Plane::new(gw, gh, 0.0); n];
    let mut total = Plane::new(gw, gh, 0.0);
    let far = 1.0 - CLOSE;
    for (left, top, share, say) in [(0.0, 0.0, 1.0, 0.7), (0.0, 0.0, CLOSE, 1.0), (far, 0.0, CLOSE, 1.0), (0.0, far, CLOSE, 1.0), (far, far, CLOSE, 1.0)] {
        let (x0, y0) = ((left * w as f32) as usize, (top * h as f32) as usize);
        let (cw, ch) = (((share * w as f32) as usize).min(w - x0), ((share * h as f32) as usize).min(h - y0));
        let cut: Vec<Plane> = rgb.iter().map(|p| resize_area(&Plane::from_fn(cw, ch, |x, y| p.d[(y0 + y) * w + x0 + x]), mw, mh)).collect();
        let p = seg.probabilities(&cut[0].d, &cut[1].d, &cut[2].d, mw, mh)?;
        let mut kinds = vec![Plane::new(p[0].w, p[0].h, 0.0); n];
        for class in 0..CLASSES {
            let kind = KINDS.iter().position(|k| k.1.contains(&(class as u8))).unwrap_or(KINDS.len() + class);
            kinds[kind] = kinds[kind].zip(&p[class], |a, b| a + b);
        }
        // put the look in its place on the grid, fading out towards the sides that cut through the picture
        let (tx, ty) = ((left * gw as f32) as usize, (top * gh as f32) as usize);
        let (tw, th) = (((share * gw as f32) as usize).min(gw - tx), ((share * gh as f32) as usize).min(gh - ty));
        let fade = |i: usize, n: usize, start: bool, end: bool| {
            let t = (i as f32 + 0.5) / n as f32;
            let a: f32 = if start { 1.0 } else { (t / 0.2).min(1.0) };
            let b: f32 = if end { 1.0 } else { ((1.0 - t) / 0.2).min(1.0) };
            a.min(b)
        };
        let weight = Plane::from_fn(tw, th, |x, y| say * fade(x, tw, left == 0.0, left + share >= 0.999) * fade(y, th, top == 0.0, top + share >= 0.999));
        for (sum, kind) in sum.iter_mut().zip(&kinds) {
            let kind = resize_linear(kind, tw, th);
            for y in 0..th {
                for x in 0..tw {
                    sum.d[(ty + y) * gw + tx + x] += weight.d[y * tw + x] * kind.d[y * tw + x];
                }
            }
        }
        for y in 0..th {
            for x in 0..tw {
                total.d[(ty + y) * gw + tx + x] += weight.d[y * tw + x];
            }
        }
    }
    let out: Vec<Plane> = sum.iter().map(|s| s.zip(&total, |s, t| s / t.max(1e-6))).collect();
    let bytes: Vec<u8> = out.iter().flat_map(|p| p.d.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)).collect();
    image::save_buffer(store, &bytes, gw as u32, (gh * n) as u32, image::ColorType::L8)?;
    // hand on exactly what was saved, so a rerun from the cache gives the same picture
    Ok(bytes.chunks(gw * gh).map(|c| Plane::from_vec(gw, gh, c.iter().map(|&v| v as f32 / 255.0).collect())).collect())
}

/// Edge-following filter guided by all three colours, so that an edge between two colours of the same brightness
/// (a curtain against a white wall in sky light) is still an edge.
pub fn follow_colour(guide: &Rgb, p: &Plane, r: usize, eps: f32) -> Plane {
    let _t = crate::prof::span("filter follow_colour");
    if let Some(gpu) = crate::gpu::shared().filter(|_| p.d.len() >= crate::img::GPU_PIXELS) {
        match gpu.guided([&guide[0].d, &guide[1].d, &guide[2].d], &p.d, p.w, p.h, r, eps) {
            Ok(d) => return Plane::from_vec(p.w, p.h, d),
            Err(e) => eprintln!("GPU filter failed, using the CPU: {e:#}"),
        }
    }
    follow_colour_cpu(guide, p, r, eps)
}

fn follow_colour_cpu(guide: &Rgb, p: &Plane, r: usize, eps: f32) -> Plane {
    let mean = |x: &Plane| box_mean(x, r);
    let product = |a: &Plane, b: &Plane| mean(&a.zip(b, |a, b| a * b));
    let m: [Plane; 3] = std::array::from_fn(|c| mean(&guide[c]));
    let mp = mean(p);
    let cov_p: [Plane; 3] = std::array::from_fn(|c| product(&guide[c], p).zip(&m[c].zip(&mp, |a, b| a * b), |x, y| x - y));
    let cov = |i: usize, j: usize| product(&guide[i], &guide[j]).zip(&m[i].zip(&m[j], |a, b| a * b), |x, y| x - y);
    let v = [cov(0, 0), cov(0, 1), cov(0, 2), cov(1, 1), cov(1, 2), cov(2, 2)];
    let n = p.d.len();
    let mut a = [vec![0f32; n], vec![0f32; n], vec![0f32; n]];
    let mut b = vec![0f32; n];
    for i in 0..n {
        let [rr, rg, rb, gg, gb, bb] = std::array::from_fn(|k| v[k].d[i]);
        let (rr, gg, bb) = (rr + eps, gg + eps, bb + eps);
        let c = [gg * bb - gb * gb, gb * rb - rg * bb, rg * gb - gg * rb, rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg];
        let det = (rr * c[0] + rg * c[1] + rb * c[2]).max(1e-12);
        let s = [cov_p[0].d[i], cov_p[1].d[i], cov_p[2].d[i]];
        let k = [
            (c[0] * s[0] + c[1] * s[1] + c[2] * s[2]) / det,
            (c[1] * s[0] + c[3] * s[1] + c[4] * s[2]) / det,
            (c[2] * s[0] + c[4] * s[1] + c[5] * s[2]) / det,
        ];
        for j in 0..3 {
            a[j][i] = k[j];
        }
        b[i] = mp.d[i] - k[0] * m[0].d[i] - k[1] * m[1].d[i] - k[2] * m[2].d[i];
    }
    let a = a.map(|d| mean(&Plane::from_vec(p.w, p.h, d)));
    let b = mean(&Plane::from_vec(p.w, p.h, b));
    Plane::from_fn(p.w, p.h, |x, y| {
        let i = y * p.w + x;
        a[0].d[i] * guide[0].d[i] + a[1].d[i] * guide[1].d[i] + a[2].d[i] * guide[2].d[i] + b.d[i]
    })
}

/// The share of every place that each kind gets, at the picture's size: edges follow the picture, and the kinds
/// compete, so their shares add up to one.
pub fn shares(looks: &[Plane], rgb: &Rgb) -> Vec<Plane> {
    let _t = crate::prof::span("stage object shares");
    let (w, h) = (rgb[0].w, rgb[0].h);
    let mut out: Vec<Plane> = looks
        .iter()
        .map(|p| {
            let up = resize_linear(p, w, h);
            if up.max() < 0.2 {
                return Plane::new(w, h, 0.0);
            }
            follow_colour(rgb, &up, (w / 180).max(2), 4e-4).map(|v| v.clamp(0.0, 1.0).powi(3))
        })
        .collect();
    let total = out.iter().fold(Plane::new(w, h, 0.0), |acc, p| acc.zip(p, |a, b| a + b));
    for p in &mut out {
        *p = p.zip(&total, |v, t| v / t.max(1e-6));
    }
    out
}

/// One object per connected patch of a kind.
pub fn find(shares: &[Plane]) -> Vec<Object> {
    let _t = crate::prof::span("stage object find");
    let (w, h) = (shares[0].w, shares[0].h);
    let mut out = Vec::new();
    for (plane, share) in shares.iter().enumerate() {
        if share.max() <= 0.5 {
            continue;
        }
        let (name, care) = KINDS.get(plane).map_or_else(|| (CLASS_NAMES[plane - KINDS.len()], Care::Rest), |k| (k.0, k.2));
        let (lab, st) = components(&share.map(|v| (v > 0.5) as u8 as f32));
        let mut number = 0;
        for (n, s) in st.iter().enumerate().skip(1) {
            if s.area < SPECK as _ {
                continue;
            }
            number += 1;
            // the soft edge of this patch only, not of others of the same kind
            let own = Plane::from_vec(w, h, lab.iter().map(|&k| (k as usize == n) as u8 as f32).collect());
            let near = gauss(&own, 2.0);
            let mask = share.zip(&near, |s, n| s * (n * 5.0).min(1.0));
            out.push(Object { name: format!("{name} {number}"), care, mask });
        }
    }
    join_fragments(&mut out);
    let claimed = out.iter().fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, |a, b| a + b));
    out.push(Object { name: "everything else".into(), care: Care::Rest, mask: claimed.map(|v| (1.0 - v).clamp(0.0, 1.0)) });
    out
}

/// A small, unsure patch of "bed" or "pillow" with bedding all round it is a part of that bedding, not a thing of its
/// own: cleaned apart from the rest it would come out as a pale dot on a pillow.
fn join_fragments(objects: &mut Vec<Object>) {
    let linen = |o: &Object| o.name.starts_with("bed ") || o.name.starts_with("pillow ");
    let mut i = 0;
    while i < objects.len() {
        let o = &objects[i];
        let inside: Vec<usize> = (0..o.mask.d.len()).filter(|&k| o.mask.d[k] > 0.3).collect();
        let sure = inside.iter().map(|&k| o.mask.d[k]).sum::<f32>() / inside.len().max(1) as f32;
        let mut joined = false;
        if linen(o) && sure < 0.65 && inside.len() < o.mask.d.len() / 200 {
            let r = ((inside.len() as f32).sqrt() as usize / 2).max(2);
            let near = crate::img::box_mean(&o.mask.map(|v| (v > 0.3) as u8 as f32), r);
            let ring: Vec<usize> = (0..o.mask.d.len()).filter(|&k| near.d[k] > 0.02 && o.mask.d[k] <= 0.3).collect();
            let held = |p: &Object| ring.iter().filter(|&&k| p.mask.d[k] > 0.3).count();
            let around = (0..objects.len()).filter(|&j| j != i && linen(&objects[j])).max_by_key(|&j| held(&objects[j]));
            if let Some(j) = around.filter(|&j| held(&objects[j]) * 10 > ring.len() * 7) {
                let part = objects[i].mask.clone();
                objects[j].mask = objects[j].mask.zip(&part, |a, b| (a + b).min(1.0));
                objects.remove(i);
                joined = true;
            }
        }
        if !joined {
            i += 1;
        }
    }
}

/// The smallest outline without dents around the mask (cupboards and mirrors are boxes and panes), filled.
fn solid(m: &Plane) -> Plane {
    let (w, h) = (m.w, m.h);
    // only the two ends of each row can be corners of the outline
    let mut ends: Vec<(i64, i64)> = Vec::new();
    for y in 0..h {
        let on = |x: &usize| m.d[y * w + x] > 0.5;
        if let Some((a, b)) = (0..w).find(on).zip((0..w).rev().find(on)) {
            ends.extend([(a as i64, y as i64), (b as i64, y as i64)]);
        }
    }
    if ends.len() < 3 {
        return m.clone();
    }
    ends.sort_unstable();
    let turns_right = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0) <= 0;
    let chain = |points: &mut dyn Iterator<Item = (i64, i64)>| {
        let mut c: Vec<(i64, i64)> = Vec::new();
        for p in points {
            while c.len() > 1 && turns_right(c[c.len() - 2], c[c.len() - 1], p) {
                c.pop();
            }
            c.push(p);
        }
        c.pop();
        c
    };
    let mut hull = chain(&mut ends.iter().copied());
    hull.extend(chain(&mut ends.iter().rev().copied()));
    let mut out = m.clone();
    for y in 0..h as i64 {
        let cross: Vec<f32> = (0..hull.len())
            .filter_map(|k| {
                let (a, b) = (hull[k], hull[(k + 1) % hull.len()]);
                (a.1 != b.1 && y >= a.1.min(b.1) && y <= a.1.max(b.1)).then(|| a.0 as f32 + (b.0 - a.0) as f32 * (y - a.1) as f32 / (b.1 - a.1) as f32)
            })
            .collect();
        let (from, to) = cross.iter().fold((f32::MAX, f32::MIN), |r, &x| (r.0.min(x), r.1.max(x)));
        if from <= to {
            for x in from.ceil() as usize..=(to.floor() as usize).min(w - 1) {
                out.d[y as usize * w + x] = 1.0;
            }
        }
    }
    out
}

/// Speckled stone has colour of its own at every grain, and the model reads it as earth, bed or whatever else: large
/// speckled things, and the counters touching them, become one "stone" object that is left as developed.
pub fn stone(objects: &mut Vec<Object>, plain: &Rgb) {
    let [l, a, b] = to_lab(plain);
    let (w, h) = (l.w, l.h);
    let grain = |p: &Plane| p.zip(&gauss(p, 1.5), |v, s| (v - s).abs());
    let (gl, ga, gb) = (grain(&l), grain(&a), grain(&b));
    let colour = ga.zip(&gb, |a, b| a + b);
    let speckled: Vec<bool> = objects
        .iter()
        .map(|o| {
            let here = inside(&o);
            o.care != Care::Lamp && here.len() * 3 > w * h / 50 && !["everything else", "flower", "plant"].iter().any(|n| o.name.starts_with(n)) && at(&gl, &here, 50.0) > 2.5 && at(&colour, &here, 50.0) > 1.4
        })
        .collect();
    let mut mask = Plane::new(w, h, 0.0);
    for (o, _) in objects.iter().zip(&speckled).filter(|p| *p.1) {
        mask = mask.zip(&o.mask, f32::max);
    }
    if mask.max() == 0.0 {
        return;
    }
    let near = gauss(&mask, w as f32 * 0.008);
    let joins: Vec<bool> = objects
        .iter()
        .zip(&speckled)
        .map(|(o, &s)| s || (o.name.starts_with("counter") && inside(o).iter().any(|&i| near.d[i] > 0.1)))
        .collect();
    let mut joined = Plane::new(w, h, 0.0);
    let mut k = 0;
    objects.retain(|o| {
        k += 1;
        if joins[k - 1] {
            joined = joined.zip(&o.mask, |a, b| (a + b).min(1.0));
        }
        !joins[k - 1]
    });
    objects.push(Object { name: "stone 1".into(), care: Care::Stone, mask: joined });
}

/// The window mask with what stands before the windows taken out, and with what is too dim to be daylight taken off.
/// `room` is the picture at the room exposure, where glass is all but blown.
pub fn clear_glass(glass: &Plane, room: &Rgb, objects: &[Object]) -> Plane {
    let (w, h) = (glass.w, glass.h);
    let front = objects
        .iter()
        .filter(|o| IN_FRONT.iter().any(|k| o.name.starts_with(k)))
        .fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, f32::max));
    let light = to_lab(room)[0].clone();
    // cupboards and mirrors are solid: what shows inside their outline is their door, however bright
    let front = objects.iter().filter(|o| o.name.starts_with("cupboard") || o.name.starts_with("mirror")).fold(front, |acc, o| acc.zip(&solid(&o.mask), f32::max));
    let mut out = glass.zip(&front, |g, f| g * (1.0 - step((f - 0.35) / 0.3)));
    // a whole patch that is dim at the room exposure is a reflection or a dark thing indoors
    let (lab, st) = components(&out.map(|v| (v > 0.5) as u8 as f32));
    let mut values = vec![Vec::new(); st.len()];
    for (i, &k) in lab.iter().enumerate() {
        if k > 0 {
            values[k as usize].push(light.d[i]);
        }
    }
    let dim: Vec<bool> = values.iter().map(|v| !v.is_empty() && percentile(v, 75.0) < 72.0).collect();
    // along the outline of a window, only what the room exposure already shows bright is glass
    let inner = gauss(&out, w as f32 * 0.006);
    // a small patch cut off from the windows and touching a cupboard or a mirror is the window seen in its door
    let glossy = objects.iter().filter(|o| o.name.starts_with("cupboard") || o.name.starts_with("mirror")).fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, f32::max));
    let close = gauss(&glossy, w as f32 * 0.008);
    let largest = values.iter().map(Vec::len).max().unwrap_or(0);
    let mut beside = vec![false; st.len()];
    for (i, &k) in lab.iter().enumerate() {
        beside[k as usize] |= k > 0 && close.d[i] > 0.15;
    }
    let mirrored: Vec<bool> = values.iter().zip(&beside).map(|(v, &b)| b && v.len() * 5 < largest).collect();
    for i in 0..w * h {
        let edge = 1.0 - step((inner.d[i] - 0.75) / 0.2);
        let lit = step((light.d[i] - 58.0) / 14.0);
        out.d[i] *= 1.0 - edge * (1.0 - lit);
        if dim[lab[i] as usize] || mirrored[lab[i] as usize] {
            out.d[i] = 0.0;
        }
    }
    out
}

fn step(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn inside(o: &Object) -> Vec<usize> {
    (0..o.mask.d.len()).filter(|&i| o.mask.d[i] > 0.6).step_by(3).collect()
}

fn at(p: &Plane, at: &[usize], share: f32) -> f32 {
    let v: Vec<f32> = at.iter().map(|&i| p.d[i]).collect();
    if v.is_empty() { 0.0 } else { percentile(&v, share) }
}

/// Where one object's corrected picture belongs.
#[derive(Clone, Copy)]
pub struct Rect {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn cut(&self, p: &Plane) -> Plane {
        Plane::from_fn(self.w, self.h, |x, y| p.d[(self.y0 + y) * p.w + self.x0 + x])
    }

    fn cut_rgb(&self, p: &Rgb) -> Rgb {
        std::array::from_fn(|c| self.cut(&p[c]))
    }

    pub fn paste(&self, part: &Plane, into: &mut Plane) {
        for y in 0..self.h {
            let at = (self.y0 + y) * into.w + self.x0;
            into.d[at..at + self.w].copy_from_slice(&part.d[y * self.w..(y + 1) * self.w]);
        }
    }

    /// The part of the picture a mask shows anything in, with `margin` around it.
    fn around(m: &Plane, margin: usize) -> Option<Rect> {
        let mut r = [m.h, m.w, 0, 0];
        for (i, _) in m.d.iter().enumerate().filter(|p| *p.1 > 0.004) {
            let (x, y) = (i % m.w, i / m.w);
            r = [r[0].min(y), r[1].min(x), r[2].max(y + 1), r[3].max(x + 1)];
        }
        (r[2] > 0).then(|| {
            let (x0, y0) = (r[1].saturating_sub(margin), r[0].saturating_sub(margin));
            Rect { x0, y0, w: (r[3] + margin).min(m.w) - x0, h: (r[2] + margin).min(m.h) - y0 }
        })
    }
}

/// A mask at the picture's size. Masks are found once, at draft size, so drafts and full runs decide alike.
fn at_size(mask: &Plane, w: usize, h: usize) -> Plane {
    if (mask.w, mask.h) == (w, h) { mask.clone() } else { resize_linear(mask, w, h) }
}

/// All objects whose name starts with `kind`, as one mask at the picture's size.
fn together(objects: &[Object], w: usize, h: usize, kind: &str) -> Plane {
    let mut all: Option<Plane> = None;
    for o in objects.iter().filter(|o| o.name.starts_with(kind)) {
        all = Some(all.map_or_else(|| o.mask.clone(), |a| a.zip(&o.mask, f32::max)));
    }
    all.map_or_else(|| Plane::new(w, h, 0.0), |a| at_size(&a, w, h))
}

/// Share of the lamp light's warmth a kitchen seen across the room keeps: its lamps set the mood.
const KEPT_WARMTH: f32 = 0.85;

/// The kitchen when it is a part of the room seen from outside it: around the appliances and counters, up to the
/// ceiling lamps above them. A photo taken in the kitchen (they fill much of it) has none, and is balanced as a whole.
fn kitchen(objects: &[Object], w: usize, h: usize) -> Plane {
    let none = Plane::new(w, h, 0.0);
    let mut all: Option<Plane> = None;
    for o in objects.iter().filter(|o| ["appliance", "dishwasher"].iter().any(|k| o.name.starts_with(k))) {
        all = Some(all.map_or_else(|| o.mask.clone(), |a| a.zip(&o.mask, f32::max)));
    }
    let Some(found) = all else { return none };
    let (mw, mh) = (found.w, found.h);
    let bounds = |m: &Plane| {
        let mut r = [mw, mh, 0, 0];
        for (i, _) in m.d.iter().enumerate().filter(|p| *p.1 > 0.6) {
            let (x, y) = (i % mw, i / mw);
            r = [r[0].min(x), r[1].min(y), r[2].max(x + 1), r[3].max(y + 1)];
        }
        (r[2] > r[0]).then_some(r)
    };
    let Some([mut x0, mut y0, mut x1, mut y1]) = bounds(&found) else { return none };
    // the counters and cupboards around them belong to it (a bathroom has those too, but no appliances)
    let (aw, ah) = (x1 - x0, y1 - y0);
    let near = [x0.saturating_sub(2 * aw), y0.saturating_sub(ah), x1 + 2 * aw, y1 + ah / 3];
    for o in objects.iter().filter(|o| o.name.starts_with("counter") || o.name.starts_with("cupboard")) {
        let Some(r) = bounds(&o.mask) else { continue };
        let (cx, cy) = ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2);
        if cx >= near[0] && cx < near[2] && cy >= near[1] && cy < near[3] {
            (x0, y0, x1, y1) = (x0.min(r[0]), y0.min(r[1]), x1.max(r[2]), y1.max(r[3]));
        }
    }
    let (bw, bh) = ((x1 - x0) as f32 / mw as f32, (y1 - y0) as f32 / mh as f32);
    if bw * bh > 0.15 {
        return none;
    }
    // counters reach a little beyond the appliances; the lamps and cupboards are well above them
    let (left, right) = (x0 as f32 / mw as f32 - 0.15 * bw, x1 as f32 / mw as f32 + 0.15 * bw);
    let (top, bottom) = (y0 as f32 / mh as f32 - 1.0 * bh, y1 as f32 / mh as f32 + 0.1 * bh);
    let soft = 0.03;
    Plane::from_fn(w, h, |x, y| {
        let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
        step((u - left) / soft) * step((right - u) / soft) * step((v - top) / soft) * step((bottom - v) / soft)
    })
}

/// Correct each object and hand it over: its number, where it is, its corrected part of the picture and its mask
/// there. `plain` is the developed photo, `toggled` the general clean-up (used for lamps), `glass` the window mask:
/// nothing seen through a window is touched. Only one object is held at a time, so full-size photos fit in memory.
const BATCH: usize = 6; // objects cleaned at once, at most
const BATCH_SHARE: f32 = 1.0; // and together no more than this much of the picture

pub fn correct(plain: &Rgb, toggled: &Rgb, glass: &Plane, objects: &[Object], target: &RoomTarget, mut each: impl FnMut(usize, Rect, Rgb, Plane)) {
    let _t = crate::prof::span("stage object correct");
    let [full_l, full_a, full_b] = to_lab(plain);
    let (width, height) = (full_l.w, full_l.h);
    let wide = width as f32;
    let walls = together(objects, width, height, "wall");
    let wall_at: Vec<usize> = (0..width * height).filter(|&i| walls.d[i] > 0.6 && glass.d[i] < 0.1).step_by(3).collect();
    let wall_light = at(&full_l, &wall_at, 60.0);
    let trim = Trim::find(&full_l, &full_a, &full_b, glass, objects, target);
    // a photo whose ceiling is neutral has white paint, so a purely yellow wall in it is lamp light
    let ceilings = together(objects, width, height, "ceiling");
    let ceiling_at: Vec<usize> = (0..width * height).filter(|&i| ceilings.d[i] > 0.6 && glass.d[i] < 0.1).step_by(3).collect();
    let white_ceiling = ceiling_at.len() * 3 * 50 > width * height && at(&full_a, &ceiling_at, 50.0).hypot(at(&full_b, &ceiling_at, 50.0)) < 6.0;
    // the colour and surroundings of every coloured thing that keeps its own colour
    let coloured: Vec<(Rect, [f32; 3])> = objects
        .iter()
        .filter(|o| matches!(o.care, Care::Keep | Care::Own))
        .filter_map(|o| {
            let mask = at_size(&o.mask, width, height);
            let at_thing: Vec<usize> = (0..width * height).filter(|&i| mask.d[i] > 0.6).step_by(7).collect();
            let [l, a, b] = [&full_l, &full_a, &full_b].map(|p| at(p, &at_thing, 50.0));
            (at_thing.len() * 7 * 60 > width * height && a.hypot(b) > 15.0).then(|| Rect::around(&mask, width / 20)).flatten().map(|r| (r, [l, a, b]))
        })
        .collect();
    // a bathroom's washer is no kitchen
    let bathroom = crate::review::room(objects) == "bathroom";
    let warm_room = if bathroom { Plane::new(width, height, 0.0) } else { kitchen(objects, width, height) };
    let spots = crate::probe::spots();
    for &(x, y) in spots.iter().filter(|p| p.0 < width && p.1 < height) {
        let i = y * width + x;
        let before = [full_l.d[i], full_a.d[i], full_b.d[i]];
        println!("probe {} {x},{y} developed: {}, window mask {:.2}, walls are L {wall_light:.0}", crate::prof::current(), crate::probe::show(before), glass.d[i]);
    }
    let one = |n: usize| -> Option<(usize, Rect, Rgb, Plane)> {
        let o = &objects[n];
        let mask = at_size(&o.mask, width, height);
        let rect = Rect::around(&mask, (wide * 0.04) as usize + 1)?;
        let plain = rect.cut_rgb(plain);
        let mut mask = rect.cut(&mask);
        if o.mask.w < width {
            // settle the enlarged mask onto the full-size edges
            mask = follow_colour(&plain, &mask, (width / 600).max(2), 2e-4).map(|v| v.clamp(0.0, 1.0));
        }
        let o = Object { name: o.name.clone(), care: o.care, mask };
        let [l, a, b] = [rect.cut(&full_l), rect.cut(&full_a), rect.cut(&full_b)];
        let (w, h) = (l.w, l.h);
        let toggled = rect.cut_rgb(toggled);
        let glass = rect.cut(glass);
        let trim = trim.cut(rect);
        let walls = rect.cut(&walls);
        // how much of the lamps' warmth stays at each place
        let cosy = rect.cut(&warm_room).map(|v| KEPT_WARMTH * v);
        let wall_at: Vec<usize> = (0..w * h).filter(|&i| walls.d[i] > 0.6 && glass.d[i] < 0.1).step_by(3).collect();
            let here = inside(&o);
            let (ma, mb) = (at(&a, &here, 50.0), at(&b, &here, 50.0));
            // white, or a light thing tinted nothing but blue: the sky can lay more colour on white than it has
            let mut white = ma.hypot(mb) < WHITE_CHROMA || (mb < 0.0 && ma.abs() < 6.0 && ma.hypot(mb) < 26.0 && at(&l, &here, 50.0) > 68.0);
            // what is meant to be white (walls, fittings) may be covered in sky light much stronger than that: light,
            // blue, and hardly any red in it
            white |= o.care == Care::White && mb < 0.0 && ma.abs() < SKY_RED && ma.hypot(mb) < 45.0 && at(&l, &here, 50.0) > 55.0;
            let glimpse = o.care == Care::White && !white && mb > 0.0 && ma.abs() < SKY_RED && here.len() * 60 < w * h;
            white |= glimpse;
            white |= white_ceiling && o.name.starts_with("wall") && ma.abs() < 4.0 && mb > 0.0 && mb < 35.0 && at(&l, &here, 50.0) > 45.0;
            // a mask too small to say what colour its thing is (slivers of curtain or door along a wardrobe)
            let tiny = here.len() * 250 < w * h;
            let care = match o.care {
                Care::Own | Care::Rest if tiny => Care::Rest,
                // speckled stone can average out to grey; white things have hardly any red in any part of them
                Care::Own if white && at(&a, &here, 75.0) < 5.0 => Care::White,
                Care::White if !white && mb < 0.0 && ma.abs() < SKY_RED && at(&l, &here, 50.0) < 45.0 => Care::Stone,
                c => c,
            };
            let done = 'treat: {
            match care {
                Care::Keep => plain.clone(),
            // a screen showing a picture is bright, and keeps its colours
            Care::Screen if at(&l, &here, 50.0) > 65.0 => plain.clone(),
            Care::Screen => {
                let kept = Plane::from_fn(w, h, |x, y| {
                    let i = y * w + x;
                    1.0 - 0.7 * step(-b.d[i] / 10.0) * (1.0 - glass.d[i])
                });
                from_lab(&[l.clone(), a.zip(&kept, |v, k| v * k), b.zip(&kept, |v, k| v * k)])
            }
                // stone's polish shows the sky in patches: a thing that is strongly blue as a whole is that colour itself
                // (a curtain taken for stone)
                Care::Stone if mb < -20.0 && at(&b, &here, 75.0) < -15.0 => plain.clone(),
                Care::Stone => {
                    // blue with little red on stone is the sky in its polish; stone's own colours are warm or faint
                    let new_b = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        let blue = step(-b.d[i] / 5.0) * (1.0 - step((a.d[i].abs() - SKY_RED) / 4.0)) * (1.0 - step((a.d[i].hypot(b.d[i]) - 32.0) / 10.0));
                        b.d[i] * (1.0 - 0.85 * blue * (1.0 - glass.d[i]))
                    });
                    from_lab(&[l.clone(), a.clone(), new_b])
                }
                Care::Lamp => toggled.clone(),
                Care::Rest => {
                    // a curtain or frame that is light and blue all over is that colour itself
                    let edge = o.name.starts_with("curtain") || o.name.starts_with("window");
                    if edge && !tiny && mb < -10.0 && at(&l, &here, 50.0) > 62.0 {
                        break 'treat (plain.clone());
                    }
                    // mirrors and the gaps between things also show lamp light on white
                    let lamps = o.name.starts_with("mirror") || o.name == "everything else";
                    let (dim, strong) = if edge { (64.0, 22.0) } else { (60.0, 28.0) };
                    // lamp light lies on a surface as a broad wash; a painted pattern (the dots on a tile) is small
                    let wash = (lamps && (o.name.starts_with("mirror") || o.name == "everything else")).then(|| {
                        let r = (w / 60).max(3);
                        spread_max(&spread_min(&b, r), 2 * r)
                    });
                    let weight = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        let chroma = a.d[i].hypot(b.d[i]);
                        let washed = wash.as_ref().map_or(0.0, |p| {
                            step((p.d[i] - 18.0) / 8.0) * step((SKY_RED - a.d[i].abs()) / 3.0) * step((l.d[i] - 34.0) / 8.0)
                        });
                        // the gaps between things are mostly slivers of white things, so light, red-free blue is sky there
                        let red = if tiny { 15.0 } else { SKY_RED - 2.0 };
                        let pale = if o.name == "everything else" || tiny { step((l.d[i] - 46.0) / 12.0) * (1.0 - step((a.d[i].abs() - red) / 5.0)) } else { 0.0 };
                        let sky = step(-b.d[i] / 5.0) * (1.0 - step((chroma - strong - pale * (if tiny { 62.0 } else { 45.0 } - strong)) / 12.0));
                        let sky = sky * step((l.d[i] - dim + pale * 14.0) / 12.0);
                        // lamp yellow: on bright surfaces, and on dimmer ones where there is hardly any red (not wood).
                        // A mirror shows anything, painted patterns too, so only its bright surfaces count
                        let dimmer = !o.name.starts_with("mirror") && l.d[i] > 38.0 && a.d[i].abs() < SKY_RED - 2.0;
                        let yellow = lamps && b.d[i] > 1.5 * a.d[i].abs() && (l.d[i] > 68.0 || dimmer);
                        let lamp = if yellow { step((b.d[i] - target.b - 1.0) / 3.0) * (1.0 - step((chroma - 30.0) / 12.0)) * step((l.d[i] - 38.0) / 10.0) } else { 0.0 };
                        // among the things nobody named, what is dim and strongly coloured is cloth or wood, not light
                        // (a chair at the frame's edge)
                        let thing = if o.name == "everything else" && l.d[i] < 0.80 * wall_light { step((chroma - 24.0) / 6.0) } else { 0.0 };
                        sky.max((lamp * (1.0 - thing)).max(washed * (1.0 - thing)) * (1.0 - cosy.d[i])) * (1.0 - glass.d[i])
                    });
                    let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        p.d[i] + weight.d[i] * 0.9 * (t - p.d[i])
                    });
                    from_lab(&[l.clone(), toward(&a, target.a), toward(&b, target.b)])
                }
                Care::White | Care::Ceiling => {
                    // a painted wall or a coloured cover is not white, and stays as it is
                    if !white && care == Care::White {
                        break 'treat (plain.clone());
                    }
                    let ceiling = care == Care::Ceiling;
                    let linen = o.name.starts_with("bed") || o.name.starts_with("pillow") || o.name.starts_with("towel");
                    // white cloth should read as white as the wall beside it
                    let lift = if linen && wall_light > 0.0 { (wall_light - at(&l, &here, 70.0)).clamp(0.0, 9.0) } else { 0.0 };
                    // a sofa merged with white furniture is a large dim yellowish area; the shaded sides and legs of
                    // white furniture are small ones
                    let muted = |i: usize| b.d[i] > 0.0 && l.d[i] < 0.80 * wall_light;
                    let fabric = if o.name.starts_with("furniture") {
                        let n = here.iter().filter(|&&i| muted(i) && a.d[i].hypot(b.d[i]) > 3.0 && glass.d[i] < 0.1).count();
                        step(((3 * n) as f32 / (width * height) as f32 - 0.006) / 0.006)
                    } else {
                        0.0
                    };
                    let weight = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        // how strong a tint may be and still be light lying on white: lamps throw strong yellow, the
                        // sky strong blue, while red or green that strong is a thing of its own
                        let lamp = b.d[i] > 1.5 * a.d[i].abs() && l.d[i] > 68.0;
                        // (on something dim, a strong blue is the thing itself: a curtain fold, not the sky)
                        let dim_lamp = !lamp && b.d[i] > 1.5 * a.d[i].abs() && l.d[i] > 38.0 && a.d[i].abs() < SKY_RED - 2.0;
                        // pure yellow (next to no red or green in it) on paint is lamp light however strong
                        let pure = b.d[i] > 0.0 && a.d[i].abs() < SKY_RED + 2.0 && l.d[i] > if ceiling || glimpse { 30.0 } else { 55.0 };
                        let mut from = if pure && b.d[i] > 1.5 * a.d[i].abs() { if ceiling { 90.0 } else { 70.0 } } else if lamp { 62.0 } else if dim_lamp { 36.0 } else if b.d[i] < 0.0 { 18.0 + 24.0 * step((l.d[i] - 55.0) / 20.0) } else if ceiling { 48.0 } else { 26.0 };
                        // a floor or piece of furniture judged white: its mask often reaches onto wood, so only a mild
                        // yellow counts as light there
                        if o.care == Care::Own && b.d[i] > 0.0 && a.d[i] > 3.0 {
                            from = from.min(22.0);
                        }
                        // shaded paint beside lamps turns orange, stronger than the plain limit
                    if (o.name.starts_with("wall") || ceiling) && a.d[i] > 0.0 && a.d[i] < 14.0 && b.d[i] > a.d[i] {
                        from = from.max(36.0);
                    }
                    // and what is clearly darker than the walls is no white thing at all: its mask takes in fabric
                        if muted(i) {
                            // dim and strongly coloured is cloth however little of it shows: the shaded side of white
                            // furniture is only faintly tinted
                            let cloth = if o.name.starts_with("furniture") { step((a.d[i].hypot(b.d[i]) - 24.0) / 6.0) } else { 0.0 };
                            from -= fabric.max(cloth) * (from - from.min(1.0));
                        }
                        if b.d[i] < 0.0 {
                            // light blue with hardly any red is sky light on white; blue cloth is darker and redder
                            let sky = step((l.d[i] - 46.0) / 12.0) * (1.0 - step((a.d[i].abs() - SKY_RED + 2.0) / 5.0));
                            from = from.max(18.0 + 30.0 * sky);
                        }
                        // the mood worth keeping is the lamps' yellow; a pink glow is a stain
                    let kept = if b.d[i] > 0.0 { cosy.d[i] * (1.0 - step((a.d[i] - 0.6 * b.d[i]) / 5.0)) } else { 0.0 };
                        (1.0 - step((a.d[i].hypot(b.d[i]) - from) / 14.0)) * (1.0 - kept) * (1.0 - glass.d[i])
                    });
                    let new_l = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        let v = l.d[i] + lift * step((l.d[i] - 45.0) / 20.0) * (1.0 - glass.d[i]);
                        v + 0.2 * (92.0 - v).clamp(0.0, 12.0) * step((v - 58.0) / 12.0) * weight.d[i]
                    });
                    let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        p.d[i] + weight.d[i] * 0.9 * (t - p.d[i])
                    });
                    from_lab(&[new_l, toward(&a, target.a), toward(&b, target.b)])
                }
                Care::Own => {
                    // Blue light on a warm thing (sky in a glossy door) goes back to the thing's own colour, taken from
                    // its warmest part. Only pixels that are actually blue: a white wall at the edge stays white, and
                    // so does anything much lighter than the thing (what is seen through an open doorway).
                    let warm_b = at(&b, &here, 85.0);
                    if warm_b < 6.0 {
                        // a red-brown door with no warm part left is covered in sky light: wood is about as
                        // yellow as it is red
                        if !(o.name.starts_with("door") && ma > 7.0) {
                            break 'treat (plain.clone());
                        }
                        // where the sky washed even the red out, well inside the door, it takes the door's own red
                        let deep = gauss(&o.mask, wide * 0.006);
                        let washed = |i: usize| step(-b.d[i] / 10.0) * step((deep.d[i] - 0.9) / 0.08);
                        let red = Plane::from_fn(w, h, |x, y| {
                            let i = y * w + x;
                            a.d[i] + washed(i) * (1.0 - glass.d[i]) * (ma - a.d[i]).max(0.0)
                        });
                        let back = Plane::from_fn(w, h, |x, y| {
                            let i = y * w + x;
                            b.d[i] + step(red.d[i] / 8.0) * (1.0 - glass.d[i]) * (0.6 * red.d[i] - b.d[i]).max(0.0)
                        });
                        break 'treat (from_lab(&[l.clone(), red, back]));
                    }
                    let warmest: Vec<usize> = here.iter().copied().filter(|&i| b.d[i] >= warm_b - 4.0).collect();
                    let (ra, rb) = (at(&a, &warmest, 50.0), 0.8 * warm_b);
                    let light = at(&l, &here, 50.0);
                    // nor does anything far darker than the warm part: that is another thing under the same mask (black
                    // leather beside white furniture), and warming it turns it brown
                    let warm_light = at(&l, &warmest, 50.0);
                    let weight = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        step((-1.0 - b.d[i]) / 8.0) * step((light + 18.0 - l.d[i]) / 8.0) * step((l.d[i] - warm_light + 34.0) / 8.0) * (1.0 - glass.d[i])
                    });
                    let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        p.d[i] + weight.d[i] * (t - p.d[i])
                    });
                    let [mut na, mut nb] = [toward(&a, ra), toward(&b, rb)];
                    if o.name.starts_with("door") && ma > 7.0 {
                        // a red-brown door's mask often takes in the room seen beyond it: what has no red at all but is
                        // yellow or olive there is that room's lamp light, not the door
                        for i in 0..w * h {
                            let chroma = a.d[i].hypot(b.d[i]);
                            let beyond = step((6.0 - a.d[i]) / 5.0) * step((b.d[i] - 6.0) / 8.0) * (1.0 - step((chroma - 55.0) / 12.0)) * (1.0 - glass.d[i]);
                            na.d[i] += 0.9 * beyond * (target.a - na.d[i]);
                            nb.d[i] += 0.9 * beyond * (target.b - nb.d[i]);
                        }
                    }
                    if ma <= 7.0 {
                        break 'treat (from_lab(&[l.clone(), na, nb]));
                    }
                    let deep = gauss(&o.mask, wide * 0.006);
                    let sheen = Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        step((-3.0 - b.d[i]) / 6.0) * step((deep.d[i] - 0.9) / 0.08) * (1.0 - weight.d[i]) * (1.0 - glass.d[i])
                    });
                    // a sheen is the thing's own colour, washed out
                    let washed = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
                        let i = y * w + x;
                        p.d[i] + sheen.d[i] * (0.6 * t - p.d[i])
                    });
                    from_lab(&[l.clone(), washed(&na, ra), washed(&nb, rb)])
                }
                Care::Picture => {
                    // the colour of the light falling on it: how far the wall around it is from neutral
                    let around = gauss(&o.mask, wide * 0.012);
                    let ring: Vec<usize> = wall_at.iter().copied().filter(|&i| around.d[i] > 0.03 && o.mask.d[i] < 0.1).collect();
                    let (da, mut db) = if ring.is_empty() { (0.0, 0.0) } else { (at(&a, &ring, 50.0) - target.a, at(&b, &ring, 50.0) - target.b) };
                    // a print that leans a little blue as a whole has the sky in its glass: most of the lean comes off. A
                    // lean too strong for a reflection is the colour of the thing itself and stays
                    // Glare lifts every colour, red too: a strong lean on something with plenty of red in it is the sky's, while
                    // real blue paint has almost none
                    let glare = ((at(&plain[0], &here, 50.0) - 0.15) / 0.15).clamp(0.0, 1.0);
                    let own = ((-mb - 15.0) / 15.0).clamp(0.0, 1.0) * (1.0 - glare);
                    db += 0.7 * (1.0 - own) * (mb - db + 2.0).min(0.0);
                    from_lab(&[l.clone(), a.map(|v| v - da), b.map(|v| v - db)])
                }
            }
            };
        // pale pink on a thing that is white as a whole is a stain of mixed light (its own pink part can be enough to
        // keep it from being treated as white). Real pinks and reds are far stronger, wood is more yellow than red
        let done = if white && ((o.care == Care::Own && !o.name.starts_with("floor")) || o.name == "everything else") {
            let [l2, a2, b2] = to_lab(&done);
            let stain = Plane::from_fn(w, h, |x, y| {
                let i = y * w + x;
                let pink = step((a2.d[i] - 4.0) / 4.0) * step((1.5 * a2.d[i] - b2.d[i]) / 4.0) * (1.0 - step((a2.d[i].hypot(b2.d[i]) - 22.0) / 8.0));
                pink * step((l2.d[i] - 50.0) / 10.0) * (1.0 - glass.d[i])
            });
            let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
                let i = y * w + x;
                p.d[i] + stain.d[i] * 0.9 * (t - p.d[i])
            });
            let (na, nb) = (toward(&a2, target.a), toward(&b2, target.b));
            from_lab(&[l2, na, nb])
        } else {
            done
        };
        let held = matches!(o.care, Care::Keep | Care::Screen);
        let mut done = if held { done } else { trim.lay(done) };
        if !held {
            // pixels in the colour of a coloured thing beside them belong to it, whichever mask has spilled onto them
            for y in 0..h {
                for x in 0..w {
                    let (i, gx, gy) = (y * w + x, x + rect.x0, y + rect.y0);
                    let part = coloured
                        .iter()
                        .filter(|(r, _)| gx >= r.x0 && gx < r.x0 + r.w && gy >= r.y0 && gy < r.y0 + r.h)
                        .map(|&(_, [kl, ka, kb])| {
                            let near = 1.0 - step(((a.d[i] - ka).hypot(b.d[i] - kb) - 10.0) / 6.0);
                            near * (1.0 - step(((l.d[i] - kl).abs() - 15.0) / 10.0)) * step((b.d[i] - 10.0) / 6.0)
                        })
                        .fold(0.0, f32::max);
                    if part > 0.0 {
                        for c in 0..3 {
                            done[c].d[i] += part * (plain[c].d[i] - done[c].d[i]);
                        }
                    }
                }
            }
        }
        for &(x, y) in &spots {
            if x < rect.x0 || y < rect.y0 || x >= rect.x0 + w || y >= rect.y0 + h {
                continue;
            }
            let i = (y - rect.y0) * w + x - rect.x0;
            if o.mask.d[i] < 0.05 {
                continue;
            }
            println!(
                "probe {} {x},{y} {}: mask {:.2}, kind {} treated as {}, thing is {} (a {ma:.0} b {mb:.0}); {} -> {}",
                crate::prof::current(),
                o.name,
                o.mask.d[i],
                o.care.name(),
                care.name(),
                if white { "white" } else { "not white" },
                crate::probe::show([l.d[i], a.d[i], b.d[i]]),
                crate::probe::show(crate::probe::lab(&done, i)),
            );
        }
        Some((n, rect, done, o.mask))
    };
    // Objects do not read one another's results, so small ones are cleaned side by side and handed over in order. A
    // batch is as large as `BATCH_SHARE` of the picture at most, which keeps the memory near that of one big object.
    // Threads of their own, not the pool's: they may wait for the card while the pool works for whoever holds it.
    let share: Vec<f32> = objects
        .iter()
        .map(|o| Rect::around(&o.mask, (o.mask.w as f32 * 0.04) as usize + 1).map_or(0.0, |r| (r.w * r.h) as f32 / (o.mask.w * o.mask.h) as f32))
        .collect();
    let mut from = 0;
    while from < objects.len() {
        let (mut to, mut sum) = (from + 1, share[from]);
        while to < objects.len() && to - from < BATCH && sum + share[to] <= BATCH_SHARE {
            sum += share[to];
            to += 1;
        }
        let done: Vec<_> = std::thread::scope(|s| {
            let running: Vec<_> = (from..to).map(|n| {
                let one = &one;
                s.spawn(move || one(n))
            }).collect();
            running.into_iter().map(|r| r.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect()
        });
        for (n, rect, done, mask) in done.into_iter().flatten() {
            each(n, rect, done, mask);
        }
        from = to;
    }
}

/// Sky light on the trim around openings, which the room model files under whatever is next to it. Two cases: the
/// wooden frame of a red-brown door (dim, blue, still a little red) goes back to wood, and white frames and curtain
/// edges beside glass (light, blue, neither red nor green) go to the room's neutral.
struct Trim {
    wood: Plane,
    white: Plane,
    target: (f32, f32),
}

impl Trim {
    fn find(l: &Plane, a: &Plane, b: &Plane, glass: &Plane, objects: &[Object], target: &RoomTarget) -> Trim {
        let (w, h) = (l.w, l.h);
        let mut warm = Plane::new(w, h, 0.0);
        for o in objects.iter().filter(|o| o.name.starts_with("door")) {
            let mask = at_size(&o.mask, w, h);
            let here: Vec<usize> = (0..w * h).filter(|&i| mask.d[i] > 0.6).step_by(3).collect();
            if at(a, &here, 50.0) > 7.0 {
                warm = warm.zip(&mask, f32::max);
            }
        }
        let (by_door, curtain) = (gauss(&warm, w as f32 * 0.008), together(objects, w, h, "curtain"));
        let by_glass = gauss(glass, w as f32 * 0.025);
        let wood = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            step(by_door.d[i] / 0.05) * step((a.d[i] - 3.0) / 6.0) * step((-12.0 - b.d[i]) / 10.0) * step((62.0 - l.d[i]) / 10.0) * (1.0 - curtain.d[i])
        });
        // the glow along a curtain's edge: far lighter than the cloth, and blue however strongly
        let cloth: Vec<usize> = (0..w * h).filter(|&i| curtain.d[i] > 0.6).step_by(3).collect();
        let cloth_light = at(l, &cloth, 50.0);
        let soft = gauss(&curtain, w as f32 * 0.005);
        let rim = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            let edge = step(soft.d[i] / 0.05) * step((0.95 - soft.d[i]) / 0.15);
            let glow = step((l.d[i] - cloth_light - 10.0) / 10.0) * step((-10.0 - b.d[i]) / 10.0) * (1.0 - step((a.d[i].abs() - 12.0) / 5.0));
            if cloth.is_empty() { 0.0 } else { step(by_glass.d[i] / 0.05) * edge * glow * (1.0 - glass.d[i]) }
        });
        let white = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            let light = step((l.d[i] - 46.0) / 10.0) * step(-b.d[i] / 5.0);
            let grey = (1.0 - step((a.d[i].abs() - 6.0) / 5.0)) * (1.0 - step((a.d[i].hypot(b.d[i]) - 38.0) / 10.0));
            // very light and cyan beside glass is a white frame lit by the sky, too green for the test above
            let cyan = step((l.d[i] - 66.0) / 8.0) * step(-b.d[i] / 5.0) * step(-a.d[i] / 5.0) * (1.0 - step((-a.d[i] - 26.0) / 6.0));
            (step(by_glass.d[i] / 0.05) * (light * grey).max(cyan) * (1.0 - glass.d[i])).max(0.85 * rim.d[i])
        });
        Trim { wood, white, target: (target.a, target.b) }
    }

    fn cut(&self, r: Rect) -> Trim {
        Trim { wood: r.cut(&self.wood), white: r.cut(&self.white), target: self.target }
    }

    /// Lay both over one object's corrected picture.
    fn lay(&self, done: Rgb) -> Rgb {
        let [l, a, b] = to_lab(&done);
        let (w, h) = (l.w, l.h);
        let new_a = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            a.d[i] + self.white.d[i] * 0.9 * (self.target.0 - a.d[i])
        });
        let new_b = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            let wooded = b.d[i] + self.wood.d[i] * (0.6 * a.d[i] - b.d[i]).max(0.0);
            wooded + self.white.d[i] * 0.9 * (self.target.1 - wooded).max(0.0)
        });
        from_lab(&[l, new_a, new_b])
    }
}

/// Two outlines can claim the same place (a cupboard's tracing spilling onto a door). Corrections add up, so both
/// would be applied and overshoot. Where the masks sum to more than one, the place is shared out again, going to the
/// object whose own colour it is closest to. Colour is judged on red-green only: sky and lamp light on a thing move
/// its blue-yellow a long way, so that says more about the light than about whose place it is.
pub fn separate(objects: &mut [Object], plain: &Rgb) {
    const LIKE: f32 = 8.0; // colour distance at which a place stops looking like a thing
    let Some(first) = objects.first() else { return };
    let (w, h) = (first.mask.w, first.mask.h);
    let total = objects.iter().fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, |a, b| a + b));
    if total.max() <= 1.0 {
        return;
    }
    let [_, a, _] = to_lab(plain);
    // each thing's colour, from where nothing else claims it
    let colours: Vec<f32> = objects
        .iter()
        .map(|o| {
            let sure: Vec<usize> = (0..w * h).filter(|&i| o.mask.d[i] > 0.6).step_by(3).collect();
            let alone: Vec<usize> = sure.iter().copied().filter(|&i| total.d[i] - o.mask.d[i] < 0.2).collect();
            let from = if alone.is_empty() { &sure } else { &alone };
            at(&a, from, 50.0)
        })
        .collect();
    let mut plain_share = vec![0f32; objects.len()];
    let mut like_share = vec![0f32; objects.len()];
    for i in 0..w * h {
        if total.d[i] <= 1.0 {
            continue;
        }
        for (n, o) in objects.iter().enumerate() {
            let m = o.mask.d[i];
            let da = a.d[i] - colours[n];
            plain_share[n] = m / total.d[i];
            like_share[n] = m * ((-da * da / (2.0 * LIKE * LIKE)).exp() + 1e-6);
        }
        let sum: f32 = like_share.iter().sum();
        // from even sharing at the first sign of overlap to sharing by colour where the overlap is real
        let by_colour = step((total.d[i] - 1.0) / 0.3);
        for (n, o) in objects.iter_mut().enumerate() {
            o.mask.d[i] = plain_share[n] + by_colour * (like_share[n] / sum.max(1e-12) - plain_share[n]);
        }
    }
}

/// Blue left on the finished view through the glass. The bright sky sets the daylight balance of the development
/// and can hide how blue the buildings under it still are, so it is judged again here on the middle tones alone.
/// Both exposures of the view get the same correction, measured on the first; a view that is not blue keeps its colour.
pub fn cool_view(views: [&mut Rgb; 2], glass: &Plane) {
    const FREE: f32 = 6.0; // blue the middle tones of a view may keep
    const SPAN: f32 = 14.0; // from this much more on the correction is at its strongest
    const MOST: f32 = 0.6;
    let [l, _, b] = to_lab(views[0]);
    let middle: Vec<f32> = (0..glass.d.len()).step_by(3).filter(|&i| glass.d[i] > 0.6 && l.d[i] > 25.0 && l.d[i] < 85.0).map(|i| b.d[i]).collect();
    if middle.len() < 64 {
        return;
    }
    let take = MOST * ((-percentile(&middle, 50.0) - FREE) / SPAN).clamp(0.0, 1.0);
    if take <= 0.0 {
        return;
    }
    for view in views {
        let [l, a, b] = to_lab(view);
        let keep = b.map(|v| 1.0 - take * step(-v / 8.0));
        *view = from_lab(&[l, a.zip(&keep, |v, k| v * k), b.zip(&keep, |v, k| v * k)]);
    }
}

/// Small patches of pink or warm light left in the shade on white things. A patch counts when much of what is
/// around it is white and it is only mildly coloured: things with a colour of their own are stronger than that, or
/// are not among the kinds that are white by nature.
pub fn clear_stains(picture: &mut Rgb, glass: &Plane, objects: &[Object], target: &RoomTarget) {
    const PALE: [&str; 9] = ["wall", "ceiling", "bed", "pillow", "towel", "bathroom fitting", "cupboard", "furniture", "everything else"];
    let (w, h) = (picture[0].w, picture[0].h);
    let among = objects.iter().filter(|o| PALE.iter().any(|k| o.name.starts_with(k))).fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&at_size(&o.mask, w, h), |a, b| (a + b).min(1.0)));
    let cosy = if crate::review::room(objects) == "bathroom" { Plane::new(w, h, 0.0) } else { kitchen(objects, w, h) };
    let [l, a, b] = to_lab(picture);
    // a thing strongly coloured as a whole (a chair in a colour of its own) has no stains, only its colour
    let mut among = among;
    for o in objects {
        let mask = at_size(&o.mask, w, h);
        let here: Vec<usize> = (0..w * h).filter(|&i| mask.d[i] > 0.6).step_by(3).collect();
        if at(&a, &here, 50.0).hypot(at(&b, &here, 50.0)) > WHITE_CHROMA {
            among = among.zip(&mask, |v, m| v * (1.0 - m));
        }
    }
    let white = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        (l.d[i] > 40.0 && a.d[i].hypot(b.d[i]) < 6.0) as u8 as f32
    });
    let around = box_mean(&white, (w / 25).max(3));
    // and a place among strong colour is part of a coloured thing (the paler threads of a fabric), not a stain
    let strong = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        (a.d[i].hypot(b.d[i]) > 30.0) as u8 as f32
    });
    let strong = box_mean(&strong, (w / 90).max(2));
    let stain = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let chroma = a.d[i].hypot(b.d[i]);
        // pink and orange have red in them; yellow alone is lamp mood in a kitchen and is left there
        let pink = step((a.d[i] - 3.0) / 3.0) * step((b.d[i] + 4.0) / 4.0);
        let yellow = step((b.d[i] - 9.0) / 5.0) * step((a.d[i] + 8.0) / 4.0) * (1.0 - KEPT_WARMTH * cosy.d[i]);
        pink.max(yellow) * (1.0 - step((chroma - 30.0) / 8.0)) * step((l.d[i] - 38.0) / 10.0) * step((around.d[i] - 0.15) / 0.2) * among.d[i] * (1.0 - glass.d[i]) * (1.0 - step((strong.d[i] - 0.2) / 0.2))
    });
    // lamp light is strongest beside its pale middle, too strong there for the rule above, which would leave a ring
    // round a neutral oval. On paint it is followed outwards for as long as the colour changes gently
    let paint = objects.iter().filter(|o| o.name.starts_with("wall") || o.name.starts_with("ceiling")).fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&at_size(&o.mask, w, h), f32::max));
    let glow = follow_glow([&l, &a, &b], &stain, &paint.zip(&among, f32::min));
    let stain = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        stain.d[i].max(glow.d[i] * (1.0 - KEPT_WARMTH * cosy.d[i]) * (1.0 - glass.d[i]))
    });
    let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        p.d[i] + 0.85 * stain.d[i] * (t - p.d[i])
    });
    let new = from_lab(&[l.clone(), toward(&a, target.a), toward(&b, target.b)]);
    // only the stains are written, so that everything else stays bit for bit
    for c in 0..3 {
        for i in 0..w * h {
            if stain.d[i] > 0.004 {
                picture[c].d[i] = new[c].d[i];
            }
        }
    }
}

/// The yellow that carries on from a cleaned patch of paint without a step: from where `stain` is, through `paint`,
/// as long as neighbours differ little. Anything with a colour of its own begins at an edge, which stops it.
fn follow_glow(lab: [&Plane; 3], stain: &Plane, paint: &Plane) -> Plane {
    const STEP: f32 = 3.0; // the largest change between neighbours, on the small copy
    let (w, h) = (stain.w, stain.h);
    let (sw, sh) = (540.min(w), (h * 540.min(w) / w).max(1));
    let small = |p: &Plane| crate::img::resize_linear(p, sw, sh);
    let [l, a, b] = lab.map(|p| box_mean(&small(p), 1));
    let (seed, paint) = (small(stain), small(paint));
    let yellow = |i: usize| b.d[i] > 9.0 && a.d[i] > -8.0 && a.d[i] < 14.0 && a.d[i].hypot(b.d[i]) < 70.0 && l.d[i] > 38.0 && paint.d[i] > 0.5;
    let mut reached = vec![0.0f32; sw * sh];
    let mut next: Vec<usize> = (0..sw * sh).filter(|&i| seed.d[i] > 0.5 && paint.d[i] > 0.5).collect();
    next.iter().for_each(|&i| reached[i] = 1.0);
    while let Some(i) = next.pop() {
        let (x, y) = (i % sw, i / sw);
        for j in [(x > 0).then(|| i - 1), (x + 1 < sw).then(|| i + 1), (y > 0).then(|| i - sw), (y + 1 < sh).then(|| i + sw)].into_iter().flatten() {
            let change = ((l.d[i] - l.d[j]).powi(2) + (a.d[i] - a.d[j]).powi(2) + (b.d[i] - b.d[j]).powi(2)).sqrt();
            if reached[j] == 0.0 && yellow(j) && change < STEP {
                reached[j] = 1.0;
                next.push(j);
            }
        }
    }
    crate::img::resize_linear(&box_mean(&Plane::from_vec(sw, sh, reached), 2), w, h)
}

/// Colour spilt from something strongly blue onto what is beside it, which the object masks cannot tell apart:
/// cyan from the sky on and around window frames, and blue lying on lighter things that a blue curtain's mask reaches.
pub fn clear_spill(picture: &mut Rgb, glass: &Plane, objects: &[Object], target: &RoomTarget) {
    let (w, h) = (picture[0].w, picture[0].h);
    let [l, a, b] = to_lab(picture);
    let mut weight = Plane::new(w, h, 0.0);
    // a window's frame is white, so cyan on it and just around it is the sky's
    let windows = together(objects, w, h, "window");
    let near = box_mean(&windows, (w / 60).max(3));
    weight = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let cyan = step((-a.d[i] - 6.0) / 8.0) * step((-b.d[i] - 2.0) / 6.0) * step((l.d[i] - 52.0) / 10.0);
        weight.d[i].max(cyan * step((near.d[i] - 0.04) / 0.08))
    });
    // what is much lighter than the blue curtains' own cloth is not that cloth, however blue. The curtains are judged
    // together: a sliver of one has too little cloth of its own to compare with
    let curtains = together(objects, w, h, "curtain");
    let core: Vec<usize> = (0..w * h).filter(|&i| curtains.d[i] > 0.9).step_by(3).collect();
    if core.len() >= 200 && at(&b, &core, 50.0) < -15.0 {
        let lightest = at(&l, &core, 90.0).max(at(&l, &core, 50.0) + 14.0);
        let around = box_mean(&curtains, (w / 50).max(3));
        // a bright fold is as deeply blue as the rest of the cloth; what spills onto other things is paler
        let deep = -at(&b, &core, 50.0);
        weight = Plane::from_fn(w, h, |x, y| {
            let i = y * w + x;
            let spilt = step((l.d[i] - lightest - 2.0) / 6.0) * step((-b.d[i] - 8.0) / 6.0) * step((10.0 - a.d[i].abs()) / 4.0);
            let fold = curtains.d[i] * step((-b.d[i] - 0.9 * deep) / 8.0);
            weight.d[i].max(spilt * (1.0 - fold) * step((around.d[i] - 0.02) / 0.08))
        });
    }
    // gloss paint on a wooden frame shows the sky: a small blue patch hemmed in by brown wood. Curtains, cloth and
    // pictures have blue of their own, and a blue surface that is large is not a reflection
    let share = |of: &(dyn Fn(usize) -> bool + Sync), r: usize| box_mean(&Plane::from_vec(w, h, (0..w * h).map(|i| of(i) as u8 as f32).collect()), r.max(2));
    let own = ["curtain", "bed", "pillow", "cushion", "towel", "sofa", "rug", "picture", "painting", "poster", "screen", "television", "flower", "plant", "bottle", "box"];
    // the three neighbourhoods and the things with colour of their own are independent, so they are worked out at once
    let ((wood, blue), (cloth, theirs)) = rayon::join(
        || rayon::join(
            || share(&|i| a.d[i] > 6.0 && b.d[i] > 8.0 && l.d[i] > 15.0 && l.d[i] < 65.0, w / 60),
            || share(&|i| b.d[i] < -20.0, w / 25),
        ),
        // the lit end of a blue cloth the model did not name: deep blue of the same cloth is right beside it
        || rayon::join(
            || share(&|i| b.d[i] < -30.0 && l.d[i] < 45.0, w / 50),
            // joined at the masks' own size and enlarged once
            || {
                let mut all: Option<Plane> = None;
                for o in objects.iter().filter(|o| own.iter().any(|k| o.name.starts_with(k))) {
                    all = Some(all.map_or_else(|| o.mask.clone(), |m| m.zip(&o.mask, f32::max)));
                }
                all.map_or_else(|| Plane::new(w, h, 0.0), |m| at_size(&m, w, h))
            },
        ),
    );
    weight = Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        let sheen = step((-b.d[i] - 3.0) / 8.0) * step((14.0 - a.d[i].abs()) / 4.0) * step((l.d[i] - 52.0) / 10.0);
        weight.d[i].max(sheen * step((wood.d[i] - 0.04) / 0.05) * step((0.35 - blue.d[i]) / 0.1) * (1.0 - step((cloth.d[i] - 0.04) / 0.05)) * (1.0 - theirs.d[i]))
    });
    let toward = |p: &Plane, t: f32| Plane::from_fn(w, h, |x, y| {
        let i = y * w + x;
        p.d[i] + weight.d[i] * (1.0 - glass.d[i]) * 0.85 * (t - p.d[i])
    });
    let cleared = from_lab(&[l.clone(), toward(&a, target.a), toward(&b, target.b)]);
    // only the spill is written, so that everything else stays exactly as it was
    for (p, c) in picture.iter_mut().zip(&cleared) {
        for i in (0..w * h).filter(|&i| weight.d[i] > 0.01) {
            p.d[i] = c.d[i];
        }
    }
}

/// Add one object's correction to the picture through its mask.
pub fn compose(out: &mut Rgb, plain: &Rgb, rect: Rect, done: &Rgb, mask: &Plane) {
    let width = plain[0].w;
    for c in 0..3 {
        for y in 0..rect.h {
            let row = (rect.y0 + y) * width + rect.x0;
            for x in 0..rect.w {
                let i = y * rect.w + x;
                out[c].d[row + x] += mask.d[i] * (done[c].d[i] - plain[c].d[row + x]);
            }
        }
    }
}

/// Put hand-painted masks in place of the automatic ones. A name no object has becomes a new object of the kind the
/// name starts with. What is painted is taken away from every other object, so no place is corrected twice.
pub fn repaint(objects: &mut Vec<Object>, painted: &[(String, Plane)]) {
    let mine: Vec<&(String, Plane)> = painted.iter().filter(|p| ![crate::retouch::WINDOWS, crate::retouch::BALCONY, crate::camera::LAYER, crate::fringe::LAYER].contains(&p.0.as_str())).collect();
    let Some(first) = mine.first() else { return };
    let claimed = mine.iter().fold(Plane::new(first.1.w, first.1.h, 0.0), |acc, p| acc.zip(&p.1, f32::max));
    for o in objects.iter_mut().filter(|o| !mine.iter().any(|p| p.0 == o.name)) {
        o.mask = o.mask.zip(&claimed, |m, c| m * (1.0 - c));
    }
    for (name, mask) in mine {
        match objects.iter_mut().find(|o| &o.name == name) {
            Some(o) => o.mask = mask.clone(),
            None => {
                let care = KINDS.iter().find(|k| name.starts_with(k.0)).map_or(Care::Rest, |k| k.2);
                objects.push(Object { name: name.clone(), care, mask: mask.clone() });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gpu_follows_colour_like_the_cpu() {
        let gpu = crate::gpu::init().unwrap();
        // wider than one tile can hold, so the joins are checked too
        for (w, h, r) in [(901, 517, 7), (3001, 1203, 25)] {
            let guide: Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, y| if (x / 97 + y / 61 + c) % 3 == 0 { 0.8 } else { 0.2 + ((x * 7 + y * 13 + c) % 29) as f32 / 200.0 }));
            let p = Plane::from_fn(w, h, |x, y| ((x / 131 + y / 89) % 2) as f32);
            let cpu = follow_colour_cpu(&guide, &p, r, 4e-4);
            let card = gpu.guided([&guide[0].d, &guide[1].d, &guide[2].d], &p.d, w, h, r, 4e-4).unwrap();
            let worst = cpu.d.iter().zip(&card).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 0.01, "{w}x{h}: differs by {worst}");
        }
    }

    #[test]
    fn a_blue_painting_stays_blue_and_keeps_no_rim() {
        let (w, h) = (600, 400);
        // a strongly blue block on a white wall, its edge between two pixels of the draft-sized mask
        let plain: Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, _| if x < 397 { [0.02, 0.36, 0.70][c] } else { 0.82 }));
        let small = crate::img::resize_area(&Plane::from_fn(w, h, |x, _| (x < 397) as u8 as f32), w / 5, h / 5);
        let objects = [Object { name: "picture 1".into(), care: Care::Picture, mask: small }];
        let mut out = plain.clone();
        let room = RoomTarget { a: 0.0, b: 0.0, l: None };
        correct(&plain, &plain, &Plane::new(w, h, 0.0), &objects, &room, |_, rect, done, mask| compose(&mut out, &plain, rect, &done, &mask));
        for x in [100, 390, 394, 396, 398, 402] {
            for c in 0..3 {
                let i = 200 * w + x;
                assert!((out[c].d[i] - plain[c].d[i]).abs() < 0.05, "x {x} channel {c}: {} became {}", plain[c].d[i], out[c].d[i]);
            }
        }
    }

    /// Strong sky light lying on a white wall goes; a dark blue fold the wall's mask took in stays.
    #[test]
    fn sky_light_leaves_white_tile_but_not_blue_cloth() {
        let (w, h) = (600, 400);
        let colour = |x: usize| if x < 100 { [0.45, 0.58, 0.82] } else if x > 540 { [0.03, 0.16, 0.45] } else { [0.8, 0.8, 0.8] };
        let plain: Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, _| colour(x)[c]));
        let objects = [Object { name: "wall 1".into(), care: Care::White, mask: Plane::new(w, h, 1.0) }];
        let mut out = plain.clone();
        let room = RoomTarget { a: 0.0, b: 0.0, l: None };
        correct(&plain, &plain, &Plane::new(w, h, 0.0), &objects, &room, |_, rect, done, mask| compose(&mut out, &plain, rect, &done, &mask));
        let tint = |x: usize| out[2].d[200 * w + x] - out[0].d[200 * w + x];
        assert!(tint(50) < 0.1, "sky light stayed on the white: {}", tint(50));
        assert!(tint(570) > 0.35, "the blue cloth was bleached: {}", tint(570));
    }

    /// A tinted wall beside a door: the same masks, small or full size, must give the same picture.
    #[test]
    fn drafts_and_full_runs_clean_alike() {
        let (w, h) = (600, 400);
        let plain: Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, _| if x < 400 { [0.78, 0.80, 0.90][c] } else { [0.45, 0.25, 0.15][c] }));
        let left = |w: usize, h: usize| Plane::from_fn(w, h, |x, _| (x * 3 < w * 2) as u8 as f32);
        let room = RoomTarget { a: 0.0, b: 0.15, l: None };
        let run = |mask: Plane| {
            let objects = [Object { name: "wall 1".into(), care: Care::White, mask }];
            let mut out = plain.clone();
            correct(&plain, &plain, &Plane::new(w, h, 0.0), &objects, &room, |_, rect, done, mask| compose(&mut out, &plain, rect, &done, &mask));
            out
        };
        let (full, small) = (run(left(w, h)), run(left(w / 3, h / 3)));
        let at = |p: &Rgb, x: usize| [p[0].d[200 * w + x], p[1].d[200 * w + x], p[2].d[200 * w + x]];
        assert!(at(&full, 100)[2] - at(&full, 100)[0] < 0.06, "the blue tint stayed: {:?}", at(&full, 100));
        assert_eq!(at(&full, 500), at(&plain, 500), "outside every mask something changed");
        for x in [100, 300, 500] {
            for c in 0..3 {
                assert!((at(&full, x)[c] - at(&small, x)[c]).abs() < 0.02, "sizes differ at {x}: {:?} {:?}", at(&full, x), at(&small, x));
            }
        }
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn a_place_two_things_claim_goes_to_the_one_it_looks_like() {
        // left half red, right half blue; the second thing's outline spills over a strip of the first
        let (w, h) = (60, 10);
        let channel = |left: f32, right: f32| Plane::from_fn(w, h, |x, _| if x < 30 { left } else { right });
        let plain = [channel(0.7, 0.2), channel(0.2, 0.3), channel(0.2, 0.7)];
        let thing = |name: &str, from: usize, to: usize| Object { name: name.into(), care: Care::Own, mask: Plane::from_fn(w, h, |x, _| (x >= from && x < to) as u8 as f32) };
        let mut objects = vec![thing("door 1", 0, 30), thing("cupboard 1", 20, 60)];
        separate(&mut objects, &plain);
        assert!(objects[0].mask.d[25] > 0.99 && objects[1].mask.d[25] < 0.01);
        for i in 0..w * h {
            assert!(objects[0].mask.d[i] + objects[1].mask.d[i] <= 1.001);
        }
    }
}

/// Smallest value within `r` pixels, rows then columns.
fn spread_min(p: &Plane, r: usize) -> Plane {
    let across = Plane::from_fn(p.w, p.h, |x, y| (x.saturating_sub(r)..(x + r + 1).min(p.w)).fold(f32::MAX, |v, i| v.min(p.d[y * p.w + i])));
    Plane::from_fn(p.w, p.h, |x, y| (y.saturating_sub(r)..(y + r + 1).min(p.h)).fold(f32::MAX, |v, j| v.min(across.d[j * p.w + x])))
}

/// Largest value within `r` pixels.
fn spread_max(p: &Plane, r: usize) -> Plane {
    let across = Plane::from_fn(p.w, p.h, |x, y| (x.saturating_sub(r)..(x + r + 1).min(p.w)).fold(f32::MIN, |v, i| v.max(p.d[y * p.w + i])));
    Plane::from_fn(p.w, p.h, |x, y| (y.saturating_sub(r)..(y + r + 1).min(p.h)).fold(f32::MIN, |v, j| v.max(across.d[j * p.w + x])))
}

#[cfg(test)]
mod spill_tests {
    use super::*;

    /// How far from grey the picture is at column `x` after one object covering it all is cleaned.
    fn cleaned(name: &str, care: Care, colours: [[f32; 3]; 2]) -> [f32; 2] {
        let (w, h) = (600, 400);
        let plain: Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, _| if x < 400 { colours[0][c] } else { colours[1][c] }));
        let objects = [Object { name: name.into(), care, mask: Plane::new(w, h, 1.0) }];
        let mut out = plain.clone();
        let room = RoomTarget { a: 0.0, b: 0.0, l: None };
        correct(&plain, &plain, &Plane::new(w, h, 0.0), &objects, &room, |_, rect, done, mask| compose(&mut out, &plain, rect, &done, &mask));
        [100, 500].map(|x| (out[0].d[200 * w + x] - out[2].d[200 * w + x]).abs())
    }

    #[test]
    fn lamp_yellow_leaves_a_dim_wall_but_wood_stays() {
        // patches on a mostly white wall
        let white = [0.8, 0.8, 0.8];
        let [_, yellow] = cleaned("wall 1", Care::White, [white, [0.55, 0.52, 0.30]]);
        assert!(yellow < 0.1, "lamp yellow stayed on the wall: {yellow}");
        let [_, wood] = cleaned("wall 1", Care::White, [white, [0.50, 0.28, 0.10]]);
        assert!(wood > 0.25, "the wood was greyed: {wood}");
        let [spill, _] = cleaned("everything else", Care::Rest, [[0.55, 0.52, 0.30], [0.8, 0.8, 0.8]]);
        assert!(spill < 0.1, "yellow stayed: {spill}");
    }

    #[test]
    fn sky_leaves_black_stone_and_warm_stone_stays() {
        let [blue, warm] = cleaned("counter 1", Care::Stone, [[0.12, 0.17, 0.33], [0.55, 0.42, 0.33]]);
        assert!(blue < 0.08, "blue stayed: {blue}");
        assert!(warm > 0.18, "the stone lost its colour: {warm}");
    }

    #[test]
    fn the_room_beyond_a_door_loses_its_olive_cast() {
        let [door, beyond] = cleaned("door 1", Care::Own, [[0.45, 0.22, 0.10], [0.42, 0.46, 0.22]]);
        assert!(door > 0.25, "the door lost its colour: {door}");
        assert!(beyond < 0.08, "the olive stayed: {beyond}");
    }

    #[test]
    fn sky_in_gloss_wood_goes_and_a_blue_wall_stays() {
        let (wood, blue) = ([0.36f32, 0.2, 0.1], [0.3f32, 0.62, 0.95]);
        let room = RoomTarget { a: 0.0, b: 0.0, l: None };
        let cleared = |patch: usize| {
            let mut picture: Rgb = std::array::from_fn(|c| Plane::from_fn(400, 300, |x, y| if x.abs_diff(200) < patch && y.abs_diff(150) < patch { blue[c] } else { wood[c] }));
            clear_spill(&mut picture, &Plane::new(400, 300, 0.0), &[], &room);
            to_lab(&picture)[2].d[150 * 400 + 200]
        };
        assert!(cleared(6) > -10.0, "the reflection stayed blue");
        assert!(cleared(60) < -25.0, "a blue surface lost its colour");
    }
}

#[cfg(test)]
mod glow_tests {
    use super::*;

    #[test]
    fn a_lamp_glow_is_followed_and_a_yellow_thing_is_not() {
        let (w, h) = (300, 100);
        // yellow that deepens gently away from a cleaned spot, then a sharp-edged yellow thing
        let l = Plane::new(w, h, 70.0);
        let a = Plane::new(w, h, 0.0);
        let b = Plane::from_fn(w, h, |x, _| match x {
            0..150 => 12.0 + x as f32 * 0.3,
            150..200 => 0.0,
            _ => 55.0,
        });
        let seed = Plane::from_fn(w, h, |x, _| (x < 20) as u8 as f32);
        let got = follow_glow([&l, &a, &b], &seed, &Plane::new(w, h, 1.0));
        assert!(got.d[50 * w + 130] > 0.9, "glow left");
        assert!(got.d[50 * w + 250] < 0.01, "thing taken");
    }
}

#[cfg(test)]
mod fragment_tests {
    use super::*;

    #[test]
    fn a_weak_patch_of_pillow_inside_bedding_joins_it() {
        let (w, h) = (200, 200);
        let square = |x0: usize, x1: usize, v: f32| Plane::from_fn(w, h, |x, y| if (x0..x1).contains(&x) && (x0..x1).contains(&y) { v } else { 0.0 });
        let hole = square(90, 100, 1.0);
        let bed = square(40, 160, 0.8).zip(&hole, |b, o| b * (1.0 - 0.5 * o));
        let mut objects = vec![
            Object { name: "bed 1".into(), care: Care::White, mask: bed },
            Object { name: "pillow 1".into(), care: Care::White, mask: square(90, 100, 0.5) },
            Object { name: "pillow 2".into(), care: Care::White, mask: square(170, 185, 0.9) },
        ];
        join_fragments(&mut objects);
        assert_eq!(objects.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), ["bed 1", "pillow 2"]);
        assert!(objects[0].mask.d[95 * w + 95] > 0.85);
    }
}
