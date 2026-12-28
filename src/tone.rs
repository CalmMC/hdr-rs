//! Wall-based white balance, window mask, halo-free room tone map, window view layer and lamp layer.
//! Faithful port of the Python stage B/C.

use crate::color::{encode, lum, lum_plane};
use crate::img::*;
use crate::settings::Settings;
use rayon::prelude::*;

const MASK_SNAP: f32 = 0.05;
const BASE_UP_EPS: f32 = 0.08;
const PANE_FRAC: f32 = 0.01; // narrowest glass (fraction of width) shown with the view exposure
const EROSION_FRAC: f32 = 0.0020;
const OPENING_Z: f32 = 0.9;
const SEED_STOPS: (f32, f32) = (1.7, 3.0); // range for the brightness that starts a window, in stops over the wall
const VIEW_LIT: f32 = 2.0; // times the wall tone: brighter than this is taken to be outdoors in the window layer
const GROW_MIN: f32 = 1.6;
const VIEW_COMPRESS: f32 = 0.55;
const VIEW_SHADOWS: f32 = 0.30;
const VIEW_DETAIL: f32 = 1.15;
const NEAR_LIFT: f32 = 0.2; // share of its own exposure the balcony gets: all of it turns a black railing pale
const LAMP_MIN_STOPS: f32 = 1.8;
const LAMP_UPPER: f32 = 0.6;
const LAMP_MAX_AREA: f32 = 0.012;
const LAMP_STRENGTH: f32 = 0.85;
const GLINT_SATURATION: f32 = 0.18; // below this a bright spot counts as a colourless reflection

fn scaled(hdr: &Rgb, g: [f32; 3]) -> Rgb {
    std::array::from_fn(|c| hdr[c].map(|v| v * g[c]))
}

/// Room white balance from neutral walls and the exposure gain that puts them at the target brightness.
pub fn wb_measure(hdr: &Rgb, wall_srgb: f32) -> (f32, [f32; 3], f32) {
    let small: Rgb = std::array::from_fn(|c| scale_area(&hdr[c], 0.25));
    let sl = lum_plane(&small);
    let (lo, hi) = (percentile(&sl.d, 55.0), percentile(&sl.d, 92.0));
    let n = sl.d.len();
    let sat: Vec<f32> = (0..n)
        .map(|i| {
            let (r, g, b) = (small[0].d[i], small[1].d[i], small[2].d[i]);
            let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
            (mx - mn) / mx.max(1e-6)
        })
        .collect();
    let band: Vec<bool> = sl.d.iter().map(|&v| v >= lo && v <= hi).collect();
    let in_band: Vec<f32> = (0..n).filter(|&i| band[i]).map(|i| sat[i]).collect();
    let limit = percentile(&in_band, 25.0);
    let sel: Vec<usize> = (0..n).filter(|&i| band[i] && sat[i] < limit).collect();
    let reference: [f32; 3] = std::array::from_fn(|c| median(&sel.iter().map(|&i| small[c].d[i]).collect::<Vec<_>>()));
    let gains: [f32; 3] = std::array::from_fn(|c| (reference[1] / reference[c].max(1e-6)).clamp(0.5, 3.0));
    let wall_lin = median(&sel.iter().map(|&i| lum(small[0].d[i] * gains[0], small[1].d[i] * gains[1], small[2].d[i] * gains[2])).collect::<Vec<_>>());
    let tgt = crate::color::decode(wall_srgb);
    (tgt, gains, tgt / wall_lin.max(1e-6))
}

/// Grow from `seed` through `cond`, stepping at most two pixels (repeated 5x5 dilation).
fn hysteresis(seed: &[bool], cond: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut cur: Vec<bool> = seed.iter().zip(cond).map(|(&s, &c)| s && c).collect();
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| cur[i]).collect();
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for ny in y.saturating_sub(2)..(y + 3).min(h) {
            for nx in x.saturating_sub(2)..(x + 3).min(w) {
                let j = ny * w + nx;
                if cond[j] && !cur[j] {
                    cur[j] = true;
                    stack.push(j);
                }
            }
        }
    }
    cur
}

fn flags(p: &[bool], w: usize, h: usize) -> Plane {
    Plane::from_vec(w, h, p.iter().map(|&b| b as u8 as f32).collect())
}

/// Grow each bright window region down/sideways over the rest of its glass, then close gaps and fill holes.
fn whole_opening(region: &[bool], z: &Plane, floor: f32) -> Vec<bool> {
    let (w, h) = (z.w, z.h);
    let (_, st) = components(&flags(region, w, h));
    if st.len() <= 1 {
        return region.to_vec();
    }
    let mut allow = vec![false; w * h];
    let pad = ((0.012 * w as f32) as usize).max(2);
    for s in &st[1..] {
        for y in s.y.saturating_sub(pad / 2)..h.min(s.y + (2.5 * s.h as f32) as usize) {
            for x in s.x.saturating_sub(pad)..w.min(s.x + s.w + pad) {
                allow[y * w + x] = true;
            }
        }
    }
    let cond: Vec<bool> = z.d.iter().zip(&allow).map(|(&z, &a)| z > floor && a).collect();
    let grown = hysteresis(region, &cond, w, h);
    let k = ((0.008 * w as f32) as usize).max(3) | 1;
    let g = fill_holes(&close(&flags(&grown, w, h), &Elem::rect(k, 2 * k + 1)));
    g.d.iter().map(|&v| v > 0.5).collect()
}

/// 1 where the darkest frame clipped. Such pixels pile up at the very top of the merged range.
fn blown_out(l: &Plane) -> Plane {
    let top = l.d.iter().copied().fold(0.0, f32::max);
    let piled = l.d.iter().filter(|&&v| v > 0.97 * top).count();
    if (piled as f32) < 0.002 * l.d.len() as f32 {
        return Plane::new(l.w, l.h, 0.0);
    }
    gauss(&l.map(|v| ((v / top - 0.88) / 0.09).clamp(0.0, 1.0)), 1.5)
}

fn window_mask(room_l: &Plane, tgt: f32) -> Plane {
    let k = crate::img::size_factor(room_l.w, room_l.h);
    let _t = crate::prof::span("stage window mask");
    let (fw, fh) = (room_l.w, room_l.h);
    let refl = tgt.log2();
    let z = room_l.map(|l| l.max(1e-5).log2() - refl);
    let zs = scale_area(&z, 0.25);
    let (w, h) = (zs.w, zs.h);
    // A short bracket clips the view at a lower level than a long one, so "much brighter than the wall" is judged
    // against the headroom this bracket actually has. Never so low that plain walls (0) could qualify.
    let headroom = zs.d.iter().copied().fold(0.0, f32::max);
    let start = (0.6 * headroom).clamp(SEED_STOPS.0, SEED_STOPS.1);
    // With little headroom the lit room comes close to the glass, so growth has to stop earlier.
    let grow = (start - 1.0).max(GROW_MIN);
    let opening = OPENING_Z + (GROW_MIN - OPENING_Z) * ((SEED_STOPS.1 - start) / 0.8).clamp(0.0, 1.0);
    let seeds = zs.map(|v| (v > start) as u8 as f32);
    let (lab, st) = components(&seeds);
    let big: Vec<bool> = st.iter().enumerate().map(|(i, s)| i > 0 && s.area as f32 > 0.003 * (w * h) as f32 && s.cy < 0.62 * h as f32).collect();
    let seed: Vec<bool> = lab.iter().map(|&l| big[l as usize]).collect();
    if !seed.iter().any(|&b| b) {
        return Plane::new(fw, fh, 0.0);
    }
    let cond: Vec<bool> = zs.d.iter().map(|&v| v > grow).collect();
    let core = hysteresis(&seed, &cond, w, h);
    let region = whole_opening(&core, &gauss(&zs, 0.8 * k), opening);
    // the lower threshold applies only to the lower part of each window (balcony)
    let mut low = Plane::new(w, h, 0.0);
    let (_, stc) = components(&flags(&core, w, h));
    for s in stc.iter().skip(1) {
        for y in (s.y + (0.6 * s.h as f32) as usize)..h.min(s.y + (2.5 * s.h as f32) as usize) {
            for x in s.x.saturating_sub((4.0 * k).round() as usize)..w.min(s.x + s.w + (4.0 * k).round() as usize) {
                low.d[y * w + x] = 1.0;
            }
        }
    }
    let low = resize_linear(&gauss(&low, 3.0 * k), fw, fh);
    let k_in = ((0.006 * w as f32) as usize).max(crate::img::odd(3, k)) | 1;
    let inner = resize_linear(&erode(&flags(&region, w, h), &Elem::ellipse(k_in)), fw, fh);
    let zsoft = gauss(&z, 2.0 * k);
    let inside = inner.zip(&low, |a, b| a * b).zip(&zsoft, |a, z| a * ((0.3 - z) / 0.5).clamp(0.0, 1.0));
    let z_min = low.map(|l| grow - (grow - opening) * l);
    let closed = close(&flags(&region, w, h), &Elem::rect(crate::img::odd(5, k), crate::img::odd(5, k)));
    let rf = gauss(&resize_linear(&closed, fw, fh), 2.0 * k);
    let zf = gauss(&z, 1.0 * k);
    let lum_gate = zf.zip(&z_min, |z, m| {
        let g = ((z - m) / 0.8).clamp(0.0, 1.0);
        g * g * (3.0 - 2.0 * g)
    });
    let mut m = rf.zip(&lum_gate, |r, g| (r * 1.5).clamp(0.0, 1.0) * g).zip(&inside, f32::max);
    // pull in from the glass edge so frame pixels stay with the room
    let e = ((fw as f32 * EROSION_FRAC).round() as usize | 1).max(crate::img::odd(5, k));
    m = erode(&m, &Elem::ellipse(e));
    m = gauss(&m, (fw as f32 * 0.0005).max(1.5 * k));
    let g = room_l.map(|l| l.max(1e-5).log2().min(refl + 6.0));
    let mut snapped = guided_up(&g, &m, ((fw as f32 * 0.0012) as usize).max((4.0 * k).round().max(1.0) as usize), MASK_SNAP);
    snapped.apply(|v| v.clamp(0.0, 1.0));
    // the snap filter must not spill the view exposure onto the frame
    let limit = zf.zip(&z_min, |z, m| ((z - (m - 0.1)) / 0.7).clamp(0.0, 1.0)).zip(&inside, f32::max);
    decisive(&snapped.zip(&limit, f32::min))
}

/// A half-weighted sliver of glass mixes the view and room exposures into a dark smear. Only parts of the mask that
/// are solid and wide enough to be a pane (with their edges) are kept; thinner ones stay at the room exposure.
fn decisive(m: &Plane) -> Plane {
    let k = crate::img::size_factor(m.w, m.h);
    let small = scale_area(m, 0.25);
    let solid = small.map(|v| (v > 0.6) as u8 as f32);
    let e = Elem::ellipse(((small.w as f32 * PANE_FRAC) as usize).max(crate::img::odd(3, k)) | 1);
    let panes = dilate(&dilate(&erode(&solid, &e), &e), &Elem::ellipse(crate::img::odd(5, k)));
    m.zip(&resize_linear(&gauss(&panes, 1.5 * k), m.w, m.h), |v, k| v * k.clamp(0.0, 1.0))
}

/// Light fixtures re-exposed from the linear HDR so crystals and bulbs keep their detail.
fn lamp_layer(room_s: &mut Rgb, hdr: &Rgb, gains: [f32; 3], k: f32, tgt: f32, win: &Plane, mode: &str) {
    let _t = crate::prof::span("stage lamp layer");
    if mode == "off" {
        return;
    }
    let (fw, fh) = (win.w, win.h);
    let g: [f32; 3] = std::array::from_fn(|c| gains[c] * k);
    let z = Plane::from_vec(
        fw,
        fh,
        (0..fw * fh).into_par_iter().map(|i| (lum(hdr[0].d[i] * g[0], hdr[1].d[i] * g[1], hdr[2].d[i] * g[2]).max(1e-5) / tgt).log2()).collect(),
    );
    let s = 1500.0 / fw as f64;
    let zs = scale_area(&z, s);
    let (w, h) = (zs.w, zs.h);
    let ws = resize_area(win, w, h);
    let core = zs.zip(&ws, |z, wv| (z > LAMP_MIN_STOPS && wv < 0.05) as u8 as f32);
    let core = close(&core, &Elem::ellipse(7));
    let (lab, st) = components(&core);
    let ok: Vec<bool> = st
        .iter()
        .enumerate()
        .map(|(i, s)| {
            i > 0
                && s.area >= 6
                && (s.area as f32) < LAMP_MAX_AREA * (w * h) as f32
                && s.cy < LAMP_UPPER * h as f32
                && (s.w.max(s.h) as f32) < 3.5 * s.w.min(s.h).max(1) as f32
                && s.area as f32 > 0.25 * (s.w * s.h) as f32
        })
        .collect();
    let keep = Plane::from_vec(w, h, lab.iter().map(|&l| ok[l as usize] as u8 as f32).collect());
    if !keep.d.iter().any(|&v| v > 0.5) {
        return;
    }
    let base: [f32; 3] = if mode == "original" { [k; 3] } else { g };
    let (lab, st) = components(&dilate(&keep, &Elem::ellipse(11)));
    let soft = gauss(&resize_linear(&dilate(&keep, &Elem::rect(5, 5)), fw, fh), fw as f32 * 0.0015);
    for (id, s) in st.iter().enumerate().skip(1) {
        let (x0, x1) = (s.x * fw / w, ((s.x + s.w) * fw / w + 1).min(fw));
        let (y0, y1) = (s.y * fh / h, ((s.y + s.h) * fh / h + 1).min(fh));
        let here = |x: usize, y: usize| lab[(y * h / fh) * w + x * w / fw] == id as u32;
        let mut lums = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                if here(x, y) {
                    let i = y * fw + x;
                    lums.push(lum(hdr[0].d[i] * base[0], hdr[1].d[i] * base[1], hdr[2].d[i] * base[2]));
                }
            }
        }
        if lums.is_empty() {
            continue;
        }
        let gain = 0.55 / median(&lums).max(1e-5); // mid crystals stay light, not dark
        // A colourless bright spot is a glint on tile or glass, not a fitting: it must not end up darker than the
        // surface around it, which would draw a ring.
        let (pad_x, pad_y) = ((x1 - x0) / 2 + 4, (y1 - y0) / 2 + 4);
        let (mut around, mut colour) = (Vec::new(), Vec::new());
        for y in y0.saturating_sub(pad_y)..(y1 + pad_y).min(fh) {
            for x in x0.saturating_sub(pad_x)..(x1 + pad_x).min(fw) {
                let i = y * fw + x;
                if here(x, y) {
                    let c = [hdr[0].d[i] * base[0], hdr[1].d[i] * base[1], hdr[2].d[i] * base[2]];
                    let hi = c[0].max(c[1]).max(c[2]);
                    colour.push((hi - c[0].min(c[1]).min(c[2])) / hi.max(1e-5));
                } else {
                    around.push(lum(room_s[0].d[i], room_s[1].d[i], room_s[2].d[i]));
                }
            }
        }
        let floor = if around.is_empty() || median(&colour) > GLINT_SATURATION { 0.0 } else { median(&around) };
        for y in y0..y1 {
            for x in x0..x1 {
                if !here(x, y) {
                    continue;
                }
                let i = y * fw + x;
                let blown = ((lum(room_s[0].d[i], room_s[1].d[i], room_s[2].d[i]) - 0.86) / 0.1).clamp(0.0, 1.0);
                let a = soft.d[i] * blown * LAMP_STRENGTH;
                for c in 0..3 {
                    let mut v = hdr[c].d[i] * base[c] * gain;
                    if v > 0.6 {
                        v = 0.6 + 0.38 * ((v - 0.6) / 0.38).tanh(); // bulbs roll off instead of clipping
                    }
                    room_s[c].d[i] = room_s[c].d[i] * (1.0 - a) + encode(v).max(floor) * a;
                }
            }
        }
    }
}

const SPLIT_STOPS: (f32, f32) = (0.8, 1.6); // balcony and background get their own exposure only this far apart
const SPLIT_SOFT: f32 = 0.5; // stops over which one hands over to the other

/// Splits what shows through the glass by how bright it is: the threshold that best separates two groups, and how
/// much each group's exposure should differ from the shared one (0 when they are not really two).
fn split_view(levels: &mut [f32]) -> Option<(f32, f32, f32, f32)> {
    if levels.len() < 64 {
        return None;
    }
    levels.sort_by(f32::total_cmp);
    let total: f64 = levels.iter().map(|&v| v as f64).sum();
    let n = levels.len();
    let (mut sum, mut best, mut cut) = (0.0f64, 0.0f64, 0);
    for i in 1..n {
        sum += levels[i - 1] as f64;
        // neither side may be a mere speck
        if i < n / 10 || i > n - n / 10 {
            continue;
        }
        let d = sum / i as f64 - (total - sum) / (n - i) as f64;
        let score = i as f64 * (n - i) as f64 * d * d;
        if score > best {
            (best, cut) = (score, i);
        }
    }
    if cut == 0 {
        return None;
    }
    let (near, far) = (levels[cut / 2], levels[cut + (n - cut) / 2]);
    let strength = ((far - near - SPLIT_STOPS.0) / (SPLIT_STOPS.1 - SPLIT_STOPS.0)).clamp(0.0, 1.0);
    (strength > 0.0).then_some((levels[cut], near, far, strength))
}

/// What goes where: the finished blend, or one exposure over the whole picture (editable layers).
#[derive(Clone, Copy, PartialEq)]
pub enum Layer {
    Blend,
    Room,
    Balcony,
    Background,
}

/// Returns the sRGB image, the window mask, and how much of each place belongs to the background rather than the
/// balcony.
const CAST_FREE: f32 = 0.1; // stops of blue over red a view may carry: sky and glass are a little blue
const CAST_FULL: f32 = 0.45; // from this cast on the correction is at its strongest
const CAST_TAKEN: f32 = 0.9;
const BLUE_MUTED: f32 = 0.4; // and this much of the remaining blueness of blue things, which the set matching enriches // how much of it is then removed

/// The camera balances for the room's lamps, which turns the daylight outside blue. Takes out most of a strong
/// blue cast, judged from the view itself (bright things weighing more); a view that is not blue is left alone.
/// What the sensor clipped (`blown`) is white whatever the light was, so it does not count.
fn daylight_balance(view: &mut Rgb, m: &Plane, blown: &Plane) {
    let mut sum = [0.0f64; 3];
    for i in (0..m.d.len()).step_by(3).filter(|&i| m.d[i] > 0.6 && blown.d[i] < 0.05) {
        for c in 0..3 {
            sum[c] += (view[c].d[i].clamp(0.0, 8.0) as f64).powi(4);
        }
    }
    if sum.iter().any(|&s| s <= 0.0) {
        return;
    }
    let mean = sum.map(|s| s.powf(0.25) as f32);
    let cast = (mean[2] / mean[0]).log2();
    let take = ((cast - CAST_FREE) / (CAST_FULL - CAST_FREE)).clamp(0.0, 1.0) * CAST_TAKEN;
    if take <= 0.0 {
        return;
    }
    if std::env::var_os("HDR_TIMING").is_some() {
        eprintln!("view cast {cast:.2} stops, removing {take:.2} of it");
    }
    let grey = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2];
    for (c, plane) in view.iter_mut().enumerate() {
        let gain = (grey / mean[c]).powf(take);
        plane.apply(|v| v * gain);
    }
    let mute = BLUE_MUTED * take / CAST_TAKEN;
    for i in 0..m.d.len() {
        let [r, g, b] = [view[0].d[i], view[1].d[i], view[2].d[i]];
        if b <= r {
            continue;
        }
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let k = mute * ((b - r) / b.max(1e-5) * 3.0).min(1.0);
        for (c, v) in [r, g, b].into_iter().enumerate() {
            view[c].d[i] = v + (luma - v) * k;
        }
    }
}

/// Where the windows are. It depends on the photo only, not on the layer being developed, so it is worked out once.
pub fn openings(hdr: &Rgb, gains: [f32; 3], k: f32, tgt: f32, clip: f32) -> Plane {
    let (w, h) = (hdr[0].w, hdr[0].h);
    let g: [f32; 3] = std::array::from_fn(|c| gains[c] * k);
    let room = scaled(hdr, g);
    let l = lum_plane(&room).map(|v| v.max(1e-5));
    let z = l.map(|v| (v / tgt).log2());
    let glass = crate::segment::shared().and_then(|seg| crate::glass::mask(seg, &room, &z, (clip * k / tgt).log2()).map_err(|e| eprintln!("glass mask: {e:#}")).ok());
    glass.unwrap_or_else(|| {
    let m = window_mask(&l, tgt);
    let blocked = Plane::from_vec(
        w,
        h,
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let c = [room[0].d[i], room[1].d[i], room[2].d[i]];
                let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
                (z.d[i] < 1.0 && (hi - lo) > 0.55 * hi) as u8 as f32
            })
            .collect(),
    );
    crate::panes::square_up(&m, &z, &blocked)
    })
}

/// Stops over the walls from which a place counts as lit much more than the room the camera stands in.
const BEYOND_FROM: f32 = 0.8;

/// How far (0 to 1) this is a much brighter room seen from a dim one (the flat from its entrance passage). It
/// is one when the typical place is well below the brightest large part: without it that part comes out white.
/// Windows are exposed for themselves and do not count.
fn room_beyond(base: &Plane, windows: &Plane, refl: f32) -> f32 {
    let room: Vec<f32> = (0..base.d.len()).step_by(7).filter(|&i| windows.d[i] < 0.1).map(|i| base.d[i] - refl).collect();
    if room.is_empty() {
        return 0.0;
    }
    let share = room.iter().filter(|&&d| d > BEYOND_FROM + 0.3).count() as f32 / room.len() as f32;
    let typical = median(&room);
    let present = ((share - 0.02) / 0.02).clamp(0.0, 1.0);
    let dim = ((-0.5 - typical) / 0.5).clamp(0.0, 1.0);
    present * dim
}

pub fn tone(hdr: &Rgb, gains: [f32; 3], k: f32, tgt: f32, clip: f32, set: &Settings, layer: Layer, opening: &Plane) -> (Rgb, Plane, Plane) {
    let _t = crate::prof::span("stage tone");
    let (w, h) = (hdr[0].w, hdr[0].h);
    let g: [f32; 3] = std::array::from_fn(|c| gains[c] * k);
    let room = scaled(hdr, g);
    let l = lum_plane(&room).map(|v| v.max(1e-5));
    let m = opening.clone();
    let refl = tgt.log2();
    // room tone map; window radiance is clamped for the base so its glow cannot bleed into frames and curtains
    let log_l = l.map(|v| v.min(4.0 * tgt).log2());
    let q = guided(&scale_area(&log_l, 0.25), 9, 0.2);
    let base = resize_cubic(&q, w, h);
    let base = guided_up(&log_l, &base, ((w as f32 * 0.0015) as usize).max(4), BASE_UP_EPS);
    let (hl, cap, shadows, detail_gain) = (set.hl, set.cap, set.shadows, set.detail);
    // applied to the whole curve, so what is brighter stays brighter: a local change would ring the doorway
    let beyond = room_beyond(&base, &m, refl);
    let (cap, held) = (cap * (1.0 - 0.6 * beyond), (-0.4 * beyond).exp2());
    let n = w * h;
    let mut room_s: Rgb = std::array::from_fn(|_| Plane::new(w, h, 0.0));
    {
        let [o0, o1, o2] = &mut room_s;
        (o0.d.par_iter_mut(), o1.d.par_iter_mut(), o2.d.par_iter_mut()).into_par_iter().enumerate().for_each(|(i, (a, b, c))| {
            // A glint lifts the local average around it. A surface as bright as the wall must not read as "darker
            // than its surroundings" because of that, or a dark ring appears round the glint.
            let lit = ((log_l.d[i] - refl + 0.3) / 0.6).clamp(0.0, 1.0);
            let detail = (log_l.d[i] - base.d[i]).max(-1.5 + 1.3 * lit);
            let d = base.d[i] - refl;
            let comp = if d > 0.0 { cap * (d * hl / cap).tanh() } else { d * shadows };
            let dg = detail_gain + 0.45 * (d / 4.0).clamp(0.0, 1.0);
            let l_new = (refl + comp + detail * dg).exp2() * held;
            let ratio = l_new / l.d[i];
            let desat = 1.0 - ((base.d[i] - refl - 1.0) / 3.0).clamp(0.0, 0.35);
            for (ch, o) in [a, b, c].into_iter().enumerate() {
                let mut v = l_new + (room[ch].d[i] * ratio - l_new) * desat;
                if v > 0.82 {
                    v = 0.82 + 0.18 * ((v - 0.82) / 0.18).tanh();
                }
                *o = encode(v);
            }
        });
    }
    drop((room, base, log_l));
    lamp_layer(&mut room_s, hdr, gains, k, tgt, &m, &set.lamps);
    if layer == Layer::Room || (layer == Layer::Blend && m.max() < 0.01) {
        let m = if layer == Layer::Room { Plane::new(w, h, 0.0) } else { m };
        return (room_s, m, Plane::new(w, h, 1.0));
    }
    let blown = blown_out(&l);
    let m_view = m.zip(&blown, |m, b| m * (1.0 - b));
    // view layer: camera (daylight) white balance, exposure matched to the room
    let mut view = scaled(hdr, [k; 3]);
    if set.win_dn > 0.0 {
        for c in view.iter_mut() {
            let lh = c.map(|v| v.max(1e-5).log2());
            let sm = guided(&lh, 6, 0.05);
            let mixed: Vec<f32> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let wf = (m.d[i] * 3.0).clamp(0.0, 1.0) * set.win_dn;
                    (lh.d[i] * (1.0 - wf) + sm.d[i] * wf).exp2()
                })
                .collect();
            c.d = mixed;
        }
    }
    daylight_balance(&mut view, &m, &blown);
    let lv_lin = lum_plane(&view).map(|v| v.max(1e-5));
    let lv = lv_lin.map(f32::log2);
    let tv = crate::color::decode(set.view_level);
    let sel: Vec<f32> = (0..n).filter(|&i| m.d[i] > 0.6).step_by(7).map(|i| lv.d[i]).collect();
    let mid = if sel.is_empty() { median(&lv.d) } else { median(&sel) };
    let sl = scale_area(&lv, 0.25);
    let wi = resize_area(&m.map(|v| (v > 0.5) as u8 as f32), sl.w, sl.h);
    let mut wi = erode(&wi, &Elem::rect(3, 3)); // the glass border does not steer the local exposure
    if layer != Layer::Blend {
        // A corrected mask may show glass the automatic one missed: anything lit by daylight is exposed for itself.
        let lit = scale_area(&l.map(|v| (v > VIEW_LIT * tgt) as u8 as f32), 0.25);
        wi = wi.zip(&lit, |w, d| if d > 0.5 { 1.0 } else { w });
    }
    let sg = 0.015 * sl.w as f32;
    let den = gauss(&wi, sg);
    let fill = gauss(&sl.zip(&wi, |a, b| a * b), sg);
    let sf = Plane::from_vec(
        sl.w,
        sl.h,
        (0..sl.d.len())
            .map(|i| if wi.d[i] > 0.5 { sl.d[i] } else if den.d[i] > 0.01 { fill.d[i] / (den.d[i] + 1e-4) } else { mid })
            .collect(),
    );
    let base = resize_linear(&guided(&sf, ((0.012 * sf.w as f32) as usize).max(4), 0.25), w, h);
    let mut levels: Vec<f32> = (0..sl.d.len()).filter(|&i| wi.d[i] > 0.5).map(|i| sl.d[i]).collect();
    // exposure middles of the two groups, and which pixels are background
    let (mids, far) = match split_view(&mut levels) {
        Some((cut, near_mid, far_mid, strength)) => {
            let side = sl.map(|v| ((v - cut) / SPLIT_SOFT + 0.5).clamp(0.0, 1.0));
            let mut far = guided_up(&lv, &resize_linear(&side, w, h), ((w as f32 * 0.004) as usize).max(4), 0.1);
            far.apply(|v| v.clamp(0.0, 1.0));
            ([mid + (near_mid - mid) * strength * NEAR_LIFT, mid + (far_mid - mid) * strength], far)
        }
        None => ([mid; 2], Plane::new(w, h, 1.0)),
    };
    {
        let [o0, o1, o2] = &mut room_s;
        (o0.d.par_iter_mut(), o1.d.par_iter_mut(), o2.d.par_iter_mut()).into_par_iter().enumerate().for_each(|(i, (a, b, c))| {
            // the view layer is all window exposure, except where that has nothing to show either
            let mm = if layer == Layer::Blend { m_view.d[i] } else { 1.0 - blown.d[i] };
            if mm <= 0.0 {
                return;
            }
            let bs = base.d[i];
            let exposed = |mid: f32| {
                let slope = if bs > mid { VIEW_COMPRESS } else { VIEW_SHADOWS };
                let lt = (tv.log2() + (bs - mid) * slope + (lv.d[i] - bs) * VIEW_DETAIL).exp2();
                if lt > 0.75 { 0.75 + 0.25 * ((lt - 0.75) / 0.25).tanh() } else { lt }
            };
            let lt = match layer {
                Layer::Balcony => exposed(mids[0]),
                Layer::Background => exposed(mids[1]),
                _ => exposed(mids[0]) * (1.0 - far.d[i]) + exposed(mids[1]) * far.d[i],
            };
            let ratio = lt / lv_lin.d[i];
            for (ch, o) in [a, b, c].into_iter().enumerate() {
                *o = *o * (1.0 - mm) + encode(view[ch].d[i] * ratio) * mm;
            }
        });
    }
    let m = if layer == Layer::Blend { m } else { Plane::new(w, h, 1.0) };
    (room_s, m, far)
}
