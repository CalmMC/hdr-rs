//! Window glass: a segmentation model says where the openings are, the brightness picture says where the glass
//! ends and the frame begins.

use crate::img::*;
use crate::segment::Segmenter;
use crate::{color::encode, prof, quad};
use anyhow::Result;

/// ADE20K classes that are glass or the things seen through it.
const OUTSIDE: [usize; 8] = [1, 2, 4, 6, 8, 9, 38, 58]; // building sky tree road windowpane grass railing screen door
const DOOR: usize = 14;
const CURTAIN: usize = 18;
const CURTAIN_DOUBT: f32 = 0.35; // curtains are singled out first, and generously
const SURFACES: [usize; 2] = [0, 5]; // wall ceiling: the model may take blown sky for these
const SOLIDS: [usize; 12] = [3, 7, 10, 23, 57, 89, 36, 85, 27, 39, 81, 131]; // floor bed cabinet sofa pillow television lamp chandelier mirror cushion towel blanket: never sky
const THING_DOUBT: f32 = 0.35; // and walls and furniture where the model half thinks of them
const DAYLIGHT_LEAST: f32 = 1.2; // never treat anything dimmer than this as certainly outdoors
const GLARE_REACH: f32 = 0.05; // how far blown sky is followed from what the model saw, fraction of picture width
const BELOW_REACH: f32 = 0.04; // columns over which the lowest row the model saw as window is shared
const BELOW_SLACK: f32 = 0.006; // and how far under it a window may still reach, fraction of picture width
const CLOSE_MARGIN: f32 = 0.4; // room round the windows in the second look, share of their own size
const CLOSE_MOST: f32 = 0.7; // no second look if that is most of the picture anyway
const REFLECTION_STOPS: f32 = 1.7; // an opening this far under the brightest one is its reflection (TV, glossy door)
const SMALLEST: f32 = 0.0015; // smallest opening, share of the picture
const GLAZING: [usize; 3] = [1, 2, 8]; // building, sky, windowpane: an opening must show some of these
const GLAZED_SHARE: f32 = 0.25; // ... over at least this share of it (a shower screen or a glossy door does not)
const MODEL_SIDE: usize = 960;
const WORK_WIDTH: usize = 1500;
const WHITE_POINT: f32 = 6.0; // radiance over middle that still shows as detail to the model
const BAR_WIDTH: f32 = 0.023; // widest frame bar, fraction of picture width
const SURE_STOPS: (f32, f32) = (0.7, 2.0); // limits for the brightness that only daylight reaches
const BAR_LIT_MOST: f32 = 0.8; // a frame is lit by the room, so never brighter than this
const FRAME_UNDER_GLASS: f32 = 1.5; // against a very bright view even a glared frame is this far below the glass
const BESIDE: f32 = 0.0075; // how far from a bar pixels are judged one by one
const LEVELS_RADIUS: f32 = 0.02; // neighbourhood that gives the local frame and glass brightness
const GATE_STOPS: f32 = 0.25; // width of the step from frame to glass

fn model_input(room: &Rgb) -> (Vec<Vec<f32>>, usize, usize) {
    let (fw, fh) = (room[0].w, room[0].h);
    let s = MODEL_SIDE as f32 / fw.max(fh) as f32;
    let round = |v: usize| (((v as f32 * s) / 32.0).round() as usize).max(1) * 32;
    let (w, h) = (round(fw), round(fh));
    let planes = (0..3)
        .map(|c| {
            resize_area(&room[c], w, h)
                .d
                .iter()
                .map(|&x| encode((x * (1.0 + x / (WHITE_POINT * WHITE_POINT)) / (1.0 + x)).clamp(0.0, 1.0)))
                .collect()
        })
        .collect();
    (planes, w, h)
}

/// Grows the openings into connected pixels that only daylight makes this bright, at most `steps` pixels far.
/// Sideways and up only: below a window stand beds and sofas, lit white by it.
fn follow_bright(mut open: Plane, z: &Plane, front: &Plane, steps: usize, daylight: f32) -> Plane {
    let (w, h) = (z.w, z.h);
    let mut edge: Vec<usize> = (0..w * h).filter(|&i| open.d[i] > 0.5).collect();
    for _ in 0..steps {
        let mut next = Vec::new();
        for i in edge {
            let (x, y) = (i % w, i / w);
            let around = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w)];
            for j in around.into_iter().flatten() {
                if open.d[j] <= 0.5 && z.d[j] > daylight && front.d[j] <= 0.5 {
                    open.d[j] = 1.0;
                    next.push(j);
                }
            }
        }
        edge = next;
    }
    open
}

fn sum_of(p: &[Plane], classes: &[usize]) -> Plane {
    let (w, h) = (p[0].w, p[0].h);
    Plane::from_vec(w, h, (0..w * h).map(|i| classes.iter().map(|&c| p[c].d[i]).sum()).collect())
}

/// The part of the picture round the windows, in full-size pixels.
struct Part {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Part {
    fn on(&self, work: usize, full: usize) -> usize {
        self.w * work / full
    }

    fn tall(&self, work: usize, full: usize) -> usize {
        self.h * work / full
    }

    /// Lays the closer view over the whole-picture one, fading in from its cut edges.
    fn paint(&self, out: &mut Plane, near: &Plane, fw: usize, fh: usize) {
        let (x0, y0) = (self.x * out.w / fw, self.y * out.h / fh);
        let fade = (near.w.min(near.h) as f32 * 0.08).max(1.0);
        for y in 0..near.h.min(out.h - y0) {
            for x in 0..near.w.min(out.w - x0) {
                let mut d = f32::MAX;
                if self.x > 0 {
                    d = d.min(x as f32);
                }
                if self.y > 0 {
                    d = d.min(y as f32);
                }
                if self.x + self.w < fw {
                    d = d.min((near.w - 1 - x) as f32);
                }
                if self.y + self.h < fh {
                    d = d.min((near.h - 1 - y) as f32);
                }
                let k = (d / fade).min(1.0);
                let i = (y0 + y) * out.w + x0 + x;
                out.d[i] += (near.d[y * near.w + x] - out.d[i]) * k;
            }
        }
    }
}

/// The model sees a far bed or a pillow only as a few blocks. A second look at just the windows and their
/// surroundings shows it what stands before them.
fn closer_look(seg: &Segmenter, room: &Rgb, p: &[Plane]) -> Result<Option<(Part, Vec<Plane>)>> {
    let seen = sum_of(p, &OUTSIDE);
    let (mut x0, mut y0, mut x1, mut y1) = (seen.w, seen.h, 0, 0);
    for i in (0..seen.d.len()).filter(|&i| seen.d[i] > 0.5) {
        let (x, y) = (i % seen.w, i / seen.w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    if x1 <= x0 || y1 <= y0 {
        return Ok(None);
    }
    let (fw, fh) = (room[0].w, room[0].h);
    let (sx, sy) = (fw as f32 / seen.w as f32, fh as f32 / seen.h as f32);
    let (bw, bh) = ((x1 - x0) as f32 * sx, (y1 - y0) as f32 * sy);
    let (mx, my) = ((bw * CLOSE_MARGIN).max(fw as f32 * 0.08), (bh * CLOSE_MARGIN).max(fh as f32 * 0.08));
    let (x, y) = ((x0 as f32 * sx - mx).max(0.0) as usize, (y0 as f32 * sy - my).max(0.0) as usize);
    let right = ((x1 as f32 * sx + mx) as usize).min(fw);
    let bottom = ((y1 as f32 * sy + my) as usize).min(fh);
    let part = Part { x, y, w: right - x, h: bottom - y };
    if (part.w * part.h) as f32 > CLOSE_MOST * (fw * fh) as f32 {
        return Ok(None); // it would see little more than it already has
    }
    let cut: Rgb = std::array::from_fn(|c| {
        Plane::from_vec(part.w, part.h, (y..bottom).flat_map(|row| room[c].d[row * fw + x..row * fw + right].iter().copied()).collect())
    });
    let (planes, mw, mh) = model_input(&cut);
    Ok(Some((part, seg.probabilities(&planes[0], &planes[1], &planes[2], mw, mh)?)))
}

/// For each column, the lowest row of `pixels` in it or near it that the model itself saw as window.
fn lowest_seen(prior: &Plane, pixels: &[usize], reach: usize) -> Vec<usize> {
    let w = prior.w;
    let mut own = vec![0usize; w];
    for &i in pixels {
        if prior.d[i] > 0.5 {
            own[i % w] = own[i % w].max(i / w);
        }
    }
    (0..w).map(|x| own[x.saturating_sub(reach)..(x + reach + 1).min(w)].iter().copied().max().unwrap_or(0)).collect()
}

/// Halfway between the local brightness of the frame and of the glass next to it, and where a frame is near.
fn frame_threshold(z: &Plane, open: &Plane, frame: &Plane) -> (Plane, Plane) {
    let w = z.w as f32;
    let square = |f: f32| {
        let n = ((w * f) as usize) | 1;
        Elem::rect(n, n)
    };
    let on = open.zip(frame, |o, f| if o > 0.5 && f > 0.5 { 1.0 } else { 0.0 });
    let off = open.zip(&dilate(frame, &square(BESIDE)), |o, f| if o > 0.5 && f < 0.5 { 1.0 } else { 0.0 });
    let r = (w * LEVELS_RADIUS) as usize;
    let level = |weight: &Plane| {
        let (sum, count) = (box_mean(&z.zip(weight, |z, w| z * w), r), box_mean(weight, r));
        (sum.zip(&count, |s, c| s / c.max(1e-6)), count)
    };
    let ((bar, seen), (glass, _)) = (level(&on), level(&off));
    let t = bar.zip(&glass, |a, b| 0.5 * (a + b));
    let near = dilate(frame, &square(BESIDE * 1.3)).zip(&seen, |n, c| if n > 0.5 && c > 1e-6 { 1.0 } else { 0.0 });
    (t, near)
}

/// Brightness that the brightest tenth of each chosen component reaches.
fn peaks(lab: &[u32], z: &Plane, chosen: &[bool]) -> Vec<f32> {
    let mut values = vec![Vec::new(); chosen.len()];
    for (i, &n) in lab.iter().enumerate() {
        if chosen[n as usize] {
            values[n as usize].push(z.d[i]);
        }
    }
    values
        .into_iter()
        .map(|mut v| {
            v.sort_by(f32::total_cmp);
            v.get(v.len() * 9 / 10).copied().unwrap_or(f32::MIN)
        })
        .collect()
}

/// Full-size glass mask (0..1). `room` is the picture at the room exposure in linear light, `z` its brightness in
/// stops over the wall tone.
/// `sure` is the brightness (same scale as `z`) at which the second-darkest frame of the bracket blows out: only
/// daylight, and its reflections, get there.
pub fn mask(seg: &Segmenter, room: &Rgb, z: &Plane, sure: f32) -> Result<Plane> {
    let sure = sure.clamp(SURE_STOPS.0, SURE_STOPS.1);
    let _t = prof::span("stage glass mask");
    let (planes, mw, mh) = model_input(room);
    let p = seg.probabilities(&planes[0], &planes[1], &planes[2], mw, mh)?;
    let (fw, fh) = (z.w, z.h);
    let w = WORK_WIDTH.min(fw);
    let h = (fh * w + fw / 2) / fw;
    let zs = resize_area(z, w, h);
    let close = closer_look(seg, room, &p)?;
    let see = |classes: &[usize]| {
        let mut out = resize_linear(&sum_of(&p, classes), w, h);
        if let Some((view, near)) = &close {
            view.paint(&mut out, &resize_linear(&sum_of(near, classes), view.on(w, fw).max(1), view.tall(h, fh).max(1)), fw, fh);
        }
        out
    };
    let either = |classes: &[usize]| resize_linear(&sum_of(&p, classes), w, h).zip(&see(classes), f32::max);
    let outside = either(&OUTSIDE);
    let door = either(&[DOOR]);
    // a door counts as glass only where light comes through it
    let prior = Plane::from_vec(
        w,
        h,
        (0..w * h).map(|i| outside.d[i] + door.d[i] * ((zs.d[i] - 0.3) / 0.7).clamp(0.0, 1.0)).collect(),
    );
    let glazing = either(&GLAZING);
    let guide = zs.map(|v| v.clamp(-3.0, 4.0));
    let fit = guided_up(&guide, &prior, w / 150, 0.05);
    // 1. what stands before the windows, with edges following the picture: curtains first, then walls and things
    let edge = |p: Plane| guided_up(&guide, &p, w / 300, 0.02);
    let curtain = edge(see(&[CURTAIN]));
    let other = edge(see(&SURFACES));
    // what only daylight lights this brightly is no curtain or wall, whatever the model calls blown sky;
    // furniture and lamps stay in front however bright they are
    let solid = edge(either(&SOLIDS));
    let daylight = sure.max(DAYLIGHT_LEAST);
    let front = Plane::from_vec(
        w,
        h,
        (0..w * h)
            .map(|i| {
                let surface = curtain.d[i] > CURTAIN_DOUBT || other.d[i] > THING_DOUBT;
                (solid.d[i] > THING_DOUBT || (surface && zs.d[i] <= daylight)) as u8 as f32
            })
            .collect(),
    );
    // 2. what is visibly window: openings, only those something bright and outdoor shows through
    let seed = fit.zip(&front, |v, f| (v > 0.5 && f <= 0.5) as u8 as f32);
    // the model stops short of the curtain or frame where the sky is blown; those edges are found by brightness
    let seed = follow_bright(seed, &zs, &front, (w as f32 * GLARE_REACH) as usize, daylight);
    let (lab, st) = components(&seed);
    let mut lit = vec![0usize; st.len()];
    let mut glazed = vec![0usize; st.len()];
    for i in 0..w * h {
        if zs.d[i] > 0.7 {
            lit[lab[i] as usize] += 1;
        }
        if glazing.d[i] > 0.5 {
            glazed[lab[i] as usize] += 1;
        }
    }
    // 3. each opening is a rectangle: find its corners, fill it, and take out the bars that run across it
    let smooth = gauss(&zs, 0.7);
    let mut filled = Plane::new(w, h, 0.0);
    let mut frame = Plane::new(w, h, 0.0);
    let opening: Vec<bool> = st
        .iter()
        .enumerate()
        .map(|(n, s)| {
            n > 0
                && s.area as f32 >= SMALLEST * (w * h) as f32
                && lit[n] as f32 > 0.25 * s.area as f32
                && glazed[n] as f32 > GLAZED_SHARE * s.area as f32
        })
        .collect();
    // how bright the brightest tenth of each opening is: a reflection of a window is far dimmer than the window
    let peak = peaks(&lab, &zs, &opening);
    let brightest = peak.iter().copied().fold(f32::MIN, f32::max);
    for n in 1..st.len() {
        if !opening[n] || peak[n] < brightest - REFLECTION_STOPS {
            continue;
        }
        let Some(rect) = quad::fit(&lab, n as u32, &front) else { continue };
        let mut pixels = quad::fill(&lab, n as u32, &rect, &front);
        // the model is sure where a window ends below: what stands there (a bed it does not know) is as bright
        let floor = lowest_seen(&prior, &pixels, (w as f32 * BELOW_REACH) as usize);
        pixels.retain(|&i| i / w <= floor[i % w] + (w as f32 * BELOW_SLACK) as usize);
        pixels.iter().for_each(|&i| filled.d[i] = 1.0);
        let level = quad::frame_lit(&smooth, &pixels, sure.min(BAR_LIT_MOST), FRAME_UNDER_GLASS);
        quad::bars(&smooth, &rect, &front, level, &mut frame);
    }
    let (threshold, near) = frame_threshold(&zs, &filled, &frame);
    let full = resize_linear(&gauss(&filled, 0.8), fw, fh);
    let g = z.map(|v| v.clamp(-3.0, 6.0));
    let mut snapped = guided_up(&g, &full, ((fw as f32 * 0.0012) as usize).max(4), 0.05);
    snapped.apply(|v| v.clamp(0.0, 1.0));
    // beside a frame every full-size pixel is frame or glass by its own brightness, so the edge is exact
    let (threshold, near) = (resize_linear(&threshold, fw, fh), resize_linear(&near, fw, fh));
    let fine = gauss(z, 0.8);
    for i in 0..fw * fh {
        let gate = ((fine.d[i] - threshold.d[i]) / GATE_STOPS + 0.5).clamp(0.0, 1.0);
        snapped.d[i] *= 1.0 - near.d[i] * (1.0 - gate);
    }
    let front_full = resize_linear(&front, fw, fh);
    // nothing that stands before a window is ever part of it
    snapped = snapped.zip(&front_full, |s, f| s * (1.0 - f));
    // inside an opening, what the second-darkest frame blew out is glass to the pixel
    for i in 0..fw * fh {
        let blown = ((z.d[i] - sure) / 0.2 + 0.5).clamp(0.0, 1.0);
        let opening = ((full.d[i] - 0.3) / 0.4).clamp(0.0, 1.0);
        snapped.d[i] = snapped.d[i].max(blown * opening * (1.0 - front_full.d[i]));
    }
    Ok(snapped)
}
