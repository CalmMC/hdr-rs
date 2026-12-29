mod cache;
mod camera;
mod color;
mod edits;
mod eomt;
mod enhance;
mod fill;
mod furniture;
mod fringe;
mod finish;
mod geometry;
mod glass;
mod gpu;
mod gui;
mod heal;
mod align;
mod adjust;
mod live;
mod img;
mod io;
mod masks;
mod merge;
mod mcp;
mod objects;
mod paint;
mod panes;
mod prof;
mod probe;
mod psd;
mod quad;
mod project;
mod recover;
mod response;
mod retouch;
mod review;
mod segment;
mod segment_gpu;
mod settings;
mod style;
mod tone;
mod trace;
mod trace_gpu;
mod view;
mod watch;
#[cfg(test)]
mod tests;

use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Height of the draft previews.
const DRAFT_HEIGHT: usize = 720;

fn shrink(p: &img::Plane) -> img::Plane {
    let k = DRAFT_HEIGHT as f64 / p.h as f64;
    img::scale_area(p, k.min(1.0))
}

/// Linear interpolation in a table spread evenly over 0..1 (numpy.interp, clamped at the ends).
pub fn interp(table: &[f32], t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0) * (table.len() - 1) as f32;
    let i = (x as usize).min(table.len() - 2);
    table[i] + (table[i + 1] - table[i]) * (x - i as f32)
}

/// First stage for one bracket, from its merged radiance: white balance -> tone -> geometry -> enhance.
/// The developed photo and, when asked for, its room and window exposures over the whole picture.
const CLIP_LEVEL: f32 = 0.75; // linear value from which a frame counts as blown

pub struct Developed {
    pub rgb: img::Rgb,
    pub window: img::Plane,
    /// room, balcony and background exposures, and how much of each place is background
    pub layers: Option<([img::Rgb; 3], img::Plane)>,
    pub geometry: geometry::Geometry,
}

pub fn develop(gpu: &gpu::Gpu, mut hdr: img::Rgb, frames: &[io::Shot], set: &settings::Settings, layers: bool) -> Result<Developed> {
    // the lens tables are for one lens: a bracket taken with another goes without them
    let set = &set.for_lens(frames[0].focal());
    if !frames[0].is_jpeg() && set.vignetting.len() > 1 {
        merge::devignette(&mut hdr, &set.vignetting); // camera JPEGs already have shading compensation
    }
    let (tgt, gains, k) = tone::wb_measure(&hdr, set.wall);
    // the radiance at which the second-darkest frame blows out
    let clip = CLIP_LEVEL * (-frames[1.min(frames.len() - 1)].ev).exp2();
    if std::env::var_os("HDR_TIMING").is_some() {
        eprintln!("daylight from {:.2} stops over the wall", (clip * k / tgt).log2());
    }
    let opening = tone::openings(&hdr, gains, k, tgt, clip);
    let (mut rgb, mut mask, far) = tone::tone(&hdr, gains, k, tgt, clip, set, tone::Layer::Blend, &opening);
    watch::step("1 brackets merged and toned", &rgb);
    let hdr = layers.then_some(hdr);
    let mut g = geometry::estimate(&rgb, frames[0].focal35, &set.distortion);
    geometry::apply(gpu, &mut rgb, &mut mask, frames[0].focal35, &set.distortion, &mut g)?;
    watch::step("2 lens and lines straightened", &rgb);
    let (out, measured) = enhance::enhance(rgb, &mask, set, None);
    watch::step("3 enhanced", &out);
    let layers = match hdr {
        Some(hdr) => {
            // the background weight goes through the same lens and perspective correction, in the mask's place
            let one = |layer: tone::Layer, weight: f32, beside: &mut img::Plane| -> Result<img::Rgb> {
                let (mut rgb, _, _) = tone::tone(&hdr, gains, k, tgt, clip, set, layer, &opening);
                geometry::apply(gpu, &mut rgb, beside, frames[0].focal35, &set.distortion, &mut g.clone())?;
                let m = img::Plane::new(rgb[0].w, rgb[0].h, weight);
                Ok(enhance::enhance(rgb, &m, set, Some(measured)).0)
            };
            let mut spare = img::Plane::new(far.w, far.h, 0.0);
            let room = one(tone::Layer::Room, 0.0, &mut spare)?;
            let mut far = far;
            let balcony = one(tone::Layer::Balcony, 1.0, &mut far)?;
            let background = one(tone::Layer::Background, 1.0, &mut spare)?;
            Some(([room, balcony, background], far))
        }
        None => None,
    };
    Ok(Developed { rgb: out, window: mask, layers, geometry: g })
}

struct Options {
    input: PathBuf,
    output: PathBuf,
    config: Option<PathBuf>,
    cache: Option<PathBuf>,
    lamps: String,
    only: Vec<String>,
    jobs: usize,
    masks: bool,
    fresh: bool,
    psd: bool,
    /// small previews and layered files only, for trying changes
    draft: bool,
    /// spots to report on
    probe: Vec<(usize, usize)>,
    /// a picture after every step
    watch: bool,
    /// the profile photos start from, unless a photo has its own
    style: Option<String>,
    /// only make the pictures a profile needs in the cache; no finished files are written
    prepare: bool,
}

const USAGE: &str = "usage: hdr-rs            (the step-by-step page)
       hdr-rs open <folder or .hdrproj> | project <folder> | <input folder> <output folder> [--only name,name] [--jobs n] [--lamps clean|original|off]
              [--config dir] [--cache dir] [--fresh] [--masks] [--psd] [--draft] [--probe x,y;x,y] [--watch] [--style name] [--prepare]
       hdr-rs live <input folder> <output folder>   (sliders in a page on this computer)
       hdr-rs mcp <input folder> <output folder>    (the same as tools for an assistant)
       hdr-rs style <folder of JPEGs> <new folder> <style name>
       hdr-rs serve   (stays open with the models loaded: one run per line, the same arguments; `quit` ends)
  hand corrections to masks are read from <output folder>/edits";

fn options(args: Vec<String>) -> Result<Options> {
    let mut args = args.into_iter();
    let mut paths = Vec::new();
    let mut o = Options {
        input: PathBuf::new(),
        output: PathBuf::new(),
        config: None,
        cache: None,
        lamps: "clean".into(),
        only: Vec::new(),
        jobs: 0,
        masks: false,
        fresh: false,
        psd: false,
        draft: false,
        probe: Vec::new(),
        watch: false,
        style: None,
        prepare: false,
    };
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--only" => o.only = value()?.split(',').map(str::to_string).collect(),
            "--jobs" => o.jobs = value()?.parse()?,
            "--lamps" => o.lamps = value()?,
            "--config" => o.config = Some(value()?.into()),
            "--cache" => o.cache = Some(value()?.into()),
            "--masks" => o.masks = true,
            "--fresh" => o.fresh = true,
            "--psd" => o.psd = true,
            "--draft" => o.draft = true,
            "--watch" => o.watch = true,
            "--style" => o.style = Some(value()?),
            "--prepare" => o.prepare = true,
            "--probe" => o.probe = probe::parse(&value()?)?,
            _ if a.starts_with("--") => bail!("unknown option {a}\n{USAGE}"),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    if paths.len() != 2 || !["clean", "original", "off"].contains(&o.lamps.as_str()) {
        bail!("{USAGE}");
    }
    o.output = paths.pop().expect("two paths");
    o.input = paths.pop().expect("two paths");
    Ok(o)
}

/// The `config` folder beside the program or in one of the folders above it.
pub fn find_config() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    exe.ancestors()
        .map(|d| d.join("config"))
        .find(|d| d.join("preset_realestate.json").exists())
        .context("no config folder found; use --config")
}

/// An exposure of the view with its colours carried out to the edge of the glass mask: at the view's exposure the
/// frame is nearly black, and a sliver of it under the mask shows as a dark broken line.
fn inside_glass(layer: &img::Rgb, mask: &img::Plane) -> img::Rgb {
    let px = (mask.w as f32 / 1400.0).round().max(1.0) as usize;
    let inner = img::erode(&mask.map(|v| (v > 0.5) as u8 as f32), &img::Elem::rect(2 * px + 1, 2 * px + 1));
    let keep = img::gauss(&inner, px as f32 * 0.4);
    let near = img::gauss(&inner, px as f32 * 2.0);
    std::array::from_fn(|c| {
        let mut out = img::gauss(&layer[c].zip(&inner, |v, k| v * k), px as f32 * 2.0);
        for i in 0..out.d.len() {
            let (v, k) = (layer[c].d[i], keep.d[i]);
            out.d[i] = if near.d[i] > 0.02 { v * k + out.d[i] / near.d[i] * (1.0 - k) } else { v };
        }
        out
    })
}

/// Memory one photo needs while it is worked on, per pixel (measured: 6.3 GB for 24 million pixels).
const BYTES_PER_PIXEL: f64 = 280.0;

/// Photos worked on at once: as many as the free memory holds at this picture size.
fn auto_jobs(pixels: u64) -> usize {
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        values: [u64; 7],
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut s = MemoryStatus { length: std::mem::size_of::<MemoryStatus>() as u32, load: 0, values: [0; 7] };
    // SAFETY: the structure has the layout of MEMORYSTATUSEX and its length is set.
    let ok = unsafe { GlobalMemoryStatusEx(&mut s) } != 0;
    let free_gb = if ok { s.values[1] as f64 / (1u64 << 30) as f64 } else { 6.0 };
    let each_gb = pixels as f64 * BYTES_PER_PIXEL / (1u64 << 30) as f64;
    ((free_gb / each_gb) as usize).clamp(1, 4)
}

/// Run `work` over all items on `jobs` threads; a failing item is reported and does not stop the others.
fn each<T: Sync, R: Send>(items: &[T], jobs: usize, work: impl Fn(&T) -> Result<R> + Sync) -> Vec<Result<R>> {
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Option<Result<R>>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..jobs.min(items.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else { break };
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(item))).unwrap_or_else(|_| Err(anyhow!("crashed")));
                *done[i].lock().expect("result slot") = Some(r);
            });
        }
    });
    done.into_iter().map(|m| m.into_inner().expect("result slot").expect("every item handled")).collect()
}

fn median_of(v: impl Iterator<Item = f32>) -> Option<f32> {
    let v: Vec<f32> = v.collect();
    (!v.is_empty()).then(|| img::median(&v))
}

fn contact_sheet(files: &[PathBuf], out: &Path) -> Result<()> {
    const W: u32 = 600;
    const H: u32 = 400;
    if files.is_empty() {
        return Ok(());
    }
    let columns = 4u32.min(files.len() as u32);
    let mut sheet = image::RgbImage::new(columns * W, (files.len() as u32).div_ceil(columns) * H);
    for (i, f) in files.iter().enumerate() {
        let small = image::open(f)?.resize(W, H, image::imageops::FilterType::Triangle).into_rgb8();
        let (x, y) = ((i as u32 % columns) * W, (i as u32 / columns) * H);
        image::imageops::replace(&mut sheet, &small, (x + (W - small.width()) / 2) as i64, (y + (H - small.height()) / 2) as i64);
    }
    sheet.save(out)?;
    Ok(())
}

fn run(o: &Options, config: &Path, cache_dir: &Path) -> Result<()> {
    let start = Instant::now();
    review::clear();
    // what an earlier start of this same run got done before the graphics card was reset
    let (developed_before, finished_before) = (recover::developed(), recover::finished());
    if let Ok(list) = std::fs::read_to_string(o.output.join("review.txt")) {
        // a run of a few photos keeps what the review said of the others
        let mut kept = finished_before.clone();
        if !o.only.is_empty() {
            kept.extend(list.lines().filter_map(|l| l.split_once("  [").map(|p| p.0.to_string())).filter(|n| !o.only.contains(n)));
        }
        review::carry(&list, &kept);
    }
    watch::set(o.watch.then(|| o.output.join("steps")));
    let gpu = gpu::init()?;
    let set = settings::Settings::load(config, &o.lamps)?;
    let output = o.output.as_path();
    // photos the owner does not want made again (duplicates, rejects): one name a line; `--only` still reaches them
    let skip = std::fs::read_to_string(output.join("skip.txt")).unwrap_or_default();
    let mut brackets = Vec::new();
    for g in io::brackets(&o.input)? {
        let name = io::bracket_name(&g);
        if o.only.is_empty() && skip.lines().any(|line| line.trim() == name) {
            println!("skipped, listed in skip.txt: {name}");
        } else if o.only.is_empty() || o.only.contains(&name) {
            brackets.push((name, g));
        } else if !skip.lines().any(|line| line.trim() == name)
            // the set's targets come from all its photos, also when only some are finished
            && cache::key(&g, &set).is_ok_and(|key| cache::meta(&o.output.join("_cache"), &name, &key, false).is_some() && o.cache.is_none())
        {
            brackets.push((name, g));
        }
    }
    if brackets.is_empty() {
        bail!("no photos to process in {}", o.input.display());
    }
    let pixels = brackets.iter().map(|b| b.1[0].pixels).max().unwrap_or_default();
    let jobs = if o.jobs > 0 { o.jobs } else { auto_jobs(pixels) };
    println!("GPU: {}\n{} CPU threads, {jobs} photos at once", gpu.name, rayon::current_num_threads());
    for d in [output.to_path_buf(), cache_dir.to_path_buf()] {
        std::fs::create_dir_all(&d).with_context(|| format!("create {}", d.display()))?;
    }

    // pass 1: develop every bracket (cached, so later look changes only redo pass 2)
    let count = AtomicUsize::new(0);
    let developed = each(&brackets, jobs, |(name, frames)| {
        prof::photo(name);
        anyhow::ensure!(!gpu::lost(), "not tried: the graphics card was reset");
        let t = Instant::now();
        let fresh = o.fresh && !developed_before.contains(name);
        let key = cache::key(frames, &set)?;
        // layers cost two more developments, so only photos that are corrected or exported get them
        // the object clean-up works from the separate exposures, in drafts and full runs alike
        let layers = o.psd || o.draft || segment::shared().is_some() || edits::any(&output.join("edits"), name);
        let meta = match (!fresh).then(|| cache::meta(cache_dir, name, &key, layers)).flatten() {
            Some(m) => m,
            None => {
                let hdr = cache::merged(cache_dir, name, frames, fresh, || merge::merge(&gpu, frames))?;
                let d = develop(&gpu, hdr, frames, &set, layers)?;
                let stats = finish::set_stats(&d.rgb);
                cache::store(cache_dir, name, &key, &d, stats)?
            }
        };
        recover::note_developed(name);
        let n = count.fetch_add(1, Ordering::Relaxed) + 1;
        println!("[{n}/{}] developed {name} in {:.1?}", brackets.len(), t.elapsed());
        Ok(meta)
    });
    let mut photos = Vec::new();
    let mut failed = Vec::new();
    for ((name, _), r) in brackets.iter().zip(developed) {
        match r {
            Ok(meta) => photos.push((name.clone(), meta)),
            Err(e) => failed.push(format!("{name}: {e:#}")),
        }
    }
    // finishing a part of the set would judge it against the wrong set targets
    if gpu::lost() {
        bail!("the graphics card was reset while developing");
    }
    if photos.is_empty() {
        bail!("nothing developed:\n{}", failed.join("\n"));
    }

    // set targets: brightness and colourfulness, then wall colour and brightness per kind of room
    let target = (
        median_of(photos.iter().map(|p| p.1.stats.0)).context("no photos")?,
        median_of(photos.iter().map(|p| p.1.stats.1)).context("no photos")?,
    );
    let looked: Vec<(bool, Option<(f32, f32, f32)>)> = each(&photos, jobs, |(name, meta)| {
        prof::photo(name);
        cache::looked(cache_dir, name, o.draft, [meta.stats.0, meta.stats.1, target.0, target.1], || {
            let (rgb, _) = if o.draft { cache::load_small(cache_dir, name)? } else { cache::load(cache_dir, name)? };
            let lab = finish::match_set(&rgb, meta.stats, target);
            Ok((finish::is_tiled(&lab[0]), finish::wall_stats(&lab)))
        })
    })
    .into_iter()
    .map(|r| r.unwrap_or((false, None)))
    .collect();
    let room = |tiled: Option<bool>| -> Option<finish::RoomTarget> {
        let walls: Vec<(f32, f32, f32)> = looked.iter().filter(|p| tiled.is_none_or(|t| p.0 == t)).filter_map(|p| p.1).collect();
        Some(finish::RoomTarget {
            a: 0.5 * median_of(walls.iter().map(|w| w.0))?,
            b: 0.5 * median_of(walls.iter().map(|w| w.1))? + 0.15,
            l: median_of(walls.iter().map(|w| w.2)),
        })
    };
    let any = room(None).unwrap_or(finish::RoomTarget { a: 0.0, b: 0.15, l: None });
    let rooms = [room(Some(false)).unwrap_or(any), room(Some(true)).unwrap_or(any)];
    println!("set targets: lightness {:.1}, chroma {:.1}; walls {:?}", target.0, target.1, rooms);

    // pass 2: finish
    let work: Vec<_> = photos.iter().zip(&looked).filter(|(p, _)| o.only.is_empty() || o.only.contains(&p.0)).collect();
    let count = AtomicUsize::new(0);
    let written = each(&work, jobs, |((name, meta), (tiled, wall))| {
        prof::photo(name);
        if finished_before.contains(name) {
            let made = if o.draft { output.join("draft") } else { output.join("final_toggled").join("preview") };
            return Ok(made.join(format!("{name}.jpg")));
        }
        anyhow::ensure!(!gpu::lost(), "not tried: the graphics card was reset");
        let t = Instant::now();
        let mut own_values = adjust::load(output, name)?;
        let chosen = match &own_values.look.style {
            Some(own) if !o.prepare => own.clone(),
            _ => o.style.clone().unwrap_or_default(),
        };
        // usually the profile goes on the finished picture, under the adjustments; only when asked, or when its
        // pictures are being prepared, before the clean-ups
        own_values.look.early |= o.prepare;
        own_values.look.style = Some(chosen.clone());
        let before = if own_values.look.early { chosen.as_str() } else { "" };
        let profile = (!before.is_empty()).then(|| style::named(before)).transpose()?;
        let tag = style::tag(before)?;
        if o.prepare && live::prepared(cache_dir, name, &tag) {
            let n = count.fetch_add(1, Ordering::Relaxed) + 1;
            println!("[{n}/{}] finished {name}: already prepared", work.len());
            return Ok(PathBuf::new());
        }
        // the profile goes on the developed, set-matched photo, before any of our clean-ups. Objects are found on the
        // photo without it, so that they are the same whichever profile is chosen.
        let styled = |picture: &mut img::Rgb| {
            if let Some(p) = &profile {
                style::apply(picture, Some(p), 1.0, 0.0, 0.0);
            }
        };
        let under = |lab: [img::Plane; 3]| -> [img::Plane; 3] {
            if profile.is_none() {
                return lab;
            }
            let mut rgb = color::from_lab(&lab);
            styled(&mut rgb);
            color::to_lab(&rgb)
        };
        let (rgb, window) = if o.draft { cache::load_small(cache_dir, name)? } else { cache::load(cache_dir, name)? };
        let lab = finish::match_set(&rgb, meta.stats, target);
        drop(rgb);
        if watch::on() {
            watch::step("4 matched to the set", &color::from_lab(&lab));
        }
        // `final_toggled` is the deliverable: the developed, set-matched photo with the clean-ups
        let save = |kind: &str, out: &img::Rgb| -> Result<PathBuf> {
            let folder = output.join(kind);
            std::fs::create_dir_all(folder.join("preview"))?;
            let preview = folder.join("preview").join(format!("{name}.jpg"));
            let k = (2000.0 / out[0].w as f64).min(1.0);
            // encoding a JPEG uses one thread, so the full picture and its preview are written side by side
            let (full, small) = rayon::join(
                || io::save_jpeg(&folder.join(format!("{name}.jpg")), out, 95),
                || io::save_jpeg(&preview, &std::array::from_fn(|c| img::scale_area(&out[c], k)), 90),
            );
            full?;
            small?;
            Ok(preview)
        };
        let (target_room, own_l) = (rooms[*tiled as usize], wall.map(|w| w.2));
        let dir = output.join("edits");
        let (w, h) = (window.w, window.h);
        let load = |mask: &str| edits::load(&dir, name, mask, w, h);
        let fix = finish::Fix { wall: load("wall")?, bedding: load("bedding")?, coloured: load("coloured")?, lamp: load("lamp")? };
        let window_fix = load("window")?;
        let far_fix = load("background")?;
        // what was painted or hidden in this photo's PSD since it was written
        let taken = retouch::collect(output, name)?;
        if !taken.is_empty() {
            println!("{name}: took in your changes to {}", taken.join(", "));
        }
        let wanted = o.psd || o.draft || segment::shared().is_some() || window_fix.is_some() || far_fix.is_some();
        // drafts are small: they work from the small copies of the layers
        let layers = wanted.then(|| if o.draft { cache::load_layers_small(cache_dir, name) } else { cache::load_layers(cache_dir, name) }).transpose()?;
        // the things in the room are found on a draft-sized copy, so drafts and full runs get the same masks
        let mut things = if let Some(seg) = segment::shared().filter(|_| layers.is_some()) {
            let base = color::from_lab(&lab);
            let base: img::Rgb = std::array::from_fn(|c| shrink(&base[c]));
            let store = cache_dir.join(format!("{name}.objects.png"));
            let looks = objects::looks(seg, &base, &store, &cache_dir.join(format!("{name}.base.bin")))?;
            let mut found = objects::find(&objects::shares(&looks, &base));
            if let Some(sam) = trace::shared() {
                let kept = cache_dir.join(format!("{name}.traced.png"));
                trace::refine(sam, &base, &mut found, &kept, &store)?;
            }
            objects::stone(&mut found, &base);
                objects::separate(&mut found, &base);
            Some(found)
        } else {
            anyhow::ensure!(!o.draft, "draft mode needs the room model");
            None
        };
        let mut items = None;
        // the objects' names and masks, for settings on single objects
        let mut named: Vec<(String, img::Plane)> = Vec::new();

        let (plain_img, out, regions, parts) = match layers {
            // put together from the exposures, so the masks can be anything
            Some(([room, balcony, background], mut far)) => {
                let mut m = window.clone();
                if let Some(fix) = &window_fix {
                    fix.apply(&mut m);
                }
                if let Some(fix) = &far_fix {
                    fix.apply(&mut far);
                }
                let room = under(finish::match_set(&room, meta.stats, target));
                let mut balcony = color::from_lab(&finish::match_set(&balcony, meta.stats, target));
                let mut background = color::from_lab(&finish::match_set(&background, meta.stats, target));
                styled(&mut balcony);
                styled(&mut background);
                let room_plain = color::from_lab(&room);
                if let Some(things) = &mut things {
                    // decided at draft size, then carried to this size
                    let (glass, room_small) = (shrink(&m), std::array::from_fn(|c| shrink(&room_plain[c])));
                    let painted = retouch::painted(output, name, glass.w, glass.h)?;
                    objects::repaint(things, &painted);
                    let cleared = objects::clear_glass(&glass, &room_small, things);
                    let removed = img::resize_linear(&glass.zip(&cleared, |a, b| a - b), m.w, m.h);
                    m = m.zip(&removed, |m, r| (m - r).clamp(0.0, 1.0));
                    let own = |layer: &str| painted.iter().find(|p| p.0 == layer).map(|p| img::resize_linear(&p.1, m.w, m.h));
                    items = own(retouch::BALCONY);
                    if let Some(windows) = own(retouch::WINDOWS) {
                        m = windows;
                    }
                }
                let (mut balcony, mut background) = (inside_glass(&balcony, &m), inside_glass(&background, &m));
                watch::step("5 window view", &balcony);
                objects::cool_view([&mut balcony, &mut background], &m);
                watch::step("6 window view, blue reduced", &balcony);
                let view: img::Rgb = std::array::from_fn(|c| {
                    let step = background[c].zip(&balcony[c], |b, n| b - n).zip(&far, |d, k| d * k);
                    balcony[c].zip(&step, |n, s| n + s)
                });
                let none = img::Plane::new(w, h, 0.0);
                let (room_done, regions) = finish::finish(room, &none, target_room, own_l, *tiled, &fix);
                let mix = |under: &img::Rgb| -> img::Rgb {
                    std::array::from_fn(|c| {
                        let step = view[c].zip(&under[c], |v, u| v - u).zip(&m, |d, k| d * k);
                        under[c].zip(&step, |u, s| u + s)
                    })
                };
                let behind = m.zip(&far, |m, f| m * f);
                (mix(&room_plain), mix(&room_done), regions, Some((room_done, balcony, m, background, behind, room_plain)))
            }
            None => {
                let lab = under(lab);
                let plain = color::from_lab(&lab);
                let (out, regions) = finish::finish(lab, &window, target_room, own_l, *tiled, &fix);
                (plain, out, regions, None)
            }
        };
        // things traced on request come after the detected ones
        let traced = live::added(output, name)?;
        let out = match things {
            None => out,
            Some(mut found) => {
                let folder = output.join("draft");
                objects::choose(&mut found, &folder.join("choices"), name)?;
                let glass = parts.as_ref().map_or(&regions.window, |p| &p.2);
                let mut flat = plain_img.clone();
                // a draft also keeps every object's picture, for its layered file
                let mut pictures: Vec<img::Rgb> = if o.draft { found.iter().map(|_| plain_img.clone()).collect() } else { Vec::new() };
                objects::correct(&plain_img, &out, glass, &found, &target_room, |n, rect, done, mask| {
                    objects::compose(&mut flat, &plain_img, rect, &done, &mask);
                    if watch::on() {
                        watch::step(&format!("7 cleaned {}", found[n].name), &flat);
                    }
                    if let Some(picture) = pictures.get_mut(n) {
                        for (into, part) in picture.iter_mut().zip(&done) {
                            rect.paste(part, into);
                        }
                    }
                });
                let t_stains = prof::span("stage stains and spill");
                objects::clear_stains(&mut flat, glass, &found, &target_room);
                objects::clear_spill(&mut flat, glass, &found, &target_room);
                drop(t_stains);
                let t_review = prof::span("stage review");
                watch::step("8 finished", &flat);
                review::measure(name, &flat, glass, &found);
                drop(t_review);
                live::keep_masks(cache_dir, name, &found)?;
                named = live::with_added(found.iter().map(|o| (o.name.clone(), o.mask.clone())).collect(), traced.clone());
                if !o.draft {
                    flat
                } else {
                    std::fs::create_dir_all(folder.join("psd"))?;
                    let preview = folder.join(format!("{name}.jpg"));
                    // the camera's own reflection is painted over, on a layer of its own so it can be switched off
                    let fringes = fringe::find(&flat, glass).filter(|_| !retouch::hidden(output, name, fringe::LAYER).unwrap_or(false));
                    if let Some(f) = &fringes {
                        flat = camera::lay(&flat, f);
                    }
                    let camera = camera_layer(output, name, &flat)?;
                    let camera_shown = !retouch::hidden(output, name, camera::LAYER)?;
                    if let Some(c) = camera.as_ref().filter(|_| camera_shown) {
                        flat = camera::lay(&flat, c);
                    }
                    probe::result(&flat);
                    live::keep(cache_dir, name, &format!("preview{tag}"), &flat, glass)?;
                    let unadjusted = (!own_values.untouched()).then(|| flat.clone());
                    flat = adjust::lay(gpu, &flat, Some(&plain_img), glass, &named, &own_values)?;
                    let adjusted = unadjusted.is_some().then(|| flat.clone());
                    io::save_jpeg(&preview, &flat, 90)?;
                    let view = parts.as_ref().map(|(_, balcony, _, background, behind, _)| -> img::Rgb {
                        std::array::from_fn(|c| {
                            let step = background[c].zip(&balcony[c], |b, n| b - n).zip(behind, |d, k| d * k);
                            balcony[c].zip(&step, |n, s| n + s)
                        })
                    });
                    let inside = parts.as_ref().map_or(&plain_img, |p| &p.5);
                    let mut layers = vec![psd::Layer { name: "room exposure", rgb: inside, mask: None, visible: true }];
                    // one mask for all windows, so the view is adjusted as one; over it one for the balcony things, to be
                    // painted by hand (the room model does not recognise furniture seen through glass)
                    let items = items.take().unwrap_or_else(|| img::Plane::new(glass.w, glass.h, 0.0));
                    let names = [format!("{} (paint this mask)", retouch::WINDOWS), format!("{} (paint this mask)", retouch::BALCONY)];
                    if let Some(view) = &view {
                        layers.push(psd::Layer { name: &names[0], rgb: view, mask: Some(glass), visible: true });
                        layers.push(psd::Layer { name: &names[1], rgb: view, mask: Some(&items), visible: true });
                    }
                    for (object, rgb) in found.iter().zip(&pictures) {
                        layers.push(psd::Layer { name: &object.name, rgb, mask: Some(&object.mask), visible: object.care != objects::Care::Keep });
                    }
                    if let Some((clean, m)) = &fringes {
                        layers.push(psd::Layer { name: fringe::LAYER, rgb: clean, mask: Some(m), visible: true });
                    }
                    if let Some((filled, m)) = &camera {
                        layers.push(psd::Layer { name: camera::LAYER, rgb: filled, mask: Some(m), visible: camera_shown });
                    }
                    if let Some(rgb) = &adjusted {
                        layers.push(psd::Layer { name: "your adjustments", rgb, mask: None, visible: true });
                    }
                    layers.push(psd::Layer { name: "old clean-up (compare)", rgb: &out, mask: None, visible: false });
                    psd::write(&folder.join("psd").join(format!("{name}.psd")), &flat, &layers)?;
                    let entries: Vec<retouch::Entry> = found.iter().map(|o| retouch::Entry { name: o.name.clone(), treatment: o.care.name() }).collect();
                    retouch::record(output, name, &entries, &taken)?;
                    recover::note_finished(name);
                    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
                    println!("[{n}/{}] draft {name}: {} objects in {:.1?}", work.len(), found.len(), t.elapsed());
                    return Ok(preview);
                }
            }
        };
        let glass = parts.as_ref().map_or(&regions.window, |p| &p.2);
        let t_edges = prof::span("stage fringe and camera");
        let out = match fringe::find(&out, glass) {
            Some(f) if !retouch::hidden(output, name, fringe::LAYER)? => camera::lay(&out, &f),
            _ => out,
        };
        let camera = camera_layer(output, name, &out)?;
        let camera_shown = !retouch::hidden(output, name, camera::LAYER)?;
        let out = match &camera {
            Some(c) if camera_shown => camera::lay(&out, c),
            _ => out,
        };
        drop(t_edges);
        let t_keep = prof::span("stage keep ready and preview");
        // kept so that a later change of settings only has to lay them on again, at full size and in the small preview
        live::keep(cache_dir, name, &format!("ready{tag}"), &out, glass)?;
        let small_glass = shrink(glass);
        live::keep(cache_dir, name, &format!("preview{tag}"), &std::array::from_fn(|c| shrink(&out[c])), &small_glass)?;
        drop(t_keep);
        if o.prepare {
            let n = count.fetch_add(1, Ordering::Relaxed) + 1;
            println!("[{n}/{}] finished {name} with {} in {:.1?}", work.len(), if chosen.is_empty() { "no profile" } else { &chosen }, t.elapsed());
            return Ok(PathBuf::new());
        }
        // the room as it was before the window view and the clean-ups, for the `original` setting
        let original = parts.as_ref().map_or(&plain_img, |p| &p.5);
        io::save_jpeg(&cache_dir.join(format!("{name}.plain.jpg")), original, 95)?;
        io::save_jpeg(&cache_dir.join(format!("{name}.plain.small.jpg")), &std::array::from_fn(|c| shrink(&original[c])), 95)?;
        let mut out = adjust::lay(gpu, &out, Some(original), glass, &named, &own_values)?;
        if own_values.windowed() {
            view::ensure(&gpu, &o.input, &set, cache_dir, name, glass, &named, &own_values)?;
            view::lay(&mut out, cache_dir, name, glass, &named, &own_values)?;
        }
        let out = adjust::crop(&out, own_values.crop);
        probe::result(&out);
        let preview = save("final_toggled", &out)?;
        if o.psd
            && let Some((room, balcony, m, background, behind, _)) = &parts
        {
            let folder = output.join("psd");
            std::fs::create_dir_all(&folder)?;
            let grey = |p: &img::Plane| -> img::Rgb { std::array::from_fn(|_| p.clone()) };
            let shown = [("mask: wall", &regions.wall), ("mask: bedding", &regions.bedding), ("mask: coloured", &regions.coloured), ("mask: lamp", &regions.lamp)];
            let greys: Vec<img::Rgb> = shown.iter().map(|s| grey(s.1)).collect();
            let mut layers = vec![
                psd::Layer { name: "room", rgb: room, mask: None, visible: true },
                psd::Layer { name: "balcony", rgb: balcony, mask: Some(m), visible: true },
                psd::Layer { name: "background", rgb: background, mask: Some(behind), visible: true },
            ];
            if let Some((filled, m)) = &camera {
                layers.push(psd::Layer { name: camera::LAYER, rgb: filled, mask: Some(m), visible: camera_shown });
            }
            layers.extend(shown.iter().zip(&greys).map(|(s, g)| psd::Layer { name: s.0, rgb: g, mask: None, visible: false }));
            psd::write(&folder.join(format!("{name}.psd")), &out, &layers)?;
        }
        if o.masks {
            let dir = output.join("masks");
            std::fs::create_dir_all(&dir)?;
            for (label, m) in [
                ("window", &regions.window),
                ("lamp", &regions.lamp),
                ("coloured", &regions.coloured),
                ("bedding", &regions.bedding),
                ("wall", &regions.wall),
                ("rest", &regions.rest),
            ] {
                io::save_mask(&dir.join(format!("{name}_{label}.png")), m)?;
            }
        }
        recover::note_finished(name);
        let n = count.fetch_add(1, Ordering::Relaxed) + 1;
        println!("[{n}/{}] finished {name}{} in {:.1?}", work.len(), if *tiled { " (tiled)" } else { "" }, t.elapsed());
        Ok(preview)
    });
    let mut previews = Vec::new();
    for ((p, _), r) in work.iter().zip(written) {
        match r {
            Ok(preview) => previews.push(preview),
            Err(e) => failed.push(format!("{}: {e:#}", p.0)),
        }
    }
    prof::report();
    if let Some(list) = review::text().filter(|_| !o.prepare) {
        std::fs::write(output.join("review.txt"), &list)?;
        println!("{}", list.lines().next().unwrap_or_default());
    }
    let kind = if o.draft { "draft" } else { "final_toggled" };
    if o.only.is_empty() && !o.prepare {
        contact_sheet(&previews, &output.join(kind).join("contact_sheet.jpg"))?;
    }
    println!("{} photos in {:.0?} -> {}", previews.len(), start.elapsed(), output.display());
    if !failed.is_empty() {
        bail!("{} failed:\n{}", failed.len(), failed.join("\n"));
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if let [cmd, model, input, out] = a.as_slice()
        && cmd == "segment"
    {
        return segment::survey(model.as_ref(), input.as_ref(), out.as_ref());
    }
    if a.len() == 1 && a[0] == "serve" {
        return serve();
    }
    // no arguments (a double click) or `gui`: the step-by-step page. A project file given alone opens it there too.
    let page = match a.as_slice() {
        [] => Some(None),
        [cmd] if cmd == "gui" => Some(None),
        [cmd, at] if cmd == "open" => Some(Some(at)),
        [file] if Path::new(file).extension().is_some_and(|e| e == project::EXTENSION) => Some(Some(file)),
        _ => None,
    };
    if let Some(at) = page {
        let opened = open_gui(at.map(Path::new));
        // started by a double click, the window closes with the program: leave the reason on screen
        if let Err(e) = &opened {
            println!("{e:#}\nPress Enter to close.");
            let _ = std::io::stdin().read_line(&mut String::new());
        }
        return opened;
    }
    if let [cmd, at] = a.as_slice()
        && cmd == "project"
    {
        let (file, sets) = project::update(Path::new(at))?;
        println!("{}: {} sets", file.display(), sets.len());
        return Ok(());
    }
    if let [cmd, input, output, name] = a.as_slice()
        && cmd == "style"
    {
        println!("{} photos -> {output}", style::folder_to(Path::new(input), Path::new(output), name)?);
        return Ok(());
    }
    match a.first().map(String::as_str) {
        Some("live") => return recover::after(live_window(a[1..].to_vec()), &a, None),
        Some("full") => return recover::after(full_size(a[1..].to_vec()), &a, Some(recover::TRIES)),
        Some("mcp") => {
            let args = a[1..].to_vec();
            let o = options(args.clone())?;
            let cache = o.cache.clone().unwrap_or_else(|| o.output.join("_cache"));
            let mut full = vec!["full".to_string()];
            full.extend(args);
            return recover::after(mcp::Server { output: o.output, cache, full }.serve(), &a, None);
        }
        _ => {}
    }
    let o = options(a.clone())?;
    recover::after(start(&o), &a, Some(recover::TRIES))
}

/// The full-size photo of the one name given by `--only`: its settings laid on the finished full-size picture when the
/// preview is no newer than that, and otherwise made through the whole pipeline.
fn full_size(args: Vec<String>) -> Result<()> {
    let mut o = options(args)?;
    let [name] = o.only.as_slice() else { bail!("name one photo with --only") };
    let cache = o.cache.clone().unwrap_or_else(|| o.output.join("_cache"));
    let settings = adjust::load(&o.output, name)?;
    let mut settings = settings;
    settings.look.style = settings.look.style.take().or_else(|| o.style.clone());
    let tag = style::tag(if settings.look.early { settings.look.style.as_deref().unwrap_or_default() } else { "" })?;
    if live::prepared(&cache, name, &tag) {
        let gpu = gpu::init()?;
        let (picture, glass) = cache::read_picture(&cache.join(format!("{name}.ready{tag}.bin")))?;
        let original = settings.restores().then(|| adjust::original(&cache, name, false)).transpose()?;
        let masks = live::masks(&cache, &o.output, name)?;
        let mut out = adjust::lay(gpu, &picture, original.as_ref(), &glass, &masks, &settings)?;
        if settings.windowed() {
            let config = match &o.config { Some(c) => c.clone(), None => find_config()? };
            view::ensure(gpu, &o.input, &settings::Settings::load(&config, &o.lamps)?, &cache, name, &glass, &masks, &settings)?;
            view::lay(&mut out, &cache, name, &glass, &masks, &settings)?;
        }
        let folder = o.output.join("final_toggled");
        std::fs::create_dir_all(&folder)?;
        return io::save_jpeg(&folder.join(format!("{name}.jpg")), &adjust::crop(&out, settings.crop), 95);
    }
    o.draft = false;
    start(&o)
}

/// The sliders over one output folder.
fn live_window(args: Vec<String>) -> Result<()> {
    let o = options(args.clone())?;
    let mut app = gui::App::new(false);
    // options are passed on to what the page starts; the two folders are not options
    let mut rest = args.into_iter();
    while let Some(a) = rest.next() {
        if ["--cache", "--config", "--lamps", "--jobs", "--style"].contains(&a.as_str()) {
            app.extra.push(a);
            app.extra.extend(rest.next());
        }
    }
    app.choose(o.input, o.output, o.cache);
    let listener = std::net::TcpListener::bind(live::PAGE).context("another hdr-rs window is already open")?;
    live::serve(app, listener)
}

fn browser(page: &str) {
    let _ = std::process::Command::new("cmd").args(["/c", "start", "", page]).status();
}

/// The step-by-step page, opened in the browser; with a project, its sets are listed.
fn open_gui(project: Option<&Path>) -> Result<()> {
    let mut page = format!("http://{}", live::PAGE);
    if let Some(at) = project {
        let at = std::path::absolute(at)?;
        let encoded: String = at.to_string_lossy().bytes().map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
        page = format!("{page}/?project={encoded}");
    }
    // already running: show it rather than fail
    let Ok(listener) = std::net::TcpListener::bind(live::PAGE) else {
        browser(&page);
        return Ok(());
    };
    // the port is taken, so the browser will be answered once serving starts
    if std::env::var_os("HDR_NO_BROWSER").is_none() {
        browser(&page);
    }
    recover::after(live::serve(gui::App::new(true), listener), &["gui".to_string()], None)
}

/// A line cut into arguments at spaces, except inside double quotes. Backslashes are left alone (Windows paths).
fn words(line: &str) -> Vec<String> {
    let (mut all, mut one, mut quoted, mut any) = (Vec::new(), String::new(), false, false);
    for c in line.trim_start_matches('\u{feff}').chars() {
        if c == '"' {
            (quoted, any) = (!quoted, true);
        } else if c.is_whitespace() && !quoted {
            if any {
                all.push(std::mem::take(&mut one));
                any = false;
            }
        } else {
            one.push(c);
            any = true;
        }
    }
    if any {
        all.push(one);
    }
    all
}

/// Stay open and do one run per line of input. The GPU and the models are loaded once and kept; photos are read from
/// the output folder's cache as usual.
fn serve() -> Result<()> {
    use std::io::Write;
    println!("ready");
    for line in std::io::stdin().lines() {
        let args = words(&line?);
        if args.is_empty() {
            continue;
        }
        if args == ["quit"] {
            break;
        }
        let t = Instant::now();
        // after a reset this process has no working card left: each further line is run by a new one
        let run = || {
            if !gpu::lost() {
                let done = options(args.clone()).and_then(|o| start(&o));
                if done.is_ok() || !gpu::lost() {
                    return done;
                }
            }
            anyhow::ensure!(recover::again(&args)?.success(), "failed after a graphics reset");
            Ok(())
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
            Ok(Ok(())) => println!("done in {:.1?}", t.elapsed()),
            Ok(Err(e)) => println!("failed: {e:#}"),
            Err(_) => println!("failed: crashed"),
        }
        std::io::stdout().flush()?;
    }
    Ok(())
}

fn start(o: &Options) -> Result<()> {
    probe::set(&o.probe);
    // inputs are read-only: refuse an output inside them before anything is created
    let input = o.input.canonicalize().with_context(|| format!("open {}", o.input.display()))?;
    let target = std::path::absolute(&o.output)?;
    let existing = target.ancestors().find_map(|a| a.canonicalize().ok()).context("output drive not found")?;
    if existing.starts_with(&input) || target.starts_with(&o.input) {
        bail!("the output folder must not be inside the input folder");
    }
    std::fs::create_dir_all(&o.output)?;
    // the note a project file finds this set by
    project::record(&input, &o.output)?;
    let config = match &o.config {
        Some(c) => c.clone(),
        None => find_config()?,
    };
    let cache_dir = o.cache.clone().unwrap_or_else(|| o.output.join("_cache"));
    run(o, &config, &cache_dir)
}

/// The camera-removal layer of a photo, with the user's own mask for it where they painted one.
fn camera_layer(output: &std::path::Path, name: &str, picture: &img::Rgb) -> anyhow::Result<Option<(img::Rgb, img::Plane)>> {
    let painted = retouch::painted(output, name, picture[0].w, picture[0].h)?;
    let own = painted.into_iter().find(|p| p.0 == camera::LAYER).map(|p| p.1);
    Ok(camera::layer(picture, own))
}

#[cfg(test)]
mod serve_tests {
    #[test]
    fn a_line_is_cut_like_a_command_line() {
        assert_eq!(super::words(r#""D:\a b" out  --only "(1),(2)" "#), ["D:\\a b", "out", "--only", "(1),(2)"]);
    }
}
