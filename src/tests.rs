//! End-to-end check on drawn brackets (no photos): a room with a lit wall, a bright window, a dark sofa and a bed.

use crate::img::Plane;
use std::path::Path;

const W: usize = 1800;
const H: usize = 1200;

/// Scene light (linear, 1.0 = clipping at 0 EV).
fn scene(x: usize, y: usize) -> [f32; 3] {
    let (fx, fy) = (x as f32 / W as f32, y as f32 / H as f32);
    let n = ((x * 7919 + y * 104729) % 101) as f32 / 101.0 - 0.5;
    let within = |x0: f32, y0: f32, x1: f32, y1: f32| fx > x0 && fx < x1 && fy > y0 && fy < y1;
    let base = if within(0.56, 0.18, 0.86, 0.55) {
        if fy > 0.42 { [1.8, 1.8, 1.6] } else { [3.6, 4.6, 6.0] } // view: building under sky
    } else if within(0.545, 0.165, 0.875, 0.565) {
        [0.10, 0.10, 0.10] // frame
    } else if within(0.08, 0.55, 0.36, 0.80) {
        [0.02, 0.05, 0.16] // blue sofa
    } else if within(0.45, 0.72, 0.95, 0.96) {
        let fold = 1.0 + 0.12 * (fx * 90.0 + (fy * 40.0).sin() * 3.0).sin();
        [0.36 * fold, 0.39 * fold, 0.46 * fold] // bedding in blue-ish light
    } else if fy > 0.78 {
        [0.09, 0.07, 0.05] // floor
    } else if within(0.20, 0.20, 0.24, 0.24) {
        [9.0, 8.4, 7.2] // lamp
    } else {
        let shade = 1.0 - 0.25 * fx;
        [0.34 * shade, 0.32 * shade, 0.29 * shade] // warm wall
    };
    base.map(|v| v * (1.0 + 0.03 * n))
}

#[test]
fn drawn_bracket_runs_end_to_end() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("selftest");
    let _ = std::fs::remove_dir_all(&root);
    let (input, output) = (root.join("in"), root.join("out"));
    std::fs::create_dir_all(&input).unwrap();
    let gpu = crate::gpu::Gpu::new().unwrap();
    let set = crate::settings::Settings::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config"), "clean").unwrap();
    let mut shots = Vec::new();
    for (i, ev) in [-4.0f32, -2.0, 0.0, 2.0, 4.0].into_iter().enumerate() {
        let im = image::RgbImage::from_fn(W as u32, H as u32, |x, y| {
            image::Rgb(scene(x as usize, y as usize).map(|v| (crate::color::encode((v * 2f32.powf(ev)).min(1.0)) * 255.0 + 0.5) as u8))
        });
        let path = input.join(format!("drawn_{i}.jpg"));
        im.save(&path).unwrap();
        shots.push(crate::io::Shot::synthetic(path, ev));
    }
    let d = crate::develop(&gpu, crate::merge::merge(&gpu, &shots).unwrap(), &shots, &set, false).unwrap();
    let (rgb, window, g) = (d.rgb, d.window, d.geometry);
    let at = |p: &Plane, fx: f32, fy: f32| p.d[(fy * p.h as f32) as usize * p.w + (fx * p.w as f32) as usize];
    assert!(rgb.iter().all(|p| p.d.iter().all(|v| v.is_finite() && (-0.001..=1.001).contains(v))), "values outside 0..1");
    assert!(at(&window, 0.71, 0.30) > 0.5, "window not found: {}", at(&window, 0.71, 0.30));
    assert!(at(&window, 0.30, 0.40) < 0.1, "wall taken for a window");
    let stats = crate::finish::set_stats(&rgb);
    let lab = crate::finish::match_set(&rgb, stats, stats);
    let room = crate::finish::RoomTarget { a: 0.0, b: 0.15, l: None };
    let (out, r) = crate::finish::finish(lab, &window, room, None, false, &Default::default());
    for i in (0..r.rest.d.len()).step_by(997) {
        let sum = r.window.d[i] + r.lamp.d[i] + r.coloured.d[i] + r.bedding.d[i] + r.wall.d[i] + r.rest.d[i];
        assert!((sum - 1.0).abs() < 1e-3, "masks do not add up: {sum}");
    }
    std::fs::create_dir_all(&output).unwrap();
    crate::io::save_jpeg(&output.join("developed.jpg"), &rgb, 92).unwrap();
    crate::io::save_jpeg(&output.join("finished.jpg"), &out, 92).unwrap();
    for (label, m) in [("window", &r.window), ("lamp", &r.lamp), ("coloured", &r.coloured), ("bedding", &r.bedding), ("wall", &r.wall)] {
        crate::io::save_mask(&output.join(format!("mask_{label}.png")), m).unwrap();
    }
    println!(
        "geometry {g:?}\nwall {:.2} bedding {:.2} sofa {:.2} window {:.2}",
        at(&r.wall, 0.40, 0.40),
        at(&r.bedding, 0.70, 0.84),
        at(&r.coloured, 0.22, 0.67),
        at(&r.window, 0.71, 0.30)
    );
}

/// Drawn vertical stripes seen through a tilted camera must come out vertical again.
#[test]
fn straightening_removes_a_known_tilt() {
    let gpu = crate::gpu::Gpu::new().unwrap();
    for (lean, converge) in [(0.04f32, 0.0f32), (-0.04, 0.0), (0.0, 0.06), (0.0, -0.06)] {
        // edges at x = x0 + (lean + converge * side) * (y - centre)
        let draw = |x: usize, y: usize| {
            let (dx, dy) = (x as f32 - W as f32 / 2.0, y as f32 - H as f32 / 2.0);
            let straight = (dx - lean * dy) / (1.0 + converge * dy / H as f32 * 2.0);
            if ((straight + 4000.0) as usize / 150) % 2 == 0 { 0.2 } else { 0.8 }
        };
        let mut img: crate::img::Rgb = std::array::from_fn(|_| Plane::from_fn(W, H, draw));
        let mut mask = Plane::new(W, H, 0.0);
        let mut g = crate::geometry::estimate(&img, 16.0, &[]);
        crate::geometry::apply(&gpu, &mut img, &mut mask, 16.0, &[], &mut g).unwrap();
        let left = crate::geometry::estimate(&img, 16.0, &[]);
        println!("lean {lean} converge {converge}: {g:?} then {left:?}");
        assert!(left.pitch.abs() < 0.008 && left.roll.abs() < 0.008, "still tilted after correction: {left:?}");
    }
}

#[test]
fn gpu_filters_match_the_cpu() {
    use crate::img::*;
    let p = Plane::from_fn(1200, 800, |x, y| ((x * 7 + y * 13) % 97) as f32 / 97.0 + ((x / 90 + y / 70) % 2) as f32);
    let run = || {
        [
            gauss(&p, 5.0),
            box_mean(&p, 12),
            dilate(&p, &Elem::rect(9, 21)),
            erode(&p, &Elem::ellipse(13)),
            dilate(&p, &Elem::ellipse(17)),
        ]
    };
    let cpu = run(); // nothing has started the shared GPU yet
    crate::gpu::init().unwrap();
    let gpu = run();
    for (i, (a, b)) in cpu.iter().zip(&gpu).enumerate() {
        let worst = a.d.iter().zip(&b.d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 2e-5, "filter {i} differs by {worst}");
    }
}

/// The sliding pass must give exactly the extremes a direct search gives, at every window position and at the borders.
#[test]
fn morphology_matches_a_direct_search() {
    use crate::img::{dilate, erode, Elem, Plane};
    let (w, h) = (97, 61);
    let p = Plane::from_fn(w, h, |x, y| ((x * 31 + y * 17) % 101) as f32 / 101.0);
    for (ew, eh) in [(1, 1), (4, 3), (9, 9), (31, 11), (7, 200), (250, 5)] {
        let (ax, ay) = ((ew / 2) as isize, (eh / 2) as isize);
        for max in [true, false] {
            let got = if max { dilate(&p, &Elem::rect(ew, eh)) } else { erode(&p, &Elem::rect(ew, eh)) };
            for y in 0..h as isize {
                for x in 0..w as isize {
                    let mut want = if max { f32::MIN } else { f32::MAX };
                    for sy in (y - ay).max(0)..(y - ay + eh as isize).min(h as isize) {
                        for sx in (x - ax).max(0)..(x - ax + ew as isize).min(w as isize) {
                            let v = p.d[sy as usize * w + sx as usize];
                            want = if max { want.max(v) } else { want.min(v) };
                        }
                    }
                    assert_eq!(got.d[y as usize * w + x as usize], want, "{ew}x{eh} max={max} at {x},{y}");
                }
            }
        }
    }
}

/// The merge on the graphics card against the same sums worked out here, with and without a shift.
#[test]
fn gpu_merge_matches_the_cpu() {
    let (w, h) = (640, 424);
    let gpu = crate::gpu::Gpu::new().unwrap();
    let frame = |k: usize| -> [Vec<f32>; 3] { std::array::from_fn(|c| (0..w * h).map(|i| ((i * (7 + k) + c * 31) % 101) as f32 / 101.0).collect()) };
    let gains = [4.0f32, 1.0];
    // one whole-pixel shift to the right, in the map's half-width units
    let shift = [1.0, 0.0, 2.0 / w as f64, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for map in [None, Some(shift)] {
        let merger = gpu.merger(w, h);
        let (a, b) = (frame(0), frame(1));
        merger.add([&a[0], &a[1], &a[2]], gains[0], true, None).unwrap();
        merger.add([&b[0], &b[1], &b[2]], gains[1], false, map).unwrap();
        let out = merger.finish().unwrap();
        let weight = |f: &[Vec<f32>; 3], i: usize| {
            let m = f[0][i].max(f[1][i]).max(f[2][i]);
            ((m - 0.01) / 0.05).clamp(0.0, 1.0) * ((0.93 - m) / 0.10).clamp(0.0, 1.0) * (0.2 + f[1][i])
        };
        for y in 1..h - 1 {
            for x in 1..w - 2 {
                let i = y * w + x;
                let j = if map.is_some() { i + 1 } else { i };
                let (wa, wb) = (weight(&a, i).max(1e-3), weight(&b, j));
                for c in 0..3 {
                    let want = (a[c][i] * gains[0] * wa + b[c][j] * gains[1] * wb) / (wa + wb).max(1e-6);
                    assert!((out[c * w * h + i] - want).abs() < 2e-3 * want.max(1.0), "{x},{y},{c}: {} for {want}", out[c * w * h + i]);
                }
            }
        }
    }
}

/// Drawn brackets with camera exposure data, to run the whole program on by hand (with the models, which the tests
/// leave out): `cargo test --release smoke -- --ignored`, then run hdr-rs on target/smoke/in.
#[test]
#[ignore]
fn write_smoke_brackets() {
    // a 24 MP level picture, and an upright one of another size and shape
    write_drawn("in", 6000, 4000);
    write_drawn("in_portrait", 2304, 4096);
}

fn write_drawn(name: &str, w: u32, h: u32) {
    use image::ImageEncoder;
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("smoke").join(name);
    std::fs::create_dir_all(&folder).unwrap();
    for (i, ev) in [-4i32, -2, 0, 2, 4].into_iter().enumerate() {
        let im = image::RgbImage::from_fn(w, h, |x, y| {
            let (sx, sy) = (x as usize * W / w as usize, y as usize * H / h as usize);
            image::Rgb(scene(sx, sy).map(|v| (crate::color::encode((v * 2f32.powi(ev)).min(1.0)) * 255.0 + 0.5) as u8))
        });
        // TIFF header, one entry pointing to the camera block, which holds the exposure compensation
        let mut exif: Vec<u8> = b"II*\0".to_vec();
        let put16 = |d: &mut Vec<u8>, v: u16| d.extend(v.to_le_bytes());
        let put32 = |d: &mut Vec<u8>, v: u32| d.extend(v.to_le_bytes());
        put32(&mut exif, 8);
        put16(&mut exif, 1);
        put16(&mut exif, 0x8769);
        put16(&mut exif, 4);
        put32(&mut exif, 1);
        put32(&mut exif, 26);
        put32(&mut exif, 0);
        put16(&mut exif, 1);
        put16(&mut exif, 0x9204);
        put16(&mut exif, 10);
        put32(&mut exif, 1);
        put32(&mut exif, 44);
        put32(&mut exif, 0);
        put32(&mut exif, ev as u32);
        put32(&mut exif, 1);
        let file = std::fs::File::create(folder.join(format!("drawn_{i}.jpg"))).unwrap();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(file), 95);
        encoder.set_exif_metadata(exif).unwrap();
        encoder.encode_image(&im).unwrap();
    }
}

/// Times of the processor work that dominates a full-size photo, on a drawn 24 MP plane:
/// `cargo test --release --offline bench_cpu -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_cpu() {
    use crate::img::{self, Plane};
    let (w, h) = (6000, 4000);
    let p = Plane::from_fn(w, h, |x, y| ((x * 7 + y * 13) % 251) as f32 / 251.0);
    let q = p.map(|v| 1.0 - v);
    let rgb: img::Rgb = [p.clone(), q.clone(), p.clone()];
    let out = std::env::temp_dir().join("hdr_bench.jpg");
    let time = |name: &str, f: &dyn Fn()| {
        let t = std::time::Instant::now();
        for _ in 0..3 {
            f();
        }
        println!("{name:14} {:8.0} ms", t.elapsed().as_secs_f64() * 1000.0 / 3.0);
    };
    time("gauss 3", &|| drop(img::gauss(&p, 3.0)));
    time("gauss 60", &|| drop(img::gauss(&p, 60.0)));
    time("box_mean", &|| drop(img::box_mean(&p, 40)));
    time("guided_up", &|| drop(img::guided_up(&p, &q, 12, 1e-3)));
    time("to_lab", &|| drop(crate::color::to_lab(&rgb)));
    time("from_lab", &|| drop(crate::color::from_lab(&rgb)));
    time("percentile", &|| drop(img::percentile(&p.d, 50.0)));
    time("save jpeg", &|| crate::io::save_jpeg(&out, &rgb, 95).unwrap());
    std::fs::remove_file(&out).ok();
}

/// The enhance step of one layer on a drawn 24 MP picture with a window, broken down by filter:
/// `HDR_TIMING=1 cargo test --release --offline bench_enhance -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_enhance() {
    use crate::img::{self, Plane};
    let (w, h) = (6000, 4000);
    let set = crate::settings::Settings::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config"), "").unwrap();
    // blocks of different lightness and colour with fine grain, and one window
    let rgb: img::Rgb = std::array::from_fn(|c| Plane::from_fn(w, h, |x, y| {
        let block = ((x / 500 + y / 400 * 3 + c * 2) % 7) as f32 / 8.0;
        (0.1 + block + ((x * 7 + y * 13) % 17) as f32 / 400.0).min(1.0)
    }));
    let glass = Plane::from_fn(w, h, |x, y| ((2000..3200).contains(&x) && (800..2200).contains(&y)) as u8 as f32);
    let t = std::time::Instant::now();
    drop(crate::enhance::enhance(rgb, &glass, &set, None));
    println!("enhance        {:8.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    crate::prof::report();
}
