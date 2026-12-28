//! Room segmentation: what each part of a picture is (window, door, floor, curtain, bed ...), from a model trained
//! on ADE20K: EoMT-L (`eomt.rs`) or SegFormer-B2. The model is a separate folder, so it can be replaced or left out.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::segformer::{Config, SemanticSegmentationModel};
use std::path::Path;

use crate::img::Plane;

/// ADE20K classes.
pub const CLASSES: usize = 150;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The folders in `models` a room model is looked for in, the first one found is used.
pub const FOLDERS: [&str; 2] = ["room-segmenter", "room-eomt-large"];

pub enum Segmenter {
    /// SegFormer, and the same network on the graphics card, when there is one.
    SegFormer(Box<SemanticSegmentationModel>, Option<crate::segment_gpu::Network>),
    Eomt(Box<crate::eomt::Eomt>),
}

impl Segmenter {
    pub fn load(dir: &Path) -> Result<Segmenter> {
        let text = std::fs::read_to_string(dir.join("config.json")).context("segmenter config.json")?;
        let kind: serde_json::Value = serde_json::from_str(&text)?;
        if kind["model_type"] == "eomt" {
            return Ok(Segmenter::Eomt(Box::new(crate::eomt::Eomt::load(dir)?)));
        }
        let config: Config = serde_json::from_str(&text)?;
        // SAFETY: the weights file is only read, and nothing changes it while the program runs.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &Device::Cpu)? };
        let card = crate::gpu::shared().and_then(|gpu| {
            crate::segment_gpu::Network::load(gpu, config.clone(), dir).map_err(|e| eprintln!("room model stays on the processor: {e:#}")).ok()
        });
        Ok(Segmenter::SegFormer(Box::new(SemanticSegmentationModel::new(&config, CLASSES, vb)?), card))
    }

    /// Class probabilities for a display-encoded picture (values 0..1) given at `w` x `h`, both multiples of 32.
    /// The planes come back at a quarter of that size.
    pub fn probabilities(&self, r: &[f32], g: &[f32], b: &[f32], w: usize, h: usize) -> Result<Vec<Plane>> {
        if let Segmenter::SegFormer(_, Some(card)) = self {
            let pixels: Vec<f32> = (0..w * h).flat_map(|i| [(r[i] - MEAN[0]) / STD[0], (g[i] - MEAN[1]) / STD[1], (b[i] - MEAN[2]) / STD[2]]).collect();
            match card.run_picture(&pixels, w, h, CLASSES) {
                Ok((ow, oh, flat)) => return Ok((0..CLASSES).map(|c| Plane { w: ow, h: oh, d: (0..ow * oh).map(|i| flat[i * CLASSES + c]).collect() }).collect()),
                Err(e) => eprintln!("room model failed on the graphics card, using the processor: {e:#}"),
            }
        }
        self.run(r, g, b, w, h, false)
    }

    #[cfg(test)]
    fn on_card(&self) -> bool {
        match self {
            Segmenter::SegFormer(_, card) => card.is_some(),
            Segmenter::Eomt(model) => model.on_card(),
        }
    }

    #[cfg(test)]
    fn on_processor(&self, r: &[f32], g: &[f32], b: &[f32], w: usize, h: usize) -> Result<Vec<Plane>> {
        self.run(r, g, b, w, h, true)
    }

    /// Without the card for SegFormer; for EoMT the card is used unless `processor` asks otherwise.
    fn run(&self, r: &[f32], g: &[f32], b: &[f32], w: usize, h: usize, processor: bool) -> Result<Vec<Plane>> {
        let model = match self {
            Segmenter::SegFormer(model, _) => model,
            Segmenter::Eomt(model) => {
                let plane = |v: &[f32], c: usize| Plane { w, h, d: v.iter().map(|&v| (v - MEAN[c]) / STD[c]).collect() };
                return model.probabilities([plane(r, 0), plane(g, 1), plane(b, 2)], processor);
            }
        };
        let mut data = Vec::with_capacity(3 * w * h);
        for (c, plane) in [r, g, b].into_iter().enumerate() {
            data.extend(plane.iter().map(|&v| (v - MEAN[c]) / STD[c]));
        }
        let x = Tensor::from_vec(data, (1, 3, h, w), &Device::Cpu)?;
        let logits = model.forward(&x)?;
        let p = candle_nn::ops::softmax(&logits, 1)?;
        let (_, n, oh, ow) = p.dims4()?;
        let flat: Vec<f32> = p.flatten_all()?.to_vec1()?;
        Ok((0..n).map(|c| Plane { w: ow, h: oh, d: flat[c * ow * oh..(c + 1) * ow * oh].to_vec() }).collect())
    }
}

/// Diagnostic: `hdr-rs segment <model dir> <picture dir> <out dir>` writes, per picture, the winning class of
/// each place (`<name>.label.png`, value = ADE20K index).
pub fn survey(model: &Path, input: &Path, out: &Path) -> Result<()> {
    let seg = Segmenter::load(model)?;
    std::fs::create_dir_all(out)?;
    let (w, h) = (960usize, 640usize);
    for entry in std::fs::read_dir(input)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| !e.eq_ignore_ascii_case("jpg")) {
            continue;
        }
        let t = std::time::Instant::now();
        let img = image::open(&path)?.resize_exact(w as u32, h as u32, image::imageops::FilterType::Triangle).to_rgb8();
        let channel = |c: usize| img.pixels().map(|p| p.0[c] as f32 / 255.0).collect::<Vec<f32>>();
        let p = seg.probabilities(&channel(0), &channel(1), &channel(2), w, h)?;
        let (pw, ph) = (p[0].w, p[0].h);
        let label: Vec<u8> =
            (0..pw * ph).map(|i| (0..CLASSES).max_by(|&a, &b| p[a].d[i].total_cmp(&p[b].d[i])).unwrap() as u8).collect();
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        image::save_buffer(out.join(format!("{name}.label.png")), &label, pw as u32, ph as u32, image::ColorType::L8)?;
        println!("{name}: {:.1}s", t.elapsed().as_secs_f32());
    }
    Ok(())
}

/// The model, loaded once, from `HDR_SEGMENTER` or one of `FOLDERS` in `models` beside or above the program.
/// None when there is no model folder; the brightness-only window mask is used then.
pub fn shared() -> Option<&'static Segmenter> {
    static ONE: std::sync::OnceLock<Option<Segmenter>> = std::sync::OnceLock::new();
    ONE.get_or_init(|| {
        // unit tests draw their own scenes, which a model trained on photographs does not know
        let beside = std::env::current_exe().ok().filter(|_| !cfg!(test)).and_then(|exe| {
            // the nearest `models` folder decides, so a copy inside another project uses its own
            exe.ancestors().skip(1).find_map(|a| FOLDERS.iter().map(|name| a.join("models").join(name)).find(|d| d.join("model.safetensors").is_file()))
        });
        let dir = std::env::var_os("HDR_SEGMENTER").map(std::path::PathBuf::from).or(beside)?;
        Segmenter::load(&dir).map_err(|e| eprintln!("room segmenter not used: {e:#}")).ok()
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same for EoMT. `cargo test --release --offline eomt_card -- --ignored --nocapture` (slow on the processor).
    #[test]
    #[ignore]
    fn eomt_card_agrees_with_the_processor() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("room-eomt-large");
        crate::gpu::init().unwrap();
        let seg = Segmenter::load(&dir).unwrap();
        let (w, h) = (960, 640);
        let plane = |k: usize| -> Vec<f32> { (0..w * h).map(|i| (((i % w) / 131 + (i / w) / 97 * k) % 5) as f32 / 5.0 + ((i * (k + 3)) % 17) as f32 / 200.0).collect() };
        let (r, g, b) = (plane(1), plane(2), plane(3));
        assert!(seg.on_card());
        for _ in 0..2 {
            let t = std::time::Instant::now();
            seg.probabilities(&r, &g, &b, w, h).unwrap();
            println!("one look on the card: {:.1} s", t.elapsed().as_secs_f32());
        }
        let (card, reference) = (seg.probabilities(&r, &g, &b, w, h).unwrap(), seg.on_processor(&r, &g, &b, w, h).unwrap());
        let worst = card.iter().zip(&reference).flat_map(|(a, b)| a.d.iter().zip(&b.d).map(|(a, b)| (a - b).abs())).fold(0.0, f32::max);
        println!("largest difference: {worst}");
        assert!(worst < 1e-2, "probabilities differ by {worst}");
    }

    /// The card must give what the reference code gives. Skipped where the model is not installed.
    #[test]
    fn the_card_agrees_with_the_processor() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models").join("room-segmenter");
        if !dir.join("model.safetensors").is_file() {
            return;
        }
        crate::gpu::init().unwrap();
        let seg = Segmenter::load(&dir).unwrap();
        let (w, h) = (288, 192);
        let plane = |k: usize| -> Vec<f32> { (0..w * h).map(|i| (((i % w) / 31 + (i / w) / 23 * k) % 5) as f32 / 5.0 + ((i * (k + 3)) % 17) as f32 / 200.0).collect() };
        let (r, g, b) = (plane(1), plane(2), plane(3));
        let (card, reference) = (seg.probabilities(&r, &g, &b, w, h).unwrap(), seg.on_processor(&r, &g, &b, w, h).unwrap());
        assert!(seg.on_card());
        let worst = card.iter().zip(&reference).flat_map(|(a, b)| a.d.iter().zip(&b.d).map(|(a, b)| (a - b).abs())).fold(0.0, f32::max);
        assert!(worst < 2e-3, "probabilities differ by {worst}");
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// `cargo test --release --offline bench_models -- --ignored --nocapture`: how long one look of each model takes.
    #[test]
    #[ignore]
    fn bench_models() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let gpu = crate::gpu::init().unwrap();
        let seg = Segmenter::load(&root.join("room-segmenter")).unwrap();
        let (w, h) = (960, 640);
        let p: Vec<f32> = (0..w * h).map(|i| (i % 251) as f32 / 251.0).collect();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            seg.probabilities(&p, &p, &p, w, h).unwrap();
            println!("room model, one look on the card: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
        }
        let enc = crate::trace_gpu::Encoder::load(gpu, &root.join("mask-tracer").join("mobile_sam-tiny-vitt.safetensors")).unwrap();
        let data: Vec<f32> = (0..3 * 1024 * 683).map(|i| (i % 251) as f32).collect();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            enc.features(&data, 1024, 683).unwrap();
            println!("tracer picture reader on the card: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
        }
    }
}
