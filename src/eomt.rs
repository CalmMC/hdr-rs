//! The room model EoMT-L (a DINOv2 vision transformer with 100 queries), trained on ADE20K. The 24 layers run on
//! the graphics card with the operations of `segment_gpu`, or on the processor when there is no card. The small
//! head that turns queries into masks always runs on the processor.

use crate::img::{resize_area, resize_linear, Plane};
use crate::segment::CLASSES;
use crate::segment_gpu::Network;
use anyhow::Result;
use candle_core::{safetensors::MmapedSafetensors, DType, Device, Tensor, D};
use candle_nn::{ops::softmax, Linear, Module, VarBuilder};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const SIDE: usize = 512;
const PATCH: usize = 16;
const GRID: usize = SIDE / PATCH;
const C: usize = 1024;
const HEADS: usize = 16;
const LAYERS: usize = 24;
const QUERY_LAYERS: usize = 4; // the queries join before these last layers
const QUERIES: usize = 100;
const PREFIX: usize = 5; // class token and four registers
const EPS: f64 = 1e-6;

struct Norm(Tensor, Tensor);

impl Norm {
    fn load(vb: VarBuilder) -> Result<Norm> {
        Ok(Norm(vb.get(C, "weight")?, vb.get(C, "bias")?))
    }
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let var = x.sqr()?.mean_keepdim(D::Minus1)?;
        let x = x.broadcast_div(&(var + EPS)?.sqrt()?)?;
        Ok(x.broadcast_mul(&self.0)?.broadcast_add(&self.1)?)
    }
}

/// One layer on the processor.
struct Layer {
    norm1: Norm,
    norm2: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    scale1: Tensor,
    scale2: Tensor,
    fc1: Linear,
    fc2: Linear,
}

impl Layer {
    fn load(vb: VarBuilder) -> Result<Layer> {
        let a = vb.pp("attention");
        Ok(Layer {
            norm1: Norm::load(vb.pp("norm1"))?,
            norm2: Norm::load(vb.pp("norm2"))?,
            q: candle_nn::linear(C, C, a.pp("q_proj"))?,
            k: candle_nn::linear(C, C, a.pp("k_proj"))?,
            v: candle_nn::linear(C, C, a.pp("v_proj"))?,
            out: candle_nn::linear(C, C, a.pp("out_proj"))?,
            scale1: vb.pp("layer_scale1").get(C, "lambda1")?,
            scale2: vb.pp("layer_scale2").get(C, "lambda1")?,
            fc1: candle_nn::linear(C, 4 * C, vb.pp("mlp.fc1"))?,
            fc2: candle_nn::linear(4 * C, C, vb.pp("mlp.fc2"))?,
        })
    }

    /// `x` is (tokens, C).
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let y = self.norm1.run(x)?;
        let split = |l: &Linear| -> Result<Tensor> { Ok(l.forward(&y)?.reshape((n, HEADS, C / HEADS))?.transpose(0, 1)?.contiguous()?) };
        let (q, k, v) = (split(&self.q)?, split(&self.k)?, split(&self.v)?);
        let weights = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / ((C / HEADS) as f64).sqrt())?;
        let y = softmax(&weights, 2)?.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, C))?;
        let x = (x + self.out.forward(&y)?.broadcast_mul(&self.scale1)?)?;
        let y = self.fc2.forward(&self.fc1.forward(&self.norm2.run(&x)?)?.gelu_erf()?)?;
        Ok((&x + y.broadcast_mul(&self.scale2)?)?)
    }
}

struct Up {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    norm: Norm,
}

pub struct Eomt {
    file: PathBuf,
    patch_w: Tensor,
    patch_b: Tensor,
    cls: Tensor,
    registers: Tensor,
    positions: Tensor,
    query: Tensor,
    norm: Norm,
    classes: Linear,
    head: [Linear; 3],
    up: Vec<Up>,
    card: Option<Network>,
    /// The layers on the processor, loaded only when they are needed (about 1.2 GB).
    layers: std::sync::OnceLock<Vec<Layer>>,
}

fn weights(file: &Path) -> Result<VarBuilder<'static>> {
    // SAFETY: the weights file is only read, and nothing changes it while the program runs.
    Ok(unsafe { VarBuilder::from_mmaped_safetensors(&[file], DType::F32, &Device::Cpu)? })
}

/// The layer weights as the card takes them. What a layer scales each channel by is multiplied into the weights
/// that make the channel, so the card needs no step for it.
fn for_card(file: &Path) -> Result<HashMap<String, Tensor>> {
    // SAFETY: as above
    let all = unsafe { MmapedSafetensors::new(file)? };
    let mut out = HashMap::new();
    for i in 0..LAYERS {
        let layer = format!("layers.{i}");
        for part in ["norm1", "norm2", "attention.q_proj", "attention.k_proj", "attention.v_proj", "mlp.fc1"] {
            for kind in ["weight", "bias"] {
                let name = format!("{layer}.{part}.{kind}");
                out.insert(name.clone(), all.load(&name, &Device::Cpu)?);
            }
        }
        for (part, scale) in [("attention.out_proj", "layer_scale1"), ("mlp.fc2", "layer_scale2")] {
            let scale = all.load(&format!("{layer}.{scale}.lambda1"), &Device::Cpu)?;
            let weight = format!("{layer}.{part}.weight");
            let bias = format!("{layer}.{part}.bias");
            out.insert(weight.clone(), all.load(&weight, &Device::Cpu)?.broadcast_mul(&scale.reshape((C, 1))?)?);
            out.insert(bias.clone(), (all.load(&bias, &Device::Cpu)? * &scale)?);
        }
    }
    Ok(out)
}

/// One layer on the card; `x` holds a token per row and is changed in place.
fn layer_on_card(card: &Network, x: &crate::segment_gpu::Map, i: usize) -> Result<()> {
    let name = |part: &str| format!("layers.{i}.{part}");
    let mut e = card.encoder();
    let normed = card.norm(&mut e, x, &name("norm1"), EPS)?;
    let q = card.linear(&mut e, &normed, &name("attention.q_proj"))?;
    let k = card.linear(&mut e, &normed, &name("attention.k_proj"))?;
    let v = card.linear(&mut e, &normed, &name("attention.v_proj"))?;
    let mixed = card.attention(&mut e, &q, &k, &v, HEADS);
    let out = card.linear(&mut e, &mixed, &name("attention.out_proj"))?;
    card.add(&mut e, &out, x);
    card.submit(e)?;

    let mut e = card.encoder();
    let normed = card.norm(&mut e, x, &name("norm2"), EPS)?;
    let wide = card.linear(&mut e, &normed, &name("mlp.fc1"))?;
    let active = card.apply(&mut e, "gelu", &wide);
    let back = card.linear(&mut e, &active, &name("mlp.fc2"))?;
    card.add(&mut e, &back, x);
    card.submit(e)
}

impl Eomt {
    pub fn load(dir: &Path) -> Result<Eomt> {
        let file = dir.join("model.safetensors");
        let vb = weights(&file)?;
        let e = vb.pp("embeddings");
        let up = (0..2)
            .map(|i| {
                let b = vb.pp(format!("upscale_block.block.{i}"));
                Ok(Up {
                    w1: b.pp("conv1").get((C, C, 2, 2), "weight")?,
                    b1: b.pp("conv1").get(C, "bias")?,
                    w2: b.pp("conv2").get((C, 1, 3, 3), "weight")?,
                    norm: Norm::load(b.pp("layernorm2d"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let card = crate::gpu::shared().and_then(|gpu| {
            for_card(&file).and_then(|w| Network::new(gpu, w)).map_err(|e| eprintln!("room model stays on the processor: {e:#}")).ok()
        });
        Ok(Eomt {
            patch_w: e.pp("patch_embeddings.projection").get((C, 3, PATCH, PATCH), "weight")?,
            patch_b: e.pp("patch_embeddings.projection").get(C, "bias")?,
            cls: e.get((1, 1, C), "cls_token")?.reshape((1, C))?,
            registers: e.get((1, PREFIX - 1, C), "register_tokens")?.reshape((PREFIX - 1, C))?,
            positions: e.pp("position_embeddings").get((GRID * GRID, C), "weight")?,
            query: vb.pp("query").get((QUERIES, C), "weight")?,
            norm: Norm::load(vb.pp("layernorm"))?,
            classes: candle_nn::linear(C, CLASSES + 1, vb.pp("class_predictor"))?,
            head: [
                candle_nn::linear(C, C, vb.pp("mask_head.fc1"))?,
                candle_nn::linear(C, C, vb.pp("mask_head.fc2"))?,
                candle_nn::linear(C, C, vb.pp("mask_head.fc3"))?,
            ],
            up,
            card,
            layers: std::sync::OnceLock::new(),
            file,
        })
    }

    #[cfg(test)]
    pub fn on_card(&self) -> bool {
        self.card.is_some()
    }

    fn through_card(&self, card: &Network, start: &Tensor) -> Result<Tensor> {
        let _turn = card.turn()?;
        let flat = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.flatten_all()?.to_vec1()?) };
        let tokens = start.dim(0)?;
        let mut x = card.input(&flat(start)?, tokens, 1, C);
        for i in 0..LAYERS {
            if i == LAYERS - QUERY_LAYERS {
                let mut joined = flat(&self.query)?;
                joined.extend(card.read(card.encoder(), &x)?);
                x = card.input(&joined, QUERIES + tokens, 1, C);
            }
            layer_on_card(card, &x, i)?;
        }
        Ok(Tensor::from_vec(card.read(card.encoder(), &x)?, (QUERIES + tokens, C), &Device::Cpu)?)
    }

    fn on_processor(&self, start: &Tensor) -> Result<Tensor> {
        if self.layers.get().is_none() {
            let vb = weights(&self.file)?;
            let layers = (0..LAYERS).map(|i| Layer::load(vb.pp(format!("layers.{i}")))).collect::<Result<Vec<_>>>()?;
            let _ = self.layers.set(layers);
        }
        let mut x = start.clone();
        for (i, layer) in self.layers.get().into_iter().flatten().enumerate() {
            if i == LAYERS - QUERY_LAYERS {
                x = Tensor::cat(&[&self.query, &x], 0)?;
            }
            x = layer.run(&x)?;
        }
        Ok(x)
    }

    /// Scores of each class over a normalised 512 x 512 crop, at a quarter of its size: (classes, 128, 128).
    fn crop(&self, crop: &Tensor, processor: bool) -> Result<Vec<f32>> {
        let patches = crop.conv2d(&self.patch_w, 0, PATCH, 1, 1)?.reshape((C, GRID * GRID))?.t()?.contiguous()?;
        let patches = (patches.broadcast_add(&self.patch_b)? + &self.positions)?;
        let start = Tensor::cat(&[&self.cls, &self.registers, &patches], 0)?;
        let x = match self.card.as_ref().filter(|_| !processor) {
            Some(card) => self.through_card(card, &start).or_else(|e| {
                eprintln!("room model failed on the graphics card, using the processor: {e:#}");
                self.on_processor(&start)
            })?,
            None => self.on_processor(&start)?,
        };
        let reading = std::time::Instant::now();
        let x = self.norm.run(&x)?;
        let q = x.narrow(0, 0, QUERIES)?.contiguous()?;
        // the last class means "no object"
        let class = softmax(&self.classes.forward(&q)?, 1)?.narrow(1, 0, CLASSES)?.contiguous()?;
        let q = self.head[0].forward(&q)?.gelu_erf()?;
        let q = self.head[1].forward(&q)?.gelu_erf()?;
        let q = self.head[2].forward(&q)?;
        let mut grid = x.narrow(0, QUERIES + PREFIX, GRID * GRID)?.t()?.contiguous()?.reshape((1, C, GRID, GRID))?;
        for up in &self.up {
            // twice the size: a matrix product makes four places out of each, which are then laid side by side
            let (_, _, h, w) = grid.dims4()?;
            let y = grid.reshape((C, h * w))?.t()?.contiguous()?.matmul(&up.w1.reshape((C, C * 4))?)?;
            let y = y.reshape(vec![h, w, C, 2, 2])?.permute(vec![2, 0, 3, 1, 4])?.contiguous()?.reshape((1, C, h * 2, w * 2))?;
            let y = y.broadcast_add(&up.b1.reshape((1, C, 1, 1))?)?.gelu_erf()?.conv2d(&up.w2, 1, 1, 1, C)?;
            let (_, _, h, w) = y.dims4()?;
            let flat = y.reshape((C, h * w))?.t()?.contiguous()?;
            grid = up.norm.run(&flat)?.t()?.contiguous()?.reshape((1, C, h, w))?;
        }
        let (_, _, h, w) = grid.dims4()?;
        let masks = candle_nn::ops::sigmoid(&q.matmul(&grid.reshape((C, h * w))?.contiguous()?)?)?;
        let out = class.t()?.contiguous()?.matmul(&masks)?.flatten_all()?.to_vec1()?;
        if cfg!(test) {
            println!("head on the processor: {:.1} s", reading.elapsed().as_secs_f32());
        }
        Ok(out)
    }

    /// Class probabilities for a normalised picture given as three planes of `w` x `h`; the planes that come back
    /// are a quarter of that size. The shorter side is brought to 512 and square crops along the longer one are
    /// averaged.
    pub fn probabilities(&self, picture: [Plane; 3], processor: bool) -> Result<Vec<Plane>> {
        let (w, h) = (picture[0].w, picture[0].h);
        let scale = SIDE as f64 / w.min(h) as f64;
        let multiple = |n: usize| ((n as f64 * scale / 4.0).round() as usize * 4).max(SIDE);
        let (sw, sh) = (multiple(w), multiple(h));
        let picture = picture.map(|p| resize_area(&p, sw, sh));
        let long = sw.max(sh);
        let count = long.div_ceil(SIDE);
        let (qw, qh) = (sw / 4, sh / 4);
        let mut sum = vec![Plane { w: qw, h: qh, d: vec![0.0; qw * qh] }; CLASSES];
        let q = SIDE / 4;
        for i in 0..count {
            let at = if count > 1 { i * (long - SIDE) / (count - 1) / 4 * 4 } else { 0 };
            let (ox, oy) = if sw >= sh { (at, 0) } else { (0, at) };
            let mut data = Vec::with_capacity(3 * SIDE * SIDE);
            for plane in &picture {
                for y in 0..SIDE {
                    data.extend_from_slice(&plane.d[(y + oy) * sw + ox..][..SIDE]);
                }
            }
            let scores = self.crop(&Tensor::from_vec(data, (1, 3, SIDE, SIDE), &Device::Cpu)?, processor)?;
            for (k, plane) in sum.iter_mut().enumerate() {
                for y in 0..q {
                    for x in 0..q {
                        plane.d[(y + oy / 4) * qw + x + ox / 4] += scores[k * q * q + y * q + x];
                    }
                }
            }
        }
        // shares that add up to one at every place, which also averages where two crops overlap
        for i in 0..qw * qh {
            let total: f32 = sum.iter().map(|p| p.d[i]).sum::<f32>().max(1e-6);
            sum.iter_mut().for_each(|p| p.d[i] /= total);
        }
        Ok(sum.iter().map(|p| resize_linear(p, w / 4, h / 4)).collect())
    }
}
