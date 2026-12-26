//! The tracer's image reader (the TinyViT encoder of MobileSAM) on the graphics card, with the same weights as the
//! `candle` version, which stays as the fallback and the reference. It is by far the tracer's slowest part.

use crate::gpu::Gpu;
use crate::segment_gpu::{Map, Network};
use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};
use std::path::Path;

const SIDE: usize = 1024; // the square the network was trained on
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
// the network's shape (MobileSAM's "tiny_vit_5m")
const WIDTHS: [usize; 4] = [64, 128, 160, 320];
const DEPTHS: [usize; 4] = [2, 2, 6, 2];
const HEADS: [usize; 4] = [2, 4, 5, 10];
const WINDOWS: [usize; 4] = [7, 7, 14, 7];

pub struct Encoder {
    net: Network,
}

impl Encoder {
    pub fn load(gpu: &'static Gpu, file: &Path) -> Result<Encoder> {
        let mut tensors = candle_core::safetensors::load(file, &Device::Cpu)?;
        tensors.retain(|name, _| name.starts_with("image_encoder."));
        // fold each batch norm (used with its fixed statistics) into the convolution before it
        let folded: Vec<String> = tensors.keys().filter_map(|k| k.strip_suffix(".c.weight").map(str::to_string)).collect();
        for name in folded {
            let get = |what: &str| -> Result<Tensor> { Ok(tensors.get(&format!("{name}.{what}")).ok_or_else(|| anyhow::anyhow!("missing {name}.{what}"))?.clone()) };
            let scale = (get("bn.weight")? / (get("bn.running_var")? + 1e-5)?.sqrt()?)?;
            let weight = get("c.weight")?;
            let weight = weight.broadcast_mul(&scale.reshape((scale.dim(0)?, 1, 1, 1))?)?;
            let bias = (get("bn.bias")? - (get("bn.running_mean")? * &scale)?)?;
            tensors.insert(format!("{name}.weight"), weight);
            tensors.insert(format!("{name}.bias"), bias);
        }
        for name in ["image_encoder.neck.0", "image_encoder.neck.2"] {
            let outputs = tensors.get(&format!("{name}.weight")).map_or(Ok(0), |t| t.dim(0))?;
            tensors.insert(format!("{name}.bias"), Tensor::zeros(outputs, candle_core::DType::F32, &Device::Cpu)?);
        }
        // spread each block's position weights over every pair of places in its window
        for (layer, (&heads, &window)) in HEADS.iter().zip(&WINDOWS).enumerate().skip(1) {
            for block in 0..DEPTHS[layer] {
                let name = format!("image_encoder.layers.{layer}.blocks.{block}.attn");
                let learned: Vec<Vec<f32>> = tensors.get(&format!("{name}.attention_biases")).ok_or_else(|| anyhow::anyhow!("missing {name}"))?.to_vec2()?;
                let places: Vec<(usize, usize)> = (0..window).flat_map(|x| (0..window).map(move |y| (x, y))).collect();
                let mut seen = std::collections::HashMap::new();
                let index: Vec<usize> = places
                    .iter()
                    .flat_map(|&a| places.iter().map(move |&b| (a.0.abs_diff(b.0), a.1.abs_diff(b.1))))
                    .map(|offset| {
                        let next = seen.len();
                        *seen.entry(offset).or_insert(next)
                    })
                    .collect();
                let pairs: Vec<f32> = (0..heads).flat_map(|h| index.iter().map(|&i| learned[h][i]).collect::<Vec<_>>()).collect();
                let n = places.len();
                tensors.insert(format!("{name}.pairs"), Tensor::from_vec(pairs, (heads, n * n), &Device::Cpu)?);
            }
        }
        Ok(Encoder { net: Network::new(gpu, tensors)? })
    }

    /// Features of a picture given as three planes of `w` x `h` values from 0 to 255, at most 1024 a side: 256 planes
    /// of 64 x 64, one after the other.
    pub fn features(&self, planes: &[f32], w: usize, h: usize) -> Result<Vec<f32>> {
        ensure!(w <= SIDE && h <= SIDE && planes.len() == 3 * w * h, "unexpected picture size {w}x{h}");
        let mut pixels = vec![0f32; SIDE * SIDE * 3];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    pixels[(y * SIDE + x) * 3 + c] = (planes[c * w * h + y * w + x] - MEAN[c]) / STD[c];
                }
            }
        }
        let net = &self.net;
        let _turn = net.turn()?;
        let input = net.input(&pixels, SIDE, SIDE, 3);
        let mut e = net.encoder();
        let p = "image_encoder.patch_embed.seq";
        let first = net.conv(&mut e, &input, &format!("{p}.0"), 2, 1)?;
        let first = net.apply(&mut e, "gelu_tanh", &first);
        let mut x = net.conv(&mut e, &first, &format!("{p}.2"), 2, 1)?;
        net.submit(e)?;
        for block in 0..DEPTHS[0] {
            let name = format!("image_encoder.layers.0.blocks.{block}");
            let mut e = net.encoder();
            let wide = net.pointwise(&mut e, &x, &format!("{name}.conv1"))?;
            let wide = net.apply(&mut e, "gelu_tanh", &wide);
            let near = net.conv(&mut e, &wide, &format!("{name}.conv2"), 1, 1)?;
            let near = net.apply(&mut e, "gelu_tanh", &near);
            let back = net.pointwise(&mut e, &near, &format!("{name}.conv3"))?;
            net.add(&mut e, &back, &x);
            x = net.apply(&mut e, "gelu_tanh", &x);
            net.submit(e)?;
        }
        x = self.merge(&x, 0, 2)?;
        for layer in 1..4 {
            for block in 0..DEPTHS[layer] {
                self.block(&x, &format!("image_encoder.layers.{layer}.blocks.{block}"), HEADS[layer], WINDOWS[layer])?;
            }
            if layer < 3 {
                // the last two size steps keep the resolution
                x = self.merge(&x, layer, if WIDTHS[layer + 1] == 320 { 1 } else { 2 })?;
            }
        }
        let mut e = net.encoder();
        let a = net.pointwise(&mut e, &x, "image_encoder.neck.0")?;
        let a = net.norm(&mut e, &a, "image_encoder.neck.1", 1e-6)?;
        let b = net.conv(&mut e, &a, "image_encoder.neck.2", 1, 1)?;
        let b = net.norm(&mut e, &b, "image_encoder.neck.3", 1e-6)?;
        let rows = net.read(e, &b)?;
        let places = b.w * b.h;
        Ok((0..b.c).flat_map(|c| (0..places).map(move |i| (i, c))).map(|(i, c)| rows[i * b.c + c]).collect())
    }

    /// The step from one level to the next: widen, look around (stepping `stride`), mix.
    fn merge(&self, x: &Map, layer: usize, stride: usize) -> Result<Map> {
        let net = &self.net;
        let name = format!("image_encoder.layers.{layer}.downsample");
        let mut e = net.encoder();
        let a = net.pointwise(&mut e, x, &format!("{name}.conv1"))?;
        let a = net.apply(&mut e, "gelu_tanh", &a);
        let b = net.conv(&mut e, &a, &format!("{name}.conv2"), stride, 1)?;
        let b = net.apply(&mut e, "gelu_tanh", &b);
        let c = net.pointwise(&mut e, &b, &format!("{name}.conv3"))?;
        net.submit(e)?;
        Ok(c)
    }

    /// Windowed attention, a small convolution and a feed-forward step, all added onto `x`.
    fn block(&self, x: &Map, name: &str, heads: usize, window: usize) -> Result<()> {
        let net = &self.net;
        let size = x.c / heads;
        ensure!(size == 32, "unexpected head size {size}");
        let (across, down) = (x.w.div_ceil(window), x.h.div_ceil(window));
        let places = window * window;
        let mut e = net.encoder();
        let cut = net.map(places, across * down, x.c);
        net.windows(&mut e, x, &cut, x.w, x.h, window, across, false);
        let normed = net.norm(&mut e, &cut, &format!("{name}.attn.norm"), 1e-5)?;
        let qkv = net.linear(&mut e, &normed, &format!("{name}.attn.qkv"))?;
        let mixed = net.map(places, across * down, x.c);
        net.window_attention(&mut e, &qkv, &format!("{name}.attn.pairs"), &mixed, places, size, heads)?;
        let projected = net.linear(&mut e, &mixed, &format!("{name}.attn.proj"))?;
        let back = net.map(x.w, x.h, x.c);
        net.windows(&mut e, &projected, &back, x.w, x.h, window, across, true);
        net.add(&mut e, &back, x);
        let near = net.conv(&mut e, x, &format!("{name}.local_conv"), 1, 1)?;
        net.copy(&mut e, &near, x);
        let normed = net.norm(&mut e, x, &format!("{name}.mlp.norm"), 1e-5)?;
        let wide = net.linear(&mut e, &normed, &format!("{name}.mlp.fc1"))?;
        let active = net.apply(&mut e, "gelu_tanh", &wide);
        let narrow = net.linear(&mut e, &active, &format!("{name}.mlp.fc2"))?;
        net.add(&mut e, &narrow, x);
        net.submit(e)
    }
}
