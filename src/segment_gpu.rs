//! The room model (SegFormer) on the graphics card: the same network and weights as the `candle` version, which is
//! kept as the fallback and as the reference the tests compare with (segment.wgsl holds the operations).

use crate::gpu::Gpu;
use anyhow::{anyhow, ensure, Context, Result};
use candle_core::{DType, Device};
use candle_transformers::models::segformer::Config;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use wgpu::util::DeviceExt;

struct Weight {
    buffer: wgpu::Buffer,
    shape: Vec<usize>,
}

/// A feature map on the card: `w * h` rows of `c` numbers.
pub(crate) struct Map {
    buffer: wgpu::Buffer,
    pub w: usize,
    pub h: usize,
    pub c: usize,
}

pub struct Network {
    gpu: &'static Gpu,
    config: Option<Config>,
    weights: HashMap<String, Weight>,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
    one_at_a_time: Mutex<()>, // several photos share the card's memory
}

const OPERATIONS: [&str; 13] = ["matmul", "conv", "conv_dense", "conv_own", "layer_norm", "batch_relu", "gelu", "add", "attention", "softmax", "gelu_tanh", "windows", "window_attention"];

impl Network {
    pub fn load(gpu: &'static Gpu, config: Config, dir: &Path) -> Result<Network> {
        let tensors = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)?;
        Ok(Network { config: Some(config), ..Network::new(gpu, tensors)? })
    }

    /// The operations and these weights on the card.
    pub(crate) fn new(gpu: &'static Gpu, tensors: HashMap<String, candle_core::Tensor>) -> Result<Network> {
        let mut weights = HashMap::new();
        for (name, t) in tensors {
            if t.dtype() != DType::F32 {
                continue; // counters kept from training
            }
            // convolution weights go to the card in the order the four-at-a-time kernels read them
            let values: Vec<f32> = match t.dims() {
                &[out, inputs, k, _] if k > 1 && inputs == 1 && out % 4 == 0 => t.permute((1, 2, 3, 0))?,
                &[out, inputs, k, _] if k > 1 && inputs % 4 == 0 && out % 4 == 0 => t.permute((0, 2, 3, 1))?,
                _ => t.clone(),
            }
            .flatten_all()?
            .to_vec1()?;
            let buffer = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&values), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC });
            weights.insert(name, Weight { buffer, shape: t.dims().to_vec() });
        }
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("segment.wgsl").into()) });
        let pipelines = OPERATIONS
            .into_iter()
            .map(|name| {
                let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (name, pipeline)
            })
            .collect();
        Ok(Network { gpu, config: None, weights, pipelines, one_at_a_time: Mutex::new(()) })
    }

    fn weight(&self, name: &str) -> Result<&Weight> {
        self.weights.get(name).with_context(|| format!("the room model has no {name}"))
    }

    pub(crate) fn map(&self, w: usize, h: usize, c: usize) -> Map {
        let buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (w * h * c * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Map { buffer, w, h, c }
    }

    /// Record one operation. `binds` lists the bindings its shader uses.
    fn run(&self, encoder: &mut wgpu::CommandEncoder, name: &str, binds: &[(u32, &wgpu::Buffer)], params: [u32; 10], groups: (usize, usize)) {
        let d = &self.gpu.device;
        let settings = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::STORAGE });
        let mut entries: Vec<wgpu::BindGroupEntry> = binds.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
        entries.push(wgpu::BindGroupEntry { binding: 3, resource: settings.as_entire_binding() });
        let pipeline = &self.pipelines[name];
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups.0 as u32, groups.1 as u32, 1);
    }

    /// Operations on single values, laid out over two dimensions so large maps fit the dispatch limits.
    fn each(&self, encoder: &mut wgpu::CommandEncoder, name: &str, binds: &[(u32, &wgpu::Buffer)], values: usize, channels: usize, eps: f64) {
        let groups = values.div_ceil(64);
        let x = groups.min(32768);
        self.run(encoder, name, binds, [values as u32, channels as u32, (eps as f32).to_bits(), 0, 0, 0, 0, 0, 0, 0], (x, groups.div_ceil(x)));
    }

    /// Add `input x weight` into `out`, the weight rows read from `offset`; the input is enlarged to `out`'s size.
    fn matmul(&self, encoder: &mut wgpu::CommandEncoder, input: &Map, weight: &Weight, offset: usize, bias: Option<&Weight>, out: &Map) -> Result<()> {
        ensure!(input.c.is_multiple_of(4), "channel count {} is not a multiple of four", input.c);
        let row = weight.shape[1..].iter().product::<usize>();
        let spare = self.map(1, 1, out.c);
        let params = [
            (out.w * out.h) as u32,
            input.c as u32,
            out.c as u32,
            offset as u32,
            row as u32,
            input.w as u32,
            input.h as u32,
            out.w as u32,
            out.h as u32,
            bias.is_some() as u32,
        ];
        let binds = [(0, &input.buffer), (1, &weight.buffer), (2, &out.buffer), (4, bias.map_or(&spare.buffer, |b| &b.buffer))];
        self.run(encoder, "matmul", &binds, params, ((out.w * out.h).div_ceil(32), out.c.div_ceil(32)));
        Ok(())
    }

    pub(crate) fn linear(&self, encoder: &mut wgpu::CommandEncoder, input: &Map, name: &str) -> Result<Map> {
        let w = self.weight(&format!("{name}.weight"))?;
        let out = self.map(input.w, input.h, w.shape[0]);
        self.matmul(encoder, input, w, 0, Some(self.weight(&format!("{name}.bias"))?), &out)?;
        Ok(out)
    }

    pub(crate) fn conv(&self, encoder: &mut wgpu::CommandEncoder, input: &Map, name: &str, stride: usize, padding: usize) -> Result<Map> {
        let w = self.weight(&format!("{name}.weight"))?;
        let (outputs, kernel) = (w.shape[0], w.shape[2]);
        let own = w.shape[1] == 1 && input.c > 1;
        let size = |n: usize| (n + 2 * padding - kernel) / stride + 1;
        let out = self.map(size(input.w), size(input.h), outputs);
        let params = [input.c, outputs, kernel, stride, padding, input.w, input.h, out.w, out.h, own as usize].map(|v| v as u32);
        let binds = [(0, &input.buffer), (1, &w.buffer), (2, &out.buffer), (4, &self.weight(&format!("{name}.bias"))?.buffer)];
        let rows = (out.w * out.h).div_ceil(8);
        let fours = outputs.is_multiple_of(4);
        if kernel > 1 && own && fours && w.shape[1] == 1 {
            self.run(encoder, "conv_own", &binds, params, (rows, (outputs / 4).div_ceil(8)));
        } else if kernel > 1 && !own && fours && w.shape[1].is_multiple_of(4) {
            self.run(encoder, "conv_dense", &binds, params, (rows, (outputs / 4).div_ceil(8)));
        } else {
            self.run(encoder, "conv", &binds, params, (rows, outputs.div_ceil(8)));
        }
        Ok(out)
    }

    pub(crate) fn norm(&self, encoder: &mut wgpu::CommandEncoder, input: &Map, name: &str, eps: f64) -> Result<Map> {
        let out = self.map(input.w, input.h, input.c);
        let binds = [(0, &input.buffer), (2, &out.buffer), (4, &self.weight(&format!("{name}.weight"))?.buffer), (5, &self.weight(&format!("{name}.bias"))?.buffer)];
        let params = [(input.w * input.h) as u32, input.c as u32, (eps as f32).to_bits(), 0, 0, 0, 0, 0, 0, 0];
        self.run(encoder, "layer_norm", &binds, params, ((input.w * input.h).div_ceil(64), 1));
        Ok(out)
    }

    /// Each row of `q` looks at all rows of `k` and takes that mix of `v`, in `heads` separate parts.
    pub(crate) fn attention(&self, encoder: &mut wgpu::CommandEncoder, q: &Map, k: &Map, v: &Map, heads: usize) -> Map {
        let out = self.map(q.w, q.h, q.c);
        let binds = [(0, &q.buffer), (1, &k.buffer), (2, &out.buffer), (4, &v.buffer)];
        let params = [(q.w * q.h) as u32, (k.w * k.h) as u32, q.c as u32, heads as u32, 0, 0, 0, 0, 0, 0];
        self.run(encoder, "attention", &binds, params, ((q.w * q.h).div_ceil(64), heads));
        out
    }

    pub(crate) fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        Ok(())
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.gpu.device.create_command_encoder(&Default::default())
    }

    /// One transformer layer: attention, then the small feed-forward network, each added to what came in.
    fn layer(&self, x: &Map, name: &str, heads: usize, reduction: usize) -> Result<()> {
        ensure!(x.c / heads <= 64 && (x.c / heads).is_multiple_of(4), "unexpected head size {}", x.c / heads);
        let eps = self.config.as_ref().context("not the room model")?.layer_norm_eps;
        let mut e = self.encoder();
        let normed = self.norm(&mut e, x, &format!("{name}.layer_norm_1"), eps)?;
        let attention = format!("{name}.attention.self");
        let query = self.linear(&mut e, &normed, &format!("{attention}.query"))?;
        let reduced = if reduction > 1 {
            // the reducing convolution sees the normalised map
            let small = self.conv(&mut e, &normed, &format!("{attention}.sr"), reduction, 0)?;
            self.norm(&mut e, &small, &format!("{attention}.layer_norm"), eps)?
        } else {
            normed
        };
        let key = self.linear(&mut e, &reduced, &format!("{attention}.key"))?;
        let value = self.linear(&mut e, &reduced, &format!("{attention}.value"))?;
        let mixed = self.attention(&mut e, &query, &key, &value, heads);
        let projected = self.linear(&mut e, &mixed, &format!("{name}.attention.output.dense"))?;
        let values = x.w * x.h * x.c;
        self.each(&mut e, "add", &[(0, &projected.buffer), (2, &x.buffer)], values, x.c, 0.0);
        self.submit(e)?;

        let mut e = self.encoder();
        let normed = self.norm(&mut e, x, &format!("{name}.layer_norm_2"), eps)?;
        let wide = self.linear(&mut e, &normed, &format!("{name}.mlp.dense1"))?;
        let near = self.conv(&mut e, &wide, &format!("{name}.mlp.dwconv.dwconv"), 1, 1)?;
        let active = self.map(near.w, near.h, near.c);
        self.each(&mut e, "gelu", &[(0, &near.buffer), (2, &active.buffer)], near.w * near.h * near.c, near.c, 0.0);
        let back = self.linear(&mut e, &active, &format!("{name}.mlp.dense2"))?;
        self.each(&mut e, "add", &[(0, &back.buffer), (2, &x.buffer)], values, x.c, 0.0);
        self.submit(e)
    }

    /// Class probabilities for a normalised picture given as `w * h` rows of three channels. Returns the width and
    /// height of the result (a quarter of the input) and `classes` numbers for each of its places.
    pub fn run_picture(&self, pixels: &[f32], w: usize, h: usize, classes: usize) -> Result<(usize, usize, Vec<f32>)> {
        let _turn = self.one_at_a_time.lock().map_err(|_| anyhow!("an earlier run of the room model failed"))?;
        let d = &self.gpu.device;
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(pixels), usage: wgpu::BufferUsages::STORAGE });
        let mut x = Map { buffer: input, w, h, c: 3 };
        let c = self.config.as_ref().context("not the room model")?;
        let eps = c.layer_norm_eps;
        let mut stages = Vec::new();
        for i in 0..c.num_encoder_blocks {
            let mut e = self.encoder();
            let name = format!("segformer.encoder.patch_embeddings.{i}");
            let patches = self.conv(&mut e, &x, &format!("{name}.proj"), c.strides[i], c.patch_sizes[i] / 2)?;
            let current = self.norm(&mut e, &patches, &format!("{name}.layer_norm"), eps)?;
            self.submit(e)?;
            for j in 0..c.depths[i] {
                self.layer(&current, &format!("segformer.encoder.block.{i}.{j}"), c.num_attention_heads[i], c.sr_ratios[i])?;
            }
            let mut e = self.encoder();
            x = self.norm(&mut e, &current, &format!("segformer.encoder.layer_norm.{i}"), eps)?;
            self.submit(e)?;
            stages.push(Map { buffer: x.buffer.clone(), ..x });
        }
        // the decoder: every stage brought to the same width and to the first stage's size, then fused
        let (ow, oh) = (stages[0].w, stages[0].h);
        let fuse = self.weight("decode_head.linear_fuse.weight")?;
        let fused = self.map(ow, oh, c.decoder_hidden_size);
        for (i, stage) in stages.iter().enumerate() {
            let mut e = self.encoder();
            let part = self.linear(&mut e, stage, &format!("decode_head.linear_c.{i}.proj"))?;
            // the fused input is the last stage first
            let offset = (stages.len() - 1 - i) * c.decoder_hidden_size;
            self.matmul(&mut e, &part, fuse, offset, None, &fused)?;
            self.submit(e)?;
        }
        let mut e = self.encoder();
        let n = "decode_head.batch_norm";
        let (mean, variance) = (self.weight(&format!("{n}.running_mean"))?, self.weight(&format!("{n}.running_var"))?);
        let channels = c.decoder_hidden_size as u64 * 4;
        let statistics = self.map(1, 2, c.decoder_hidden_size);
        e.copy_buffer_to_buffer(&mean.buffer, 0, &statistics.buffer, 0, channels);
        e.copy_buffer_to_buffer(&variance.buffer, 0, &statistics.buffer, channels, channels);
        let active = self.map(ow, oh, c.decoder_hidden_size);
        let binds = [(0, &fused.buffer), (1, &statistics.buffer), (2, &active.buffer), (4, &self.weight(&format!("{n}.weight"))?.buffer), (5, &self.weight(&format!("{n}.bias"))?.buffer)];
        self.each(&mut e, "batch_relu", &binds, ow * oh * c.decoder_hidden_size, c.decoder_hidden_size, c.layer_norm_eps);
        let classifier = self.weight("decode_head.classifier.weight")?;
        ensure!(classifier.shape[0] == classes, "the room model has {} classes", classifier.shape[0]);
        let logits = self.map(ow, oh, classes);
        self.matmul(&mut e, &active, classifier, 0, None, &logits)?;
        let probabilities = self.map(ow, oh, classes);
        self.run(&mut e, "softmax", &[(0, &logits.buffer), (2, &probabilities.buffer)], [(ow * oh) as u32, classes as u32, 0, 0, 0, 0, 0, 0, 0, 0], ((ow * oh).div_ceil(64), 1));
        let size = (ow * oh * classes * 4) as u64;
        let readback = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        e.copy_buffer_to_buffer(&probabilities.buffer, 0, &readback, 0, size);
        self.gpu.queue.submit([e.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        d.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = readback.slice(..).get_mapped_range()?;
        let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        readback.unmap();
        Ok((ow, oh, out))
    }

    pub(crate) fn turn(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        self.one_at_a_time.lock().map_err(|_| anyhow!("an earlier run of the model failed"))
    }

    pub(crate) fn input(&self, values: &[f32], w: usize, h: usize, c: usize) -> Map {
        let buffer = self.gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(values), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC });
        Map { buffer, w, h, c }
    }

    /// A step that works on each value by itself, giving a new map.
    pub(crate) fn apply(&self, encoder: &mut wgpu::CommandEncoder, name: &str, x: &Map) -> Map {
        let out = self.map(x.w, x.h, x.c);
        self.each(encoder, name, &[(0, &x.buffer), (2, &out.buffer)], x.w * x.h * x.c, x.c, 0.0);
        out
    }

    /// `into += x`
    pub(crate) fn add(&self, encoder: &mut wgpu::CommandEncoder, x: &Map, into: &Map) {
        self.each(encoder, "add", &[(0, &x.buffer), (2, &into.buffer)], x.w * x.h * x.c, x.c, 0.0);
    }

    pub(crate) fn copy(&self, encoder: &mut wgpu::CommandEncoder, from: &Map, into: &Map) {
        encoder.copy_buffer_to_buffer(&from.buffer, 0, &into.buffer, 0, (into.w * into.h * into.c * 4) as u64);
    }

    /// A convolution one place wide: a matrix product over the channels.
    pub(crate) fn pointwise(&self, encoder: &mut wgpu::CommandEncoder, input: &Map, name: &str) -> Result<Map> {
        self.linear(encoder, input, name)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn windows(&self, encoder: &mut wgpu::CommandEncoder, from: &Map, into: &Map, w: usize, h: usize, side: usize, across: usize, back: bool) {
        let rows = into.w * into.h;
        let params = [rows as u32, into.c as u32, w as u32, h as u32, side as u32, across as u32, back as u32, 0, 0, 0];
        self.run(encoder, "windows", &[(0, &from.buffer), (2, &into.buffer)], params, (rows.div_ceil(64), 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window_attention(&self, encoder: &mut wgpu::CommandEncoder, qkv: &Map, pairs: &str, into: &Map, places: usize, size: usize, heads: usize) -> Result<()> {
        let rows = into.w * into.h;
        let params = [rows as u32, places as u32, size as u32, heads as u32, 0, 0, 0, 0, 0, 0];
        let binds = [(0, &qkv.buffer), (1, &self.weight(pairs)?.buffer), (2, &into.buffer)];
        self.run(encoder, "window_attention", &binds, params, (rows.div_ceil(8), heads.div_ceil(8)));
        Ok(())
    }

    /// Run what is recorded and bring one map back.
    pub(crate) fn read(&self, mut encoder: wgpu::CommandEncoder, map: &Map) -> Result<Vec<f32>> {
        let size = (map.w * map.h * map.c * 4) as u64;
        let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        encoder.copy_buffer_to_buffer(&map.buffer, 0, &readback, 0, size);
        self.gpu.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = readback.slice(..).get_mapped_range()?;
        let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        readback.unmap();
        Ok(out)
    }
}
