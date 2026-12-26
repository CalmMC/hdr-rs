//! Vulkan compute through wgpu.

use anyhow::{anyhow, ensure, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::HashMap, sync::Mutex, sync::Once, sync::OnceLock};
use wgpu::util::DeviceExt;

static SHARED: OnceLock<Gpu> = OnceLock::new();
static LOST: AtomicBool = AtomicBool::new(false);

/// The driver has reset the card under us. Nothing made on it works any more, so the program has to be started again.
/// The notices do not always say so (later failures speak only of invalid buffers), so the card is also asked.
pub fn lost() -> bool {
    if !LOST.load(Ordering::Relaxed) && SHARED.get().is_some_and(|gpu| !gpu.answers()) {
        LOST.store(true, Ordering::Relaxed);
    }
    LOST.load(Ordering::Relaxed)
}

fn says_lost(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    text.contains("device is lost") || text.contains("device lost")
}

/// A reset shows either in the device's own notice or only as a failure deep in wgpu, which panics: both are watched.
fn watch_for_loss(device: &wgpu::Device) {
    device.set_device_lost_callback(|reason, message| {
        if !matches!(reason, wgpu::DeviceLostReason::Destroyed) {
            eprintln!("the graphics card was reset: {message}");
            LOST.store(true, Ordering::Relaxed);
        }
    });
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload = info.payload();
            let text = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied());
            if text.is_some_and(says_lost) {
                LOST.store(true, Ordering::Relaxed);
            }
            before(info);
        }));
    });
}

/// Start the GPU once for the whole program; the filters use it from then on.
pub fn init() -> Result<&'static Gpu> {
    if SHARED.get().is_none() {
        let _ = SHARED.set(Gpu::new()?);
    }
    Ok(SHARED.get().expect("set above"))
}

/// The running GPU, if `init` was called.
pub fn shared() -> Option<&'static Gpu> {
    SHARED.get()
}

pub struct Gpu {
    pub name: String,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pipelines: Mutex<HashMap<&'static str, wgpu::ComputePipeline>>,
}

impl Gpu {
    /// The most capable Vulkan adapter. Fails rather than falling back, so "uses the GPU" is never assumed.
    pub fn new() -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("no Vulkan adapter: {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(anyhow!("only a software Vulkan adapter was found: {}", info.name));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(), // full-size photos need more than the default buffer limits
            ..Default::default()
        }))?;
        watch_for_loss(&device);
        Ok(Self {
            name: format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend),
            device,
            queue,
            pipelines: Default::default(),
        })
    }

    /// Whether a buffer can still be made on the card and read back.
    fn answers(&self) -> bool {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage, mapped_at_creation: false });
        let (send, receive) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r.is_ok());
        });
        let polled = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).is_ok();
        let quiet = pollster::block_on(scope.pop()).is_none();
        polled && quiet && receive.try_recv() == Ok(true)
    }

    /// Running sums for a bracket merge, kept on the card between frames (see merge.wgsl).
    pub fn merger(&self, w: usize, h: usize) -> Merger<'_> {
        let buffer = |floats: usize, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (floats * 4) as u64, usage, mapped_at_creation: false })
        };
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("merge.wgsl").into()) });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Merger {
            gpu: self,
            pipeline,
            src: buffer(3 * w * h, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            acc: buffer(4 * w * h, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(3 * w * h, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            w,
            h,
        }
    }

    /// The edge-following filter of objects.rs (guided by three colours), tile by tile. Each tile carries the two filter
    /// radii around it, so the result does not depend on where the tiles fall; their size follows the card's limits.
    pub fn guided(&self, guide: [&[f32]; 3], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Result<Vec<f32>> {
        const PER_PIXEL: u64 = 64; // bytes of a working buffer: four slots of four numbers
        // one at a time: the working buffers are the large ones, and several sets would not fit on the card
        static ONE: Mutex<()> = Mutex::new(());
        let _turn = ONE.lock().unwrap_or_else(|held| held.into_inner());
        let limits = self.device.limits();
        let room = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let side = ((room / PER_PIXEL) as f64).sqrt() as usize;
        let halo = 2 * r;
        ensure!(side > 2 * halo + 16, "the filter reaches too far for this graphics card");
        let core = side - 2 * halo;
        let (tw, th) = ((w.min(side)), (h.min(side)));
        let buffer = |bytes: u64, usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage, mapped_at_creation: false });
        let input = buffer((tw * th * 16) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let x = buffer((tw * th) as u64 * PER_PIXEL, wgpu::BufferUsages::STORAGE);
        let y = buffer((tw * th) as u64 * PER_PIXEL, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer((tw * th * 16) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let pipeline = self.pipeline(include_str!("guided.wgsl"));
        // a side that fits in one tile needs no splitting
        let starts = |length: usize| -> Vec<(usize, usize, usize, usize)> {
            if length <= side {
                return vec![(0, length, 0, length)];
            }
            (0..length).step_by(core).map(|from| {
                let to = (from + core).min(length);
                let first = from.saturating_sub(halo);
                (first, (to + halo).min(length), from, to)
            }).collect()
        };
        let mut out = vec![0f32; w * h];
        for (top, bottom, keep_top, keep_bottom) in starts(h) {
            for (left, right, keep_left, keep_right) in starts(w) {
                let (cw, ch) = (right - left, bottom - top);
                let mut data = vec![0f32; cw * ch * 4];
                data.par_chunks_mut(cw * 4).enumerate().for_each(|(row, line)| {
                    for (col, px) in line.chunks_mut(4).enumerate() {
                        let i = (top + row) * w + left + col;
                        px.copy_from_slice(&[guide[0][i] - 0.5, guide[1][i] - 0.5, guide[2][i] - 0.5, p[i]]);
                    }
                });
                self.queue.write_buffer(&input, 0, bytemuck::cast_slice(&data));
                let (cw32, ch32) = (cw as u32, ch as u32);
                let each = (cw32.div_ceil(64), ch32);
                let (rows, columns) = ((ch32.div_ceil(64), 1), (cw32.div_ceil(64), 1));
                let mut encoder = self.device.create_command_encoder(&Default::default());
                for (step, slots, groups) in [(0, 4, each), (1, 4, rows), (2, 4, columns), (3, 1, each), (4, 1, each), (1, 1, rows), (2, 1, columns), (5, 1, each)] {
                    let params = [cw32, ch32, step, r as u32, slots, eps.to_bits()];
                    let settings = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::STORAGE });
                    let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: y.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: settings.as_entire_binding() },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(groups.0, groups.1, 1);
                }
                let bytes = (cw * ch * 16) as u64;
                encoder.copy_buffer_to_buffer(&y, 0, &readback, 0, bytes);
                self.queue.submit([encoder.finish()]);
                let (send, receive) = std::sync::mpsc::channel();
                readback.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
                    let _ = send.send(r);
                });
                self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
                receive.recv()??;
                let view = readback.slice(..bytes).get_mapped_range()?;
                let values: &[f32] = bytemuck::cast_slice(&view);
                for row in keep_top..keep_bottom {
                    for col in keep_left..keep_right {
                        out[row * w + col] = values[((row - top) * cw + col - left) * 4];
                    }
                }
                drop(view);
                readback.unmap();
            }
        }
        Ok(out)
    }

    fn pipeline(&self, wgsl: &'static str) -> wgpu::ComputePipeline {
        self.pipelines
            .lock()
            .expect("pipeline cache")
            .entry(wgsl)
            .or_insert_with(|| {
                let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
                self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .clone()
    }

    /// Run a compute shader: binding 0 = `input` (read), 1 = output of `out_len` floats, 2 = `params` words (read).
    pub fn run(&self, wgsl: &'static str, input: &[f32], out_len: usize, params: &[u32], groups: (u32, u32)) -> Result<Vec<f32>> {
        self.chain(wgsl, input, out_len, &[params], groups)
    }

    /// Several passes of one shader, each reading what the one before wrote. The picture crosses to the card and back
    /// only once. With more than one pass, `out_len` must equal the input length.
    pub fn chain(&self, wgsl: &'static str, input: &[f32], out_len: usize, passes: &[&[u32]], groups: (u32, u32)) -> Result<Vec<f32>> {
        let d = &self.device;
        let size = (out_len * 4) as u64;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let storage = |bytes: &[u8]| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes, usage: wgpu::BufferUsages::STORAGE })
        };
        let pipeline = self.pipeline(wgsl);
        let mut buffers = vec![storage(bytemuck::cast_slice(input))];
        for _ in passes {
            buffers.push(buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC));
        }
        let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut encoder = d.create_command_encoder(&Default::default());
        for (i, params) in passes.iter().enumerate() {
            let settings = storage(bytemuck::cast_slice(params));
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffers[i].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buffers[i + 1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: settings.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        encoder.copy_buffer_to_buffer(&buffers[passes.len()], 0, &readback, 0, size);
        self.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        d.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = readback.slice(..).get_mapped_range()?;
        let out = bytemuck::cast_slice::<u8, f32>(&view).par_chunks(1 << 20).flat_map_iter(|c| c.iter().copied()).collect();
        drop(view);
        readback.unmap();
        Ok(out)
    }
}

pub struct Merger<'a> {
    gpu: &'a Gpu,
    pipeline: wgpu::ComputePipeline,
    src: wgpu::Buffer,
    acc: wgpu::Buffer,
    readback: wgpu::Buffer,
    w: usize,
    h: usize,
}

impl Merger<'_> {
    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, params: &[u32]) {
        let d = &self.gpu.device;
        let settings = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(params), usage: wgpu::BufferUsages::STORAGE });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.acc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: settings.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((self.w as u32).div_ceil(8), (self.h as u32).div_ceil(8), 1);
    }

    /// Add one frame. `map` takes reference coordinates to the frame's; `None` means it has not moved.
    pub fn add(&self, planes: [&[f32]; 3], gain: f32, first: bool, map: Option<[f64; 9]>) -> Result<()> {
        let size = (self.w * self.h * 4) as u64;
        for (i, p) in planes.iter().enumerate() {
            self.gpu.queue.write_buffer(&self.src, i as u64 * size, bytemuck::cast_slice(p));
        }
        let mut params = vec![self.w as u32, self.h as u32, if first { 0 } else { 1 }, map.is_none() as u32, gain.to_bits()];
        params.extend(map.unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).iter().map(|&v| (v as f32).to_bits()));
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.dispatch(&mut encoder, &params);
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        Ok(())
    }

    /// The three merged planes, one after the other.
    pub fn finish(self) -> Result<Vec<f32>> {
        let params = [self.w as u32, self.h as u32, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let size = (3 * self.w * self.h * 4) as u64;
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.dispatch(&mut encoder, &params);
        encoder.copy_buffer_to_buffer(&self.acc, 0, &self.readback, 0, size);
        self.gpu.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = self.readback.slice(..).get_mapped_range()?;
        let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
        drop(view);
        self.readback.unmap();
        Ok(out)
    }
}

#[cfg(test)]
#[test]
fn a_reset_card_is_recognised_by_what_wgpu_says() {
    assert!(says_lost("wgpu error: Validation Error\n\nCaused by:\n  Parent device is lost"));
    assert!(!says_lost("wgpu error: Validation Error\n  buffer is too large"));
}

#[cfg(test)]
#[test]
fn a_destroyed_card_stops_answering() {
    let gpu = Gpu::new().unwrap();
    assert!(gpu.answers(), "a working card did not answer");
    gpu.device.destroy();
    assert!(!gpu.answers());
}

#[cfg(test)]
#[test]
fn every_shader_compiles() {
    let gpu = init().unwrap();
    for (name, source) in [("guided", include_str!("guided.wgsl")), ("merge", include_str!("merge.wgsl")), ("filter", include_str!("filter.wgsl")), ("warp", include_str!("warp.wgsl")), ("segment", include_str!("segment.wgsl")), ("demosaic", include_str!("demosaic.wgsl"))] {
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
        let problem = pollster::block_on(scope.pop());
        let info = pollster::block_on(module.get_compilation_info());
        assert!(problem.is_none(), "{name}: {:?}", info.messages);
    }
}
