//! Adjustments the user sets (in the live window or `<output>/settings/<photo>.json`). They lie on top of the finished
//! photo, so changing one redoes nothing before it. All zero leaves the photo untouched.

use crate::gpu::Gpu;
use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wgpu::util::DeviceExt;

pub const NAMES: [&str; 7] = ["room_light", "room_warmth", "window_light", "window_warmth", "window_colour", "colour", "shadows"];

/// One number per name in `NAMES`, each from -1 to 1.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Values(pub [f32; 7]);

impl Values {
    pub fn untouched(&self) -> bool {
        self.0.iter().all(|&v| v == 0.0)
    }

    pub fn from(get: impl Fn(&str) -> Option<f32>) -> Values {
        Values(NAMES.map(|n| get(n).filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0)))
    }
}

pub fn file(output: &Path, photo: &str) -> PathBuf {
    output.join("settings").join(format!("{photo}.json"))
}

/// What one object can be given, each from -1 to 1.
pub const OBJECT_NAMES: [&str; 6] = ["light", "warmth", "tint", "colour", "contrast", "shadows"];

/// The settings of one photo: those of the whole picture, and those of single objects by name.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Settings {
    pub whole: Values,
    pub objects: BTreeMap<String, [f32; 6]>,
}

impl Settings {
    pub fn untouched(&self) -> bool {
        self.whole.untouched() && self.objects.values().flatten().all(|&v| v == 0.0)
    }

    /// `{"room_light": 0.2, "objects": {"sofa 1": {"colour": -0.3}}}`; what is left out is zero.
    pub fn from_json(j: &serde_json::Value) -> Settings {
        let number = |v: &serde_json::Value| v.as_f64().map(|v| v as f32).filter(|v| v.is_finite()).unwrap_or(0.0).clamp(-1.0, 1.0);
        let objects = j["objects"].as_object().into_iter().flatten().map(|(name, v)| (name.clone(), OBJECT_NAMES.map(|n| number(&v[n])))).filter(|o| o.1.iter().any(|&v| v != 0.0)).collect();
        Settings { whole: Values::from(|n| j[n].as_f64().map(|v| v as f32)), objects }
    }

    pub fn to_json(&self) -> serde_json::Value {
        let objects: serde_json::Map<String, serde_json::Value> = self
            .objects
            .iter()
            .map(|(name, v)| (name.clone(), OBJECT_NAMES.iter().zip(v).map(|(&n, &v)| (n.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>().into()))
            .collect();
        let mut all: serde_json::Map<String, serde_json::Value> = NAMES.iter().zip(self.whole.0).map(|(&n, v)| (n.to_string(), serde_json::json!(v))).collect();
        all.insert("objects".into(), objects.into());
        all.into()
    }
}

pub fn load(output: &Path, photo: &str) -> Result<Settings> {
    let path = file(output, photo);
    if !path.exists() {
        return Ok(Settings::default());
    }
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?).with_context(|| format!("read {}", path.display()))?;
    Ok(Settings::from_json(&j))
}

pub fn save(output: &Path, photo: &str, settings: &Settings) -> Result<()> {
    std::fs::create_dir_all(output.join("settings"))?;
    std::fs::write(file(output, photo), serde_json::to_string_pretty(&settings.to_json())?)?;
    Ok(())
}

/// One pixel under one object's settings.
fn pixel(c: [f32; 3], v: &[f32; 6]) -> [f32; 3] {
    let [light, warmth, tint, colour, contrast, shadows] = *v;
    let gain = [light + 0.25 * warmth, light + 0.2 * -tint, light - 0.25 * warmth].map(f32::exp2);
    let mut out = [0, 1, 2].map(|i| {
        let mut v = crate::color::decode(c[i]) * gain[i];
        if light > 0.0 && v > 0.8 {
            v = 0.8 + 0.2 * ((v - 0.8) / 0.2).tanh();
        }
        let v = crate::color::encode(v.max(0.0));
        // steeper or flatter around the middle tone, with both ends held
        v + contrast * 1.2 * v * (1.0 - v) * (v - 0.5)
    });
    let luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
    let smooth = |a: f32, b: f32| {
        let t = ((luma - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let lift = shadows * 0.25 * (1.0 - smooth(0.0, 0.6)) * smooth(0.0, 0.08);
    for v in &mut out {
        *v = (luma + lift + (*v - luma) * (1.0 + colour)).clamp(0.0, 1.0);
    }
    out
}

/// Lay the settings of single objects on the picture, through their masks. Masks are kept at draft size; on a larger
/// picture their edges are settled onto its own.
pub fn lay_objects(picture: &mut Rgb, masks: &[(String, Plane)], settings: &Settings) {
    let (w, h) = (picture[0].w, picture[0].h);
    for (name, values) in &settings.objects {
        let Some((_, mask)) = masks.iter().find(|m| &m.0 == name) else { continue };
        let mask = if (mask.w, mask.h) == (w, h) {
            mask.clone()
        } else {
            crate::objects::follow_colour(picture, &crate::img::resize_linear(mask, w, h), (w / 600).max(2), 2e-4).map(|v| v.clamp(0.0, 1.0))
        };
        for i in 0..w * h {
            let m = mask.d[i];
            if m > 0.004 {
                let c = [0, 1, 2].map(|p| picture[p].d[i]);
                let new = pixel(c, values);
                for p in 0..3 {
                    picture[p].d[i] = c[p] + m * (new[p] - c[p]);
                }
            }
        }
    }
}

/// A picture and its window mask held on the graphics card, ready to be adjusted over and over.
pub struct Held {
    pub w: usize,
    pub h: usize,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    values: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
}

impl Held {
    pub fn new(gpu: &Gpu, picture: &Rgb, glass: &Plane) -> Held {
        let (w, h) = (picture[0].w, picture[0].h);
        let d = &gpu.device;
        let data: Vec<f32> = (0..w * h).flat_map(|i| [picture[0].d[i], picture[1].d[i], picture[2].d[i], glass.d[i]]).collect();
        let size = (w * h * 16) as u64;
        let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let source = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE });
        let values = buffer(32, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let result = buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("adjust.wgsl").into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: result.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: values.as_entire_binding() },
            ],
        });
        Held { w, h, pipeline, bind, values, result, readback }
    }

    pub fn apply(&self, gpu: &Gpu, values: &Values) -> Result<Rgb> {
        let n = self.w * self.h;
        let mut words: Vec<u32> = values.0.iter().map(|v| v.to_bits()).collect();
        words.push(n as u32);
        gpu.queue.write_buffer(&self.values, 0, bytemuck::cast_slice(&words));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            // rows of groups, so that a full-size photo stays within the number of groups a side may have
            let across = (n.div_ceil(64) as u32).min(4096);
            pass.dispatch_workgroups(across, (n.div_ceil(64) as u32).div_ceil(across), 1);
        }
        encoder.copy_buffer_to_buffer(&self.result, 0, &self.readback, 0, (n * 16) as u64);
        gpu.queue.submit([encoder.finish()]);
        let (send, receive) = std::sync::mpsc::channel();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        receive.recv()??;
        let view = self.readback.slice(..).get_mapped_range()?;
        let out: &[f32] = bytemuck::cast_slice(&view);
        let planes = std::array::from_fn(|c| Plane::from_vec(self.w, self.h, (0..n).map(|i| out[i * 4 + c]).collect()));
        drop(view);
        self.readback.unmap();
        Ok(planes)
    }
}

/// The picture with the adjustments laid on it; `glass` may be of another size.
pub fn lay(gpu: &Gpu, picture: &Rgb, glass: &Plane, masks: &[(String, Plane)], settings: &Settings) -> Result<Rgb> {
    if settings.untouched() {
        return Ok(picture.clone());
    }
    let (w, h) = (picture[0].w, picture[0].h);
    let mut out = if settings.whole.untouched() {
        picture.clone()
    } else {
        let glass = if (glass.w, glass.h) == (w, h) { glass.clone() } else { crate::img::resize_linear(glass, w, h) };
        Held::new(gpu, picture, &glass).apply(gpu, &settings.whole)?
    };
    lay_objects(&mut out, masks, settings);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_setting_leaves_the_room_and_small_matches_large() {
        let gpu = crate::gpu::init().unwrap();
        let picture = |w: usize| -> Rgb { [0.4, 0.5, 0.6].map(|v| Plane::new(w, 2, v)) };
        let glass = |w: usize| Plane::from_fn(w, 2, |x, _| (x < w / 2) as u8 as f32);
        let values = Values([0.0, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0]);
        let values = Settings { whole: values, ..Default::default() };
        let small = lay(gpu, &picture(8), &glass(8), &[], &values).unwrap();
        let large = lay(gpu, &picture(600), &glass(600), &[], &values).unwrap();
        assert!((small[0].d[7] - 0.4).abs() < 0.002 && (small[2].d[7] - 0.6).abs() < 0.002);
        assert!(small[2].d[0] < 0.55);
        assert_eq!((small[0].d[0], small[0].d[7]), (large[0].d[0], large[0].d[599]));
    }

    #[test]
    fn an_object_setting_stays_inside_its_mask() {
        let mut picture: Rgb = [0.6, 0.4, 0.2].map(|v| Plane::new(8, 2, v));
        let masks = [("sofa 1".to_string(), Plane::from_fn(8, 2, |x, _| (x < 4) as u8 as f32))];
        let j = serde_json::json!({ "objects": { "sofa 1": { "colour": -1.0 } } });
        lay_objects(&mut picture, &masks, &Settings::from_json(&j));
        assert!((picture[0].d[0] - picture[2].d[0]).abs() < 1e-4);
        assert_eq!((picture[0].d[7], picture[2].d[7]), (0.6, 0.2));
    }
}
