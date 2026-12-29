//! Balcony furniture redrawn by a local image model. With `settings.furniture` naming what it should look like, the
//! glass shows the darkest exposure, simply brightened, and only the chairs and tables in it come from the model
//! (FLUX.2 klein through stable-diffusion.cpp, in `models/flux`). The model draws once, when the photo is written at
//! full size; its picture is kept in the cache. Asked for `as shot`, nothing is drawn: that is a plain window pull, the
//! view of the darkest exposure brightened and nothing else.

use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

const SIDE: usize = 768;
/// the value of the setting that pulls the view and draws nothing
pub const AS_SHOT: &str = "as shot";

fn kept(cache: &Path, photo: &str, what: &str) -> PathBuf {
    cache.join(format!("{photo}.furniture{what}"))
}

/// Where the model and its runner are: `HDR_FLUX`, or the nearest `models/flux` above the program.
fn folder() -> Result<PathBuf> {
    let beside = || std::env::current_exe().ok().and_then(|exe| exe.ancestors().skip(1).map(|a| a.join("models").join("flux")).find(|d| d.join("runner").is_dir()));
    std::env::var_os("HDR_FLUX").map(PathBuf::from).or_else(beside).context("no models/flux folder with the image model")
}

fn save(path: &Path, rgb: &Rgb) -> Result<()> {
    let (w, h) = (rgb[0].w, rgb[0].h);
    let im = image::RgbImage::from_fn(w as u32, h as u32, |x, y| image::Rgb(std::array::from_fn(|c| (rgb[c].d[y as usize * w + x as usize] * 255.0 + 0.5).clamp(0.0, 255.0) as u8)));
    im.save(path).with_context(|| format!("write {}", path.display()))
}

fn linear(path: &Path) -> Result<Rgb> {
    let table: [f32; 256] = std::array::from_fn(|v| crate::color::decode(v as f32 / 255.0));
    Ok(crate::io::jpeg_linear(&crate::io::jpeg_bytes(path)?, &table, 1))
}

/// Light above `knee` eases towards white.
fn roll(v: f32, knee: f32) -> f32 {
    if v > knee { knee + (1.0 - knee) * ((v - knee) / (1.0 - knee)).tanh() } else { v }
}

/// One picture from the image model: `given` changed as `prompt` says.
fn draw(models: &Path, given: &Path, drawn: &Path, prompt: &str) -> Result<Rgb> {
    let _ = std::fs::remove_file(drawn);
    let run = std::process::Command::new(models.join("runner").join("sd-cli.exe"))
        .arg("--diffusion-model").arg(models.join("flux-2-klein-4b-Q4_K_M.gguf"))
        .arg("--llm").arg(models.join("qwen_3_4b_unpacked_bf16.safetensors"))
        .arg("--vae").arg(models.join("flux2-vae.safetensors"))
        .arg("-r").arg(given)
        .arg("-p").arg(prompt)
        .args(["--cfg-scale", "1.0", "--steps", "4", "-W", "768", "-H", "768", "--seed", "7", "--offload-to-cpu", "--mmap", "--vae-tiling"])
        .arg("-o").arg(drawn)
        .output()
        .context("start the image model")?;
    let said = String::from_utf8_lossy(&run.stderr);
    anyhow::ensure!(run.status.success() && drawn.is_file(), "the image model failed: {}", said.lines().filter(|l| l.contains("[E]")).collect::<Vec<_>>().join("; "));
    linear(drawn)
}

/// Where the furniture is: the model is asked to make it red, and this is how much redder each point became.
fn painted(marked: &Rgb, given: &Rgb) -> Plane {
    let mask = Plane::from_fn(SIDE, SIDE, |x, y| {
        let i = y * SIDE + x;
        // `given` is encoded already, the model's picture is light
        let [r, g, b] = std::array::from_fn(|c| crate::color::encode(marked[c].d[i]));
        let before = given[0].d[i] - given[1].d[i].max(given[2].d[i]);
        ((r - g.max(b) - before - 0.2) / 0.15).clamp(0.0, 1.0)
    });
    // without specks
    crate::img::gauss(&mask, 1.2).map(|v| ((v - 0.35) / 0.3).clamp(0.0, 1.0))
}

/// Draw the furniture of one photo, unless it is already drawn the way asked. `view` is the darkest exposure at full
/// size and `glass` the mask of the windows, of the same size.
pub fn ensure(cache: &Path, photo: &str, view: &Path, glass: &Plane, material: &str) -> Result<()> {
    let record = kept(cache, photo, ".json");
    let made = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    if let Ok(text) = std::fs::read_to_string(&record)
        && serde_json::from_str::<serde_json::Value>(&text)?["material"] == material
        && made(&record) >= made(view)
    {
        return Ok(());
    }
    let (w, h) = (glass.w, glass.h);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, _) in glass.d.iter().enumerate().filter(|g| *g.1 > 0.5) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    anyhow::ensure!(x1 > x0, "no glass to look for furniture in");
    // furniture stands at the foot of the window: a square there, wide enough for the whole of it
    let side = (((x1 - x0) as f32 * 1.27).max((y1 - y0) as f32 * 0.6) as usize).min(w).min(h);
    let left = ((x0 + x1) / 2).saturating_sub(side / 2).min(w - side);
    let top = y1.saturating_sub(side).min(h - side);
    let full = linear(view)?;
    let crop: Rgb = std::array::from_fn(|c| {
        let p = Plane::from_fn(side, side, |x, y| full[c].d[(y + top) * w + x + left]);
        if side > SIDE { crate::img::resize_area(&p, SIDE, SIDE) } else { crate::img::resize_linear(&p, SIDE, SIDE) }
    });
    // white balance from the brightest quarter (the sunlit walls), then lifted
    let grey: Vec<f32> = (0..SIDE * SIDE).map(|i| (crop[0].d[i] + crop[1].d[i] + crop[2].d[i]) / 3.0).collect();
    let quarter = crate::img::percentile_mut(&mut grey.clone(), 75.0);
    let mut sum = [0.0f64; 3];
    for i in (0..grey.len()).filter(|&i| grey[i] > quarter) {
        for c in 0..3 {
            sum[c] += crop[c].d[i] as f64;
        }
    }
    let balance: [f32; 3] = std::array::from_fn(|c| ((sum[1] / sum[c].max(1e-9)) as f32).powf(if c == 1 { 1.0 } else { 0.7 }));
    let mut balanced: Vec<f32> = (0..SIDE * SIDE).map(|i| (0..3).map(|c| crop[c].d[i] * balance[c]).sum::<f32>() / 3.0).collect();
    let gain = 0.66 / crate::img::percentile_mut(&mut balanced, 92.0).max(1e-4);
    let input: Rgb = std::array::from_fn(|c| crop[c].map(|v| crate::color::encode(roll(v * balance[c] * gain, 0.6).clamp(0.0, 1.0))));
    let (given, drawn) = (kept(cache, photo, ".in.png"), kept(cache, photo, ".png"));
    save(&given, &input)?;

    let fraction = |v: usize, of: usize| v as f32 / of as f32;
    let place = |matched: [f32; 3]| serde_json::json!({ "material": material, "left": fraction(left, w), "top": fraction(top, h), "side": fraction(side, w), "balance": balance, "gain": gain, "matched": matched });
    if material == AS_SHOT {
        std::fs::write(record, place([1.0; 3]).to_string())?;
        return Ok(());
    }
    let models = folder()?;
    println!("{photo}: drawing the balcony furniture");
    let kept_as = "Keep every object's exact shape, size and position. Keep everything else unchanged.";
    let out = draw(&models, &given, &drawn, &format!("Make the outdoor furniture on the balcony {material}, naturally lit by soft daylight, with realistic shading. {kept_as}"))?;
    let marked = draw(&models, &given, &kept(cache, photo, ".marked.png"), "Change the colour of the outdoor chairs and tables on the balcony to pure bright red plastic, including their legs. Keep their exact shape, size and position. Keep everything else unchanged.")?;
    let mask = painted(&marked, &input);
    let covered = mask.d.iter().sum::<f32>() / mask.d.len() as f32;
    println!("{photo}: furniture covers {:.1}% of the square", covered * 100.0);
    save(&kept(cache, photo, ".mask.png"), &std::array::from_fn(|_| mask.clone()))?;
    // the model brightens as it likes: meet it half way, judged on the lit parts that are not furniture
    let matched: [f32; 3] = std::array::from_fn(|c| {
        let mut ratio: Vec<f32> = (0..SIDE * SIDE).step_by(3).filter(|&i| mask.d[i] < 0.05 && grey[i] > quarter && out[c].d[i] > 0.02).map(|i| crate::color::decode(input[c].d[i]) / out[c].d[i]).collect();
        let ratio = if ratio.len() > 100 { crate::img::percentile_mut(&mut ratio, 50.0) } else { 1.0 };
        (1.0 + (ratio - 1.0) * 0.5) * 0.92
    });
    std::fs::write(record, place(matched).to_string())?;
    Ok(())
}

/// The window view with the furniture in it, for the part `(x0, y0, width, height)` of a picture `w` by `h`. `view`
/// is that part of the darkest exposure; `exposure` is in stops.
pub fn view(cache: &Path, photo: &str, mut view: Rgb, (x0, y0, bw, bh): (usize, usize, usize, usize), (w, h): (usize, usize), exposure: f32) -> Result<Rgb> {
    let text = std::fs::read_to_string(kept(cache, photo, ".json")).with_context(|| format!("write {photo} at full size once to draw its furniture"))?;
    let j: serde_json::Value = serde_json::from_str(&text)?;
    let number = |v: &serde_json::Value| v.as_f64().unwrap_or(0.0) as f32;
    let lift = exposure.exp2();
    let gain = number(&j["gain"]) * 1.3 * lift;
    for c in 0..3 {
        let k = number(&j["balance"][c]) * gain;
        view[c].apply(|v| crate::color::encode(roll(v * k, 0.65).clamp(0.0, 1.0)));
    }
    if j["material"] == AS_SHOT {
        return Ok(view);
    }
    let drawn = linear(&kept(cache, photo, ".png"))?;
    let mask = linear(&kept(cache, photo, ".mask.png"))?;
    let mask = crate::img::gauss(&mask[0], 0.8);
    let side = ((number(&j["side"]) * w as f32).round() as usize).max(1);
    let (left, top) = ((number(&j["left"]) * w as f32).round() as usize, (number(&j["top"]) * h as f32).round() as usize);
    let sized = |p: &Plane| if side < p.w { crate::img::resize_area(p, side, side) } else { crate::img::resize_linear(p, side, side) };
    let m = sized(&mask);
    for c in 0..3 {
        let k = number(&j["matched"][c]) * lift;
        let new = sized(&drawn[c].map(|v| crate::color::encode(roll(v * k, 0.7).clamp(0.0, 1.0))));
        for y in top.max(y0)..(top + side).min(y0 + bh) {
            for x in left.max(x0)..(left + side).min(x0 + bw) {
                let (to, from) = ((y - y0) * bw + x - x0, (y - top) * side + x - left);
                view[c].d[to] += (new.d[from] - view[c].d[to]) * m.d[from].clamp(0.0, 1.0);
            }
        }
    }
    Ok(view)
}
