//! What the page needs beyond the sliders: choosing folders and sets, running and exporting with progress, looking
//! over the results. Long work runs as a program of its own (this same one), so the page stays usable, can show how far
//! it got and can stop it.

use crate::{adjust, io, project};
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub type Reply = (&'static str, Vec<u8>);

/// The set being worked on.
#[derive(Clone)]
pub struct Current {
    pub input: PathBuf,
    pub output: PathBuf,
    pub cache: PathBuf,
}

#[derive(Default)]
struct Job {
    /// "process" or "export"; empty before the first one
    kind: &'static str,
    running: bool,
    cancel: bool,
    /// None while running, then whether everything worked
    ok: Option<bool>,
    developed: usize,
    finished: usize,
    total: usize,
    message: String,
    log: Vec<String>,
    started: Option<SystemTime>,
    child: Option<Child>,
}

impl Job {
    fn line(&mut self, line: String) {
        // "  name  stage" lines say what is being done; they are shown as such and kept out of the details
        if let Some(stage) = line.strip_prefix("  ").filter(|s| !s.starts_with(' ') && !self.kind.is_empty()) {
            self.message = stage.split_whitespace().collect::<Vec<_>>().join(" ");
            return;
        }
        // the run reports "[n/N] developed name", then "[n/N] finished name"
        if let Some((count, rest)) = line.strip_prefix('[').and_then(|l| l.split_once("] "))
            && let Some((n, all)) = count.split_once('/')
            && let (Ok(n), Ok(all)) = (n.parse(), all.parse())
            && self.kind == "process"
        {
            self.total = all;
            if rest.starts_with("developed ") {
                self.developed = n;
            } else {
                self.finished = n;
            }
        }
        self.log.push(line);
        if self.log.len() > 400 {
            self.log.drain(..100);
        }
    }
}

pub struct App {
    /// whether `/` is the step-by-step page or the sliders
    pub wizard: bool,
    pub set: Option<Current>,
    /// options given on the command line to `live`, passed on to what it starts
    pub extra: Vec<String>,
    /// changes whenever another set is chosen
    pub generation: u64,
    /// the brackets of the folder last looked at
    scanned: Vec<Vec<io::Shot>>,
    job: Arc<Mutex<Job>>,
}

/// Look settings the page offers, with the range of each.
const LOOK: [(&str, &str, f64, f64); 9] = [
    ("wall", "Wall brightness", 0.65, 0.92),
    ("hl", "Highlights kept (higher is brighter)", 0.3, 1.0),
    ("shadows", "Shadows (lower is brighter)", 0.5, 1.0),
    ("contrast", "Contrast", 0.0, 0.4),
    ("clarity", "Clarity", 0.0, 0.6),
    ("vibrance", "Vibrance", 0.0, 0.6),
    ("saturation", "Saturation", 0.8, 1.4),
    ("sharpen", "Sharpening", 0.0, 1.2),
    ("window", "Window view contrast", 0.0, 1.0),
];

const OPTIONS: &str = "options.json";

impl App {
    pub fn new(wizard: bool) -> App {
        App { wizard, set: None, extra: Vec::new(), generation: 0, scanned: Vec::new(), job: Arc::default() }
    }

    pub fn choose(&mut self, input: PathBuf, output: PathBuf, cache: Option<PathBuf>) {
        let cache = cache.unwrap_or_else(|| output.join("_cache"));
        self.set = Some(Current { input, output, cache });
        self.generation += 1;
    }

    fn current(&self) -> Result<&Current> {
        self.set.as_ref().context("choose a set first")
    }

    fn idle(&self) -> Result<()> {
        ensure!(!self.job.lock().expect("job").running, "wait for the running work to finish, or stop it");
        Ok(())
    }

    /// Stop whatever this program started.
    pub fn stop(&self) {
        let mut job = self.job.lock().expect("job");
        job.cancel = true;
        if let Some(child) = &mut job.child {
            let _ = child.kill();
        }
    }

    /// The arguments every run of the current set is started with: its folders and the options chosen for it.
    fn arguments(&self) -> Result<Vec<String>> {
        let set = self.current()?;
        let mut all = vec![text(&set.input), text(&set.output)];
        let kept = read_json(&set.output.join(OPTIONS)).unwrap_or(Value::Null);
        if !self.extra.iter().any(|a| a == "--lamps")
            && let Some(lamps) = kept["lamps"].as_str()
        {
            all.extend(["--lamps".into(), lamps.into()]);
        }
        if !self.extra.iter().any(|a| a == "--config") && set.output.join("config").join("preset_realestate.json").is_file() {
            all.extend(["--config".into(), text(&set.output.join("config"))]);
        }
        if let Some(style) = kept["style"].as_str() {
            all.extend(["--style".into(), style.into()]);
        }
        all.extend(self.extra.iter().cloned());
        Ok(all)
    }

    /// Run the commands one after another on a thread of their own; `after` follows each one that worked.
    fn launch(&self, kind: &'static str, commands: Vec<Vec<String>>, after: impl Fn(usize) -> Result<()> + Send + 'static) -> Result<()> {
        self.idle()?;
        ensure!(!commands.is_empty(), "nothing to do");
        let exe = std::env::current_exe()?;
        let job = self.job.clone();
        *job.lock().expect("job") =
            Job { kind, running: true, total: if kind == "process" { 0 } else { commands.len() }, started: Some(SystemTime::now()), ..Job::default() };
        std::thread::spawn(move || {
            let mut failed = 0;
            for (i, args) in commands.iter().enumerate() {
                if job.lock().expect("job").cancel {
                    break;
                }
                let done = run_one(&exe, args, &job).and_then(|()| after(i));
                let mut j = job.lock().expect("job");
                if let Err(e) = done {
                    if !j.cancel {
                        failed += 1;
                        j.line(format!("{e:#}"));
                    }
                } else if kind != "process" {
                    j.finished += 1;
                }
            }
            let mut j = job.lock().expect("job");
            j.running = false;
            j.ok = Some(failed == 0 && !j.cancel);
            j.message = if j.cancel {
                "Stopped. What was already made is kept.".into()
            } else if failed > 0 {
                "Finished with problems; see the details below.".into()
            } else {
                "Done.".into()
            };
        });
        Ok(())
    }

    /// The profile the set was given.
    pub fn style(&self) -> String {
        let given = self.extra.iter().position(|a| a == "--style").and_then(|i| self.extra.get(i + 1).cloned());
        let kept = self.set.as_ref().and_then(|s| read_json(&s.output.join(OPTIONS)));
        given.or_else(|| kept.and_then(|k| k["style"].as_str().map(str::to_string))).unwrap_or_else(|| {
            // the starting look when nothing was chosen
            const USUAL: &str = "Crisp Room";
            if crate::style::names().iter().any(|n| n == USUAL) { USUAL.to_string() } else { String::new() }
        })
    }

    /// Make what each of `styles` needs in the cache, for one photo or the whole set, so that choosing it is instant.
    pub fn prepare(&self, only: Option<&str>, styles: &[String]) -> Result<()> {
        let base = self.arguments()?;
        let commands = styles
            .iter()
            .map(|style| {
                let mut args = base.clone();
                args.extend(["--style".into(), style.clone(), "--prepare".into()]);
                if let Some(name) = only {
                    args.extend(["--only".into(), name.into()]);
                }
                args
            })
            .collect();
        self.launch("prepare", commands, |_| Ok(()))
    }

    /// The full-size photo of one name, with its saved settings.
    pub fn export_one(&self, name: &str) -> Result<()> {
        let mut args = vec!["full".to_string()];
        args.extend(self.arguments()?);
        args.extend(["--only".into(), name.into()]);
        self.launch("export", vec![args], |_| Ok(()))
    }

    fn start(&self, asked: &HashMap<&str, String>) -> Result<()> {
        self.idle()?;
        let set = self.current()?.clone();
        std::fs::create_dir_all(&set.output)?;
        let get = |k: &str| asked.get(k).map(String::as_str).unwrap_or_default();
        if let Some(skip) = asked.get("skip") {
            let lines: String = skip.split(',').filter(|s| !s.is_empty()).map(|s| format!("{s}\n")).collect();
            std::fs::write(set.output.join("skip.txt"), lines)?;
        }
        let lamps = if ["original", "off"].contains(&get("lamps")) { get("lamps") } else { "clean" };
        std::fs::write(set.output.join(OPTIONS), serde_json::to_string_pretty(&json!({ "lamps": lamps, "style": get("style") }))?)?;
        if let Some(look) = asked.get("look") {
            write_look(&set.output, &serde_json::from_str(look)?)?;
        }
        let mut args = self.arguments()?;
        args.push("--watch".into());
        if get("psd") == "1" {
            args.push("--psd".into());
        }
        if get("fresh") == "1" {
            args.push("--fresh".into());
        }
        if let Ok(n @ 1..=8) = get("jobs").parse::<usize>() {
            args.extend(["--jobs".into(), n.to_string()]);
        }
        self.launch("process", vec![args], |_| Ok(()))
    }

    fn export(&self, dest: &str, names: &str) -> Result<()> {
        self.idle()?;
        let set = self.current()?.clone();
        ensure!(Path::new(dest).is_absolute(), "give the full path of a folder to export to");
        let dest = PathBuf::from(dest);
        ensure!(!within(&dest, &set.input), "the originals' folder is never written to; choose another place");
        std::fs::create_dir_all(&dest).with_context(|| format!("create {}", dest.display()))?;
        let have = crate::live::photos(&set.cache);
        let names: Vec<String> = names.split(',').filter(|n| have.iter().any(|h| h == n)).map(str::to_string).collect();
        let base = self.arguments()?;
        let commands = names
            .iter()
            .map(|n| {
                let mut args = vec!["full".to_string()];
                args.extend(base.iter().cloned());
                args.extend(["--only".into(), n.clone()]);
                args
            })
            .collect();
        let finals = set.output.join("final_toggled");
        self.launch("export", commands, move |i| {
            let file = format!("{}.jpg", names[i]);
            if !same(&finals, &dest) {
                std::fs::copy(finals.join(&file), dest.join(&file)).with_context(|| format!("copy {file}"))?;
            }
            Ok(())
        })
    }

    fn state(&self) -> Value {
        let job = self.job.lock().expect("job");
        let share = match (job.kind, job.total) {
            (_, 0) => 0.0,
            ("process", all) => (job.developed + job.finished) as f64 / (2 * all) as f64,
            (_, all) => job.finished as f64 / all as f64,
        };
        // the newest step picture of this run
        let step = self.set.as_ref().filter(|_| job.kind == "process").and_then(|set| {
            std::fs::read_dir(set.output.join("steps"))
                .ok()?
                .flatten()
                .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.file_name().into_string().ok()?)))
                .filter(|(made, name)| name.ends_with(".jpg") && job.started.is_some_and(|s| *made >= s))
                .max()
                .map(|s| s.1)
        });
        json!({
            "set": self.set.as_ref().map(|s| json!({ "input": text(&s.input), "output": text(&s.output) })),
            "job": {
                "kind": job.kind, "running": job.running, "ok": job.ok, "share": share, "developed": job.developed,
                "finished": job.finished, "total": job.total, "message": job.message, "step": step,
                "log": job.log.iter().rev().take(60).rev().collect::<Vec<_>>(),
            },
        })
    }

    /// Answer a `/api/` request; `own` says it came from our own page.
    pub fn handle(&mut self, path: &str, asked: &HashMap<&str, String>, own: bool) -> Result<Reply> {
        let get = |k: &str| asked.get(k).map(String::as_str).unwrap_or_default();
        // pictures are fetched by the page's <img> tags, which cannot send a header; they only show what was chosen
        match path {
            "/api/thumb" => {
                let i: usize = get("i").parse()?;
                let group = self.scanned.get(i).context("no such set")?;
                return Ok(("image/jpeg", thumbnail(&group[group.len() / 2].path)?));
            }
            "/api/image" => {
                let set = self.current()?;
                let name = get("name");
                ensure!(crate::live::photos(&set.cache).iter().any(|p| p == name), "no such photo");
                let file = set.output.join("final_toggled").join("preview").join(format!("{name}.jpg"));
                return Ok(("image/jpeg", std::fs::read(file)?));
            }
            _ => {}
        }
        ensure!(own, "only this program's own page may ask that");
        let value = match path {
            "/api/state" => self.state(),
            "/api/home" => json!({ "recent": recent(), "system": system(), "look": look_fields(), "styles": crate::style::names() }),
            "/api/browse" => browse(get("path"))?,
            "/api/scan" => {
                let input = PathBuf::from(get("path"));
                ensure!(input.is_absolute() && input.is_dir(), "choose a folder of photos");
                self.scanned = io::brackets(&input)?;
                let output = PathBuf::from(get("output"));
                let skip = std::fs::read_to_string(output.join("skip.txt")).unwrap_or_default();
                let sets: Vec<Value> = self
                    .scanned
                    .iter()
                    .map(|g| {
                        let name = io::bracket_name(g);
                        let skipped = skip.lines().any(|l| l.trim() == name);
                        json!({ "name": name, "frames": g.len(), "ev": g.iter().map(|s| s.ev).collect::<Vec<_>>(), "skipped": skipped })
                    })
                    .collect();
                json!(sets)
            }
            "/api/use" => {
                self.idle()?;
                let (input, output) = (PathBuf::from(get("input")), PathBuf::from(get("output")));
                ensure!(input.is_absolute() && input.is_dir(), "the folder of originals was not found: {}", input.display());
                ensure!(output.is_absolute(), "give the full path of a folder for the results");
                ensure!(!within(&output, &input), "results go outside the originals' folder, which is never written to");
                project::record(&input, &output)?;
                remember(&output);
                self.choose(input, output, None);
                self.state()
            }
            "/api/project" => {
                let (file, sets) = project::update(Path::new(get("path")))?;
                for set in &sets {
                    remember(&set.output);
                }
                json!({ "file": text(&file), "sets": sets.iter().map(|s| describe(&s.input, &s.output)).collect::<Vec<_>>() })
            }
            "/api/start" => {
                self.start(asked)?;
                self.state()
            }
            "/api/cancel" => {
                self.stop();
                json!("stopping")
            }
            "/api/results" => {
                let set = self.current()?;
                let review = std::fs::read_to_string(set.output.join("review.txt")).unwrap_or_default();
                let skip = std::fs::read_to_string(set.output.join("skip.txt")).unwrap_or_default();
                let photos: Vec<Value> = crate::live::photos(&set.cache)
                    .into_iter()
                    .filter(|n| set.output.join("final_toggled").join(format!("{n}.jpg")).is_file())
                    .map(|n| {
                        // a line of the review is "name  [kind of room]  what to look at"
                        let notes: Vec<&str> = review
                            .lines()
                            .filter_map(|l| l.strip_prefix(n.as_str())?.strip_prefix(' '))
                            .map(str::trim)
                            .filter(|l| !l.ends_with("nothing flagged"))
                            .collect();
                        let skipped = skip.lines().any(|l| l.trim() == n);
                        let edited = adjust::load(&set.output, &n).is_ok_and(|s| !s.untouched());
                        json!({ "name": n, "notes": notes, "skipped": skipped, "edited": edited })
                    })
                    .collect();
                json!({ "photos": photos, "output": text(&set.output) })
            }
            "/api/skip" => {
                let set = self.current()?;
                let name = get("name");
                ensure!(crate::live::photos(&set.cache).iter().any(|p| p == name), "no such photo");
                let file = set.output.join("skip.txt");
                let kept = std::fs::read_to_string(&file).unwrap_or_default();
                let mut lines: Vec<&str> = kept.lines().map(str::trim).filter(|l| !l.is_empty() && *l != name).collect();
                if get("on") == "0" {
                    lines.push(name);
                }
                std::fs::write(file, lines.iter().map(|l| format!("{l}\n")).collect::<String>())?;
                json!("kept")
            }
            "/api/export" => {
                self.export(get("dest"), get("names"))?;
                self.state()
            }
            "/api/reveal" => {
                let folder = PathBuf::from(get("path"));
                ensure!(folder.is_absolute() && folder.is_dir(), "no such folder");
                Command::new("explorer").arg(std::path::absolute(folder)?).spawn()?;
                json!("opened")
            }
            _ => bail!("not found"),
        };
        Ok(("application/json", serde_json::to_vec(&value)?))
    }
}

fn run_one(exe: &Path, args: &[String], job: &Arc<Mutex<Job>>) -> Result<()> {
    let mut child = Command::new(exe).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let out = child.stdout.take().context("output")?;
    let errors = child.stderr.take().context("errors")?;
    {
        let mut j = job.lock().expect("job");
        if j.cancel {
            let _ = child.kill();
        }
        j.child = Some(child);
    }
    std::thread::scope(|s| {
        s.spawn(|| BufReader::new(errors).lines().map_while(|l| l.ok()).for_each(|l| job.lock().expect("job").line(l)));
        BufReader::new(out).lines().map_while(|l| l.ok()).for_each(|l| job.lock().expect("job").line(l));
    });
    let child = job.lock().expect("job").child.take();
    let status = child.ok_or_else(|| anyhow!("lost the running program"))?.wait()?;
    ensure!(status.success(), "a step failed ({status})");
    Ok(())
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// The path as far as it exists with links and `..` resolved, the rest added on, in lower case (Windows names).
fn real(path: &Path) -> String {
    let mut there = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut rest = Vec::new();
    loop {
        if let Ok(full) = there.canonicalize() {
            let mut all = full;
            all.extend(rest.iter().rev());
            return text(&all).to_lowercase();
        }
        let Some(name) = there.file_name().map(|n| n.to_os_string()) else { return text(path).to_lowercase() };
        rest.push(name);
        there.pop();
    }
}

fn within(path: &Path, folder: &Path) -> bool {
    Path::new(&real(path)).starts_with(real(folder))
}

fn same(a: &Path, b: &Path) -> bool {
    real(a) == real(b)
}

/// Where the list of recent sets is kept: `HDR_STATE`, or this user's local application data.
fn state_file() -> Option<PathBuf> {
    let folder = std::env::var_os("HDR_STATE").map(PathBuf::from).or_else(|| std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("hdr-rs")))?;
    Some(folder.join("recent.json"))
}

fn remembered() -> Vec<String> {
    state_file().and_then(|f| read_json(&f)).and_then(|j| serde_json::from_value(j).ok()).unwrap_or_default()
}

fn remember(output: &Path) {
    let Some(file) = state_file() else { return };
    let mut all = remembered();
    let new = text(output);
    all.retain(|o| !o.eq_ignore_ascii_case(&new));
    all.insert(0, new);
    all.truncate(20);
    if let Some(folder) = file.parent() {
        let _ = std::fs::create_dir_all(folder);
    }
    let _ = std::fs::write(file, serde_json::to_string_pretty(&all).unwrap_or_default());
}

fn describe(input: &Path, output: &Path) -> Value {
    let s = project::state(output);
    json!({ "input": text(input), "output": text(output), "finished": s.finished, "edited": s.edited, "skipped": s.skipped, "missing": !input.is_dir() })
}

fn recent() -> Vec<Value> {
    remembered()
        .iter()
        .filter_map(|output| {
            let output = Path::new(output);
            let input = read_json(&output.join("set.json"))?["input"].as_str().map(PathBuf::from)?;
            Some(describe(&input, output))
        })
        .collect()
}

/// What the program needs to run, and whether it is there.
fn system() -> Value {
    let exe = std::env::current_exe().unwrap_or_default();
    let beside = |parts: &[&str]| {
        exe.ancestors().skip(1).map(|a| parts.iter().fold(a.to_path_buf(), |p, part| p.join(part))).find(|p| p.is_file()).map(|p| text(&p))
    };
    json!({
        "gpu": crate::gpu::init().map(|g| g.name.clone()).ok(),
        "config": beside(&["config", "preset_realestate.json"]),
        "segmenter": crate::segment::FOLDERS.iter().find_map(|m| beside(&["models", m, "model.safetensors"])),
        "tracer": beside(&["models", "mask-tracer", "mobile_sam-tiny-vitt.safetensors"]),
    })
}

fn preset() -> Result<Value> {
    let file = crate::find_config()?.join("preset_realestate.json");
    read_json(&file).with_context(|| format!("read {}", file.display()))
}

fn look_fields() -> Vec<Value> {
    let preset = preset().unwrap_or(Value::Null);
    LOOK.iter()
        .filter_map(|&(key, label, low, high)| Some(json!({ "key": key, "label": label, "min": low, "max": high, "value": preset[key].as_f64()? })))
        .collect()
}

/// A set with its own look gets its own `config` folder; one left at the defaults has none.
fn write_look(output: &Path, chosen: &Value) -> Result<()> {
    let mut preset = preset()?;
    let mut changed = false;
    for (key, _, low, high) in LOOK {
        if let (Some(v), Some(was)) = (chosen[key].as_f64(), preset[key].as_f64())
            && (v - was).abs() > 1e-6
        {
            preset[key] = json!(v.clamp(low, high));
            changed = true;
        }
    }
    let folder = output.join("config");
    if !changed {
        for file in ["preset_realestate.json", "lens_profile.json"] {
            if folder.join(file).is_file() {
                std::fs::remove_file(folder.join(file))?;
            }
        }
        return Ok(());
    }
    std::fs::create_dir_all(&folder)?;
    std::fs::write(folder.join("preset_realestate.json"), serde_json::to_string_pretty(&preset)?)?;
    let lens = crate::find_config()?.join("lens_profile.json");
    if lens.is_file() {
        std::fs::copy(lens, folder.join("lens_profile.json"))?;
    }
    Ok(())
}

/// The folders in a folder, with how many photos and which project files are there. An empty path lists the drives.
fn browse(path: &str) -> Result<Value> {
    if path.is_empty() {
        let drives: Vec<String> = ('A'..='Z').map(|c| format!("{c}:\\")).filter(|d| Path::new(d).is_dir()).collect();
        let home = std::env::var("USERPROFILE").ok();
        return Ok(json!({ "path": "", "parent": null, "folders": drives.iter().map(|d| json!({ "name": d, "path": d })).collect::<Vec<_>>(), "home": home, "photos": 0, "projects": [] }));
    }
    let at = Path::new(path);
    ensure!(at.is_absolute(), "give a full path");
    let (mut folders, mut projects, mut photos) = (Vec::new(), Vec::new(), 0);
    for entry in std::fs::read_dir(at).with_context(|| format!("open {path}"))?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let full = text(&entry.path());
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            if !name.starts_with('$') && !name.starts_with('.') && name != "System Volume Information" {
                folders.push((name.to_lowercase(), json!({ "name": name, "path": full })));
            }
        } else if let Some(ext) = entry.path().extension().map(|e| e.to_string_lossy().to_lowercase()) {
            if ["arw", "jpg", "jpeg"].contains(&ext.as_str()) {
                photos += 1;
            } else if ext == project::EXTENSION {
                projects.push(json!({ "name": name, "path": full }));
            }
        }
    }
    folders.sort_by(|a, b| a.0.cmp(&b.0));
    let parent = at.parent().map(text).unwrap_or_default();
    Ok(json!({ "path": path, "parent": parent, "folders": folders.into_iter().map(|f| f.1).collect::<Vec<_>>(), "photos": photos, "projects": projects }))
}

/// The small picture the camera stored in the file.
fn thumbnail(path: &Path) -> Result<Vec<u8>> {
    use exif::{In, Tag};
    let data = exif::Reader::new().read_from_container(&mut BufReader::new(std::fs::File::open(path)?))?;
    let number = |t: Tag| data.get_field(t, In::THUMBNAIL).and_then(|f| f.value.get_uint(0)).map(|v| v as usize);
    let (from, length) = (number(Tag::JPEGInterchangeFormat).context("no small picture")?, number(Tag::JPEGInterchangeFormatLength).context("no small picture")?);
    Ok(data.buf().get(from..from + length).context("small picture out of range")?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_follows_the_two_passes() {
        let mut job = Job { kind: "process", ..Job::default() };
        for line in ["GPU: card", "[1/4] developed a in 2s", "[2/4] developed b in 2s", "[1/4] finished a in 3s"] {
            job.line(line.into());
        }
        assert_eq!((job.developed, job.finished, job.total), (2, 1, 4));
    }

    #[test]
    fn a_folder_inside_the_originals_is_recognised() {
        let root = std::env::temp_dir();
        assert!(within(&root.join("Shoot").join("new").join("out"), &root.join("shoot")));
        assert!(within(&root.join("shoot").join("x").join(".."), &root.join("shoot")));
        assert!(!within(&root.join("shoot-results"), &root.join("shoot")));
    }

    #[test]
    fn only_the_own_page_may_ask() {
        let mut app = App::new(true);
        assert!(app.handle("/api/browse", &HashMap::new(), false).is_err());
        assert!(app.handle("/api/state", &HashMap::new(), true).is_ok());
    }
}
