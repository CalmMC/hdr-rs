//! Carrying on after the graphics driver resets the card. The models and buffers made on it are spread through the
//! program, so the way back is a new process, told what is already done.

use anyhow::{anyhow, Result};
use std::process::ExitStatus;
use std::sync::Mutex;

/// Restarts allowed for one batch run.
pub const TRIES: u32 = 3;

const COUNT: &str = "HDR_RESTARTS";
const DEVELOPED: &str = "HDR_DEVELOPED";
const FINISHED: &str = "HDR_FINISHED";

static NOTED: Mutex<[Vec<String>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

fn before(key: &str) -> Vec<String> {
    std::env::var(key).map_or_else(|_| Vec::new(), |v| v.lines().map(str::to_string).collect())
}

pub fn developed() -> Vec<String> {
    before(DEVELOPED)
}

pub fn finished() -> Vec<String> {
    before(FINISHED)
}

pub fn note_developed(name: &str) {
    NOTED.lock().expect("progress")[0].push(name.into());
}

pub fn note_finished(name: &str) {
    NOTED.lock().expect("progress")[1].push(name.into());
}

/// Run `work`, turning a panic (which is how wgpu reports most failures) into an error.
pub fn caught<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err(anyhow!("crashed")))
}

/// Start this program again with `args`, handing over what is done, and wait for it.
pub fn again(args: &[String]) -> Result<ExitStatus> {
    let count = std::env::var(COUNT).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let [mut developed, mut finished] = NOTED.lock().expect("progress").clone();
    developed.extend(before(DEVELOPED));
    finished.extend(before(FINISHED));
    // the driver needs a moment to come back
    std::thread::sleep(std::time::Duration::from_secs(10));
    eprintln!("starting again after a graphics reset ({} photos already finished)", finished.len());
    let mut command = std::process::Command::new(std::env::current_exe()?);
    command.args(args).env(COUNT, (count + 1).to_string());
    command.env(DEVELOPED, developed.join("\n")).env(FINISHED, finished.join("\n"));
    Ok(command.status()?)
}

/// What a command ends with: its own result, unless the card was reset, when a new process takes over (at most `tries`
/// times in a row for a batch run; a window or tool server each time).
pub fn after(result: Result<()>, args: &[String], tries: Option<u32>) -> Result<()> {
    let count = std::env::var(COUNT).ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    // a server ends without an error when it gives way
    if !crate::gpu::lost() || tries.is_some_and(|most| result.is_ok() || count >= most) {
        return result;
    }
    std::process::exit(again(args)?.code().unwrap_or(1));
}
