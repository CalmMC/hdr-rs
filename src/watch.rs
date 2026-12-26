//! With `--watch`, a small picture is saved after each step, in `<output>/steps`, for watching a run as it happens.
//! It only reads, so photos come out the same with it or without it.

use crate::img::{scale_area, Rgb};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

static FOLDER: Mutex<Option<PathBuf>> = Mutex::new(None);
static NUMBER: AtomicUsize = AtomicUsize::new(0);

pub fn set(folder: Option<PathBuf>) {
    NUMBER.store(0, Ordering::Relaxed);
    *FOLDER.lock().expect("watch folder") = folder;
}

pub fn on() -> bool {
    FOLDER.lock().expect("watch folder").is_some()
}

/// Save what the picture looks like after the step called `label`. A step that cannot be saved is only reported.
pub fn step(label: &str, picture: &Rgb) {
    let Some(folder) = FOLDER.lock().expect("watch folder").clone() else { return };
    let k = (720.0 / picture[0].h as f64).min(1.0);
    let small: Rgb = std::array::from_fn(|c| scale_area(&picture[c], k));
    let label: String = label.chars().map(|c| if c.is_alphanumeric() || " ()-".contains(c) { c } else { '_' }).collect();
    let file = folder.join(format!("{:04} {} {label}.jpg", NUMBER.fetch_add(1, Ordering::Relaxed), crate::prof::current()));
    if let Err(e) = std::fs::create_dir_all(&folder).map_err(anyhow::Error::from).and_then(|()| crate::io::save_jpeg(&file, &small, 85)) {
        eprintln!("watch: {e:#}");
    }
}
