//! A project file (`*.hdrproj`) knows every set worked on below its folder, so that work is picked up where it was
//! left: which originals each output was made from, and how far it got. Each run leaves `set.json` in its output; the
//! project file gathers them. Counts are read from the folders every time, so they are never out of date.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const EXTENSION: &str = "hdrproj";
const RECORD: &str = "set.json";
/// Folders that never hold a set of their own.
const NOT_SETS: [&str; 7] = ["_cache", "steps", "final_toggled", "draft", "settings", "masks", "skipped"];
const DEPTH: usize = 6;

#[derive(Clone, Debug, PartialEq)]
pub struct Set {
    pub input: PathBuf,
    pub output: PathBuf,
}

/// Leave in the output a note of where its originals are.
pub fn record(input: &Path, output: &Path) -> Result<()> {
    std::fs::create_dir_all(output)?;
    let text = serde_json::to_string_pretty(&json!({ "input": plain(input) }))?;
    std::fs::write(output.join(RECORD), text).with_context(|| format!("write {RECORD} in {}", output.display()))
}

/// The path without the `\\?\` prefix Windows gives a resolved path.
fn plain(path: &Path) -> String {
    let text = path.to_string_lossy();
    text.strip_prefix(r"\\?\").unwrap_or(&text).to_string()
}

fn json_at(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn find(folder: &Path, depth: usize, all: &mut Vec<Set>) {
    if let Some(input) = json_at(&folder.join(RECORD)).and_then(|j| j["input"].as_str().map(PathBuf::from)) {
        all.push(Set { input, output: folder.to_path_buf() });
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().is_ok_and(|t| t.is_dir()) && !NOT_SETS.contains(&name.as_str()) {
            find(&entry.path(), depth - 1, all);
        }
    }
}

/// The project file for `at`: `at` itself, or the one in that folder, named after the folder if there is none yet.
fn file_for(at: &Path) -> Result<PathBuf> {
    let at = std::path::absolute(at)?;
    if at.extension().is_some_and(|e| e == EXTENSION) {
        return Ok(at);
    }
    anyhow::ensure!(at.is_dir(), "{} is neither a folder nor a .{EXTENSION} file", at.display());
    let there = std::fs::read_dir(&at)?.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == EXTENSION));
    let name = at.file_name().map_or_else(|| "sets".into(), |n| n.to_string_lossy().into_owned());
    Ok(there.unwrap_or_else(|| at.join(format!("{name}.{EXTENSION}"))))
}

/// Read the project of `at`, add every set found below its folder, save it, and give its file and sets.
pub fn update(at: &Path) -> Result<(PathBuf, Vec<Set>)> {
    let file = file_for(at)?;
    let folder = file.parent().context("a project file needs a folder")?.to_path_buf();
    let mut sets: Vec<Set> = Vec::new();
    if file.exists() {
        let kept = json_at(&file).with_context(|| format!("{} is damaged", file.display()))?;
        for s in kept["sets"].as_array().into_iter().flatten() {
            if let (Some(input), Some(output)) = (s["input"].as_str(), s["output"].as_str()) {
                sets.push(Set { input: folder.join(input), output: folder.join(output) });
            }
        }
    }
    let mut found = Vec::new();
    find(&folder, DEPTH, &mut found);
    for set in found {
        match sets.iter_mut().find(|s| s.output == set.output) {
            Some(s) => s.input = set.input,
            None => sets.push(set),
        }
    }
    sets.sort_by(|a, b| a.output.cmp(&b.output));
    // outputs under the project's folder are written relative to it, so the whole tree can be moved
    let listed: Vec<Value> = sets
        .iter()
        .map(|s| json!({ "input": plain(&s.input), "output": plain(s.output.strip_prefix(&folder).unwrap_or(&s.output)) }))
        .collect();
    std::fs::write(&file, serde_json::to_string_pretty(&json!({ "version": 1, "sets": listed }))?)?;
    Ok((file, sets))
}

/// How far a set has got.
#[derive(Debug, Default, PartialEq)]
pub struct State {
    pub finished: usize,
    pub edited: usize,
    pub skipped: usize,
}

pub fn state(output: &Path) -> State {
    let names = |folder: &str, extension: &str| -> Vec<String> {
        let entries = std::fs::read_dir(output.join(folder)).into_iter().flatten().flatten();
        entries
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == extension))
            .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .collect()
    };
    let skip = std::fs::read_to_string(output.join("skip.txt")).unwrap_or_default();
    let skipped: Vec<&str> = skip.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    // a photo left out keeps its settings, but is not counted as edited
    let edited = names("settings", "json")
        .iter()
        .filter(|n| !skipped.contains(&n.as_str()) && crate::adjust::load(output, n).is_ok_and(|s| !s.untouched()))
        .count();
    State { finished: names("final_toggled", "jpg").iter().filter(|n| *n != "contact_sheet").count(), edited, skipped: skipped.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_finds_its_sets_and_keeps_them_when_moved() {
        let root = std::env::temp_dir().join(format!("hdr-project-{}", std::process::id()));
        let (tree, moved) = (root.join("tree"), root.join("moved"));
        let out = tree.join("shoot").join("out");
        record(&root.join("originals"), &out).unwrap();
        std::fs::create_dir_all(out.join("final_toggled")).unwrap();
        for name in ["a.jpg", "b.jpg", "contact_sheet.jpg"] {
            std::fs::write(out.join("final_toggled").join(name), b"x").unwrap();
        }
        std::fs::write(out.join("skip.txt"), "c\n").unwrap();
        std::fs::create_dir_all(out.join("settings")).unwrap();
        for name in ["a", "c"] {
            std::fs::write(out.join("settings").join(format!("{name}.json")), r#"{"room_light": 0.2}"#).unwrap();
        }
        let (file, sets) = update(&tree).unwrap();
        assert_eq!(sets, [Set { input: root.join("originals"), output: out.clone() }]);
        assert_eq!(state(&out), State { finished: 2, edited: 1, skipped: 1 });
        std::fs::rename(&tree, &moved).unwrap();
        let (_, after) = update(&moved.join(file.file_name().unwrap())).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].output, moved.join("shoot").join("out"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
