//! `hdr-rs mcp <input> <output>`: the live window's actions as tools of a Model Context Protocol server on standard
//! input and output (one JSON message a line), so that an assistant can look at a preview and adjust it. It works on
//! the same previews and settings files as the live window. Nothing but protocol messages may go to standard output.

use crate::adjust::{self, Settings};
use crate::live;
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::PathBuf;

pub struct Server {
    pub output: PathBuf,
    pub cache: PathBuf,
    /// the arguments that make the full-size photo of one name, run as a program of its own to keep our output clean
    pub full: Vec<String>,
}

fn tool(name: &str, about: &str, properties: Value, required: &[&str]) -> Value {
    json!({ "name": name, "description": about, "inputSchema": { "type": "object", "properties": properties, "required": required } })
}

fn tools() -> Value {
    let photo = json!({ "type": "string", "description": "photo name as list_photos gives it" });
    let settings = json!({ "type": "object", "description": format!(
        "values from -1 to 1; whole photo: {}; single things: {{\"objects\": {{\"<name>\": {{{}}}}}}}; all walls and ceilings at once: {{\"room\": {{{}}}, each 0 to 1 (smooth hides patched and stained places, renew makes a worn sofa whole)}}; to leave a surface out, add_object it under a name starting 'leave out '}}",
        format!("{}, temperature, tint (white balance), whites, blacks, style (the profile the photo starts from, one of: {}; empty for none)", adjust::NAMES.join(", "), crate::style::names().join(", ")), adjust::OBJECT_NAMES.join(", "), adjust::ROOM_NAMES.join(", ")) });
    json!([
        tool("list_photos", "Photos that have a preview, ready to adjust", json!({}), &[]),
        tool("list_objects", "The things found in a photo, largest first", json!({ "photo": photo }), &["photo"]),
        tool("add_object", "Trace something that was not detected and keep it as an object with its own settings. Give a box [left, top, right, bottom] around it, or a point [x, y] on it, in shares of the picture from 0 to 1. Returns the picture with the outline tinted: check it",
            json!({ "photo": photo, "name": { "type": "string" }, "mode": { "type": "string", "enum": ["new", "add", "cut"], "description": "new object (default), or add to / cut from the outline of the object `name`" },
                "box": { "type": "array", "items": { "type": "number" } }, "point": { "type": "array", "items": { "type": "number" } } }), &["photo"]),
        tool("copy_settings", "Give every other photo the saved whole-photo values of this one; their object values stay", json!({ "photo": photo }), &["photo"]),
        tool("remove_object", "Forget a traced object", json!({ "photo": photo, "name": { "type": "string" } }), &["photo", "name"]),
        tool("get_settings", "The saved adjustments of a photo", json!({ "photo": photo }), &["photo"]),
        tool("preview", "The preview picture with the saved adjustments, plus any given here (not saved). `mark` tints one thing to show where it is",
            json!({ "photo": photo, "settings": settings, "mark": { "type": "string" } }), &["photo"]),
        tool("set_values", "Save adjustments on top of the saved ones; only what is given changes. `reset` first clears them",
            json!({ "photo": photo, "settings": settings, "reset": { "type": "boolean" } }), &["photo"]),
        tool("make_full_size", "Write the full-size photo with the saved adjustments to final_toggled", json!({ "photo": photo }), &["photo"]),
    ])
}

/// `given` laid over `saved`, key by key, for the whole photo and for each thing.
fn merged(saved: &Settings, given: &Value) -> Settings {
    let mut all = saved.to_json();
    for (key, value) in given.as_object().into_iter().flatten() {
        if key == "room" {
            for (k, v) in value.as_object().into_iter().flatten() {
                if !all["room"].is_object() {
                    all["room"] = json!({});
                }
                all["room"][k] = v.clone();
            }
            continue;
        }
        if key == "view" {
            if !value.is_object() {
                all.as_object_mut().map(|a| a.remove("view"));
                continue;
            }
            if !all["view"].is_object() {
                all["view"] = json!({});
            }
            for (side, values) in value.as_object().into_iter().flatten() {
                if !all["view"][side].is_object() {
                    all["view"][side] = json!({});
                }
                for (k, v) in values.as_object().into_iter().flatten() {
                    all["view"][side][k] = v.clone();
                }
            }
            continue;
        }
        if key != "objects" {
            all[key] = value.clone();
            continue;
        }
        for (name, values) in value.as_object().into_iter().flatten() {
            for (k, v) in values.as_object().into_iter().flatten() {
                if !all["objects"][name].is_object() {
                    all["objects"][name] = json!({});
                }
                all["objects"][name][k] = v.clone();
            }
        }
    }
    Settings::from_json(&all)
}

/// Names that are not there would be silently ignored, so they are refused.
fn check(given: &Value, objects: &[String]) -> Result<()> {
    for (key, value) in given.as_object().into_iter().flatten() {
        if key == "objects" {
            for (name, values) in value.as_object().into_iter().flatten() {
                anyhow::ensure!(objects.contains(name), "no object called {name}");
                for k in values.as_object().into_iter().flatten().map(|v| v.0) {
                    anyhow::ensure!(adjust::OBJECT_NAMES.contains(&k.as_str()), "no object setting called {k}");
                }
            }
        } else if key == "view" {
            for (side, values) in value.as_object().into_iter().flatten() {
                anyhow::ensure!(side.parse::<u8>().is_ok(), "view layers are numbered, 1 the darkest");
                for k in values.as_object().into_iter().flatten().map(|v| v.0) {
                    anyhow::ensure!(adjust::LOOK_SLIDERS.contains(&k.as_str()) || adjust::DEVELOP.contains(&k.as_str()) || k == "opacity", "no view setting called {k}");
                }
            }
        } else if key == "room" {
            for k in value.as_object().into_iter().flatten().map(|v| v.0) {
                anyhow::ensure!(adjust::ROOM_NAMES.contains(&k.as_str()), "no room setting called {k}");
            }
        } else {
            anyhow::ensure!(adjust::NAMES.contains(&key.as_str()) || adjust::LOOK_NAMES.contains(&key.as_str()) || adjust::DEVELOP.contains(&key.as_str()) || ["spots", "crop", "furniture"].contains(&key.as_str()), "no setting called {key}");
        }
    }
    Ok(())
}

fn base64(bytes: &[u8]) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = c.iter().enumerate().fold(0u32, |n, (i, &b)| n | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { SET[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

impl Server {
    fn call(&self, name: &str, args: &Value) -> Result<Value> {
        let text = |t: String| json!([{ "type": "text", "text": t }]);
        if name == "list_photos" {
            return Ok(text(live::photos(&self.cache).join(", ")));
        }
        // only a listed name is ever made into a file name
        let photo = args["photo"].as_str().filter(|p| live::photos(&self.cache).iter().any(|n| n == p)).ok_or_else(|| anyhow!("no such photo; see list_photos"))?;
        let objects = || -> Result<Vec<String>> {
            let mut all: Vec<(f32, String)> = live::masks(&self.cache, &self.output, photo)?.into_iter().map(|(n, m)| (m.d.iter().sum(), n)).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            Ok(all.into_iter().map(|a| a.1).collect())
        };
        Ok(match name {
            "list_objects" => text(objects()?.join(", ")),
            "add_object" => {
                let numbers = |v: &Value| -> Vec<f32> { v.as_array().into_iter().flatten().filter_map(|v| v.as_f64().map(|v| v as f32)).collect() };
                let place: [f32; 4] = match (numbers(&args["box"]), numbers(&args["point"])) {
                    (b, _) if b.len() == 4 => [b[0], b[1], b[2], b[3]],
                    (_, p) if p.len() == 2 => [p[0], p[1], p[0], p[1]],
                    _ => anyhow::bail!("give box as four numbers or point as two"),
                };
                let how = live::Trace::named(args["mode"].as_str().unwrap_or(""))?;
                let object = live::add_object(&self.cache, &self.output, photo, args["name"].as_str().unwrap_or(""), place, how)?;
                let picture = live::render(&self.cache, &self.output, photo, &adjust::load(&self.output, photo)?, Some(&object))?;
                json!([{ "type": "text", "text": format!("added {object}") }, { "type": "image", "data": base64(&picture), "mimeType": "image/jpeg" }])
            }
            "remove_object" => {
                live::remove_object(&self.output, photo, args["name"].as_str().unwrap_or(""))?;
                text("removed".into())
            }
            "copy_settings" => {
                let count = live::copy_whole(&self.cache, &self.output, photo, &adjust::load(&self.output, photo)?)?;
                text(format!("copied to {count} photos"))
            }
            "get_settings" => text(adjust::load(&self.output, photo)?.to_json().to_string()),
            "preview" => {
                check(&args["settings"], &objects()?)?;
                let settings = merged(&adjust::load(&self.output, photo)?, &args["settings"]);
                let picture = live::render(&self.cache, &self.output, photo, &settings, args["mark"].as_str())?;
                json!([{ "type": "image", "data": base64(&picture), "mimeType": "image/jpeg" }])
            }
            "set_values" => {
                check(&args["settings"], &objects()?)?;
                let saved = if args["reset"].as_bool() == Some(true) { Settings::default() } else { adjust::load(&self.output, photo)? };
                let new = merged(&saved, &args["settings"]);
                adjust::save(&self.output, photo, &new)?;
                text(new.to_json().to_string())
            }
            "make_full_size" => {
                let mut command = std::process::Command::new(std::env::current_exe()?);
                let run = command.args(&self.full).args(["--only", photo]).stdin(std::process::Stdio::null()).output()?;
                anyhow::ensure!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr).trim());
                text(format!("written to {}", self.output.join("final_toggled").join(format!("{photo}.jpg")).display()))
            }
            _ => anyhow::bail!("no tool called {name}"),
        })
    }

    /// The reply to one message; none for a notification.
    pub fn answer(&self, line: &str) -> Option<Value> {
        let Ok(message) = serde_json::from_str::<Value>(line) else {
            return Some(json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": "not JSON" } }));
        };
        let id = message.get("id")?.clone();
        let params = &message["params"];
        let result = match message["method"].as_str() {
            Some("initialize") => json!({
                "protocolVersion": params["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "hdr-rs", "version": env!("CARGO_PKG_VERSION") }
            }),
            Some("ping") => json!({}),
            Some("tools/list") => json!({ "tools": tools() }),
            Some("tools/call") => match crate::recover::caught(|| self.call(params["name"].as_str().unwrap_or(""), &params["arguments"])) {
                Ok(content) => json!({ "content": content }),
                Err(e) => json!({ "content": [{ "type": "text", "text": format!("{e:#}") }], "isError": true }),
            },
            _ => return Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "unknown method" } })),
        };
        Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
    }

    pub fn serve(&self) -> Result<()> {
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            if let Some(reply) = self.answer(line.trim_start_matches('\u{feff}')) {
                let mut out = std::io::stdout().lock();
                writeln!(out, "{reply}")?;
                out.flush()?;
            }
            if crate::gpu::lost() {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_answers_and_merges() {
        let server = Server { output: "none".into(), cache: "none".into(), full: Vec::new() };
        let hello = server.answer(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#).unwrap();
        assert_eq!(hello["result"]["serverInfo"]["name"], "hdr-rs");
        assert!(server.answer(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        let bad = server.answer(r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"preview","arguments":{"photo":"..\\x"}}}"#).unwrap();
        assert_eq!(bad["result"]["isError"], true);
        let first = merged(&Settings::default(), &json!({ "objects": { "sofa 1": { "colour": -0.5 } } }));
        let second = merged(&first, &json!({ "colour": 0.25, "objects": { "sofa 1": { "light": 0.5 } } })).to_json();
        assert_eq!((second["objects"]["sofa 1"]["colour"].as_f64(), second["objects"]["sofa 1"]["light"].as_f64(), second["colour"].as_f64()), (Some(-0.5), Some(0.5), Some(0.25)));
        assert_eq!(base64(b"Man!"), "TWFuIQ==");
    }
}
