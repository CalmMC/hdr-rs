//! Writes a layered 8-bit RGB Photoshop file: raw pixel layers, each with an optional layer mask.

use crate::img::{Plane, Rgb};
use anyhow::{Context, Result};
use std::io::Write;
use std::path::Path;

pub struct Layer<'a> {
    pub name: &'a str,
    pub rgb: &'a Rgb,
    pub mask: Option<&'a Plane>,
    pub visible: bool,
}

/// Layers stored over the whole picture, because they are meant to be painted anywhere in it.
const WHOLE: [&str; 2] = [crate::retouch::WINDOWS, crate::retouch::BALCONY];

fn bytes(p: &Plane) -> Vec<u8> {
    p.d.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect()
}

/// Pixels kept around what a mask shows, so it can be painted outwards.
const ROOM: usize = 40;

/// Top, left, bottom, right of the part of a mask that shows anything.
fn covered(m: &Plane) -> [usize; 4] {
    let mut r = [m.h, m.w, 0, 0];
    for (i, &v) in m.d.iter().enumerate() {
        if v > 0.002 {
            let (x, y) = (i % m.w, i / m.w);
            r = [r[0].min(y), r[1].min(x), r[2].max(y + 1), r[3].max(x + 1)];
        }
    }
    if r[2] == 0 {
        return [0, 0, 1, 1];
    }
    [r[0].saturating_sub(ROOM), r[1].saturating_sub(ROOM), (r[2] + ROOM).min(m.h), (r[3] + ROOM).min(m.w)]
}

/// `layers` from the bottom up; `flat` is the picture shown by programs that ignore layers.
pub fn write(path: &Path, flat: &Rgb, layers: &[Layer]) -> Result<()> {
    let (w, h) = (flat[0].w, flat[0].h);
    // a masked layer is stored only where its mask shows anything, which keeps files with many layers small
    let bounds: Vec<[usize; 4]> = layers.iter().map(|l| l.mask.filter(|_| !WHOLE.iter().any(|n| l.name.starts_with(n))).map_or([0, 0, h, w], covered)).collect();
    let rect = |out: &mut Vec<u8>, r: [usize; 4]| {
        for v in r {
            out.extend((v as u32).to_be_bytes());
        }
    };
    let mut records = Vec::new();
    records.extend((layers.len() as i16).to_be_bytes());
    let mut data = 0usize;
    for (l, &r) in layers.iter().zip(&bounds) {
        let channel = 2 + (r[2] - r[0]) * (r[3] - r[1]); // compression word and pixels
        rect(&mut records, r);
        let ids: &[i16] = if l.mask.is_some() { &[0, 1, 2, -2] } else { &[0, 1, 2] };
        records.extend((ids.len() as u16).to_be_bytes());
        for id in ids {
            records.extend(id.to_be_bytes());
            records.extend((channel as u32).to_be_bytes());
        }
        data += ids.len() * channel;
        records.extend(b"8BIMnorm");
        records.extend([255, 0, if l.visible { 0 } else { 2 }, 0]);
        let mut extra = Vec::new();
        if l.mask.is_some() {
            extra.extend(20u32.to_be_bytes());
            rect(&mut extra, r);
            extra.extend([0, 0, 0, 0]); // outside colour black, no flags, padding
        } else {
            extra.extend(0u32.to_be_bytes());
        }
        extra.extend(0u32.to_be_bytes()); // blending ranges
        let name = &l.name.as_bytes()[..l.name.len().min(255)];
        extra.push(name.len() as u8);
        extra.extend(name);
        while !extra.len().is_multiple_of(4) { // the fields before the name are multiples of four
            extra.push(0);
        }
        records.extend((extra.len() as u32).to_be_bytes());
        records.extend(extra);
    }
    let info = records.len() + data;
    let padded = info + info % 2;
    let section = u32::try_from(4 + padded + 4).context("too many layers for one PSD file")?;

    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"8BPS")?;
    f.write_all(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 3])?;
    f.write_all(&(h as u32).to_be_bytes())?;
    f.write_all(&(w as u32).to_be_bytes())?;
    f.write_all(&[0, 8, 0, 3])?;
    f.write_all(&[0; 8])?; // no colour table, no image resources
    f.write_all(&section.to_be_bytes())?;
    f.write_all(&(padded as u32).to_be_bytes())?;
    f.write_all(&records)?;
    for (l, &[top, left, bottom, right]) in layers.iter().zip(&bounds) {
        for p in l.rgb.iter().chain(l.mask) {
            f.write_all(&[0, 0])?;
            let all = bytes(p);
            for y in top..bottom {
                f.write_all(&all[y * w + left..y * w + right])?;
            }
        }
    }
    if info % 2 == 1 {
        f.write_all(&[0])?;
    }
    f.write_all(&[0; 4])?; // no global layer mask
    f.write_all(&[0, 0])?;
    for p in flat {
        f.write_all(&bytes(p))?;
    }
    f.flush()?;
    Ok(())
}
