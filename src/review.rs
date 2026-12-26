//! What kind of room each photo shows, and which finished photos are worth a look. Both go to `review.txt` in the
//! output folder, worst first. Nothing here changes a picture.

use crate::color::to_lab;
use crate::img::{resize_area, Plane, Rgb};
use crate::objects::Object;
use std::sync::Mutex;

struct Report {
    name: String,
    room: String,
    faults: Vec<String>,
    score: f32,
}

static DONE: Mutex<Vec<Report>> = Mutex::new(Vec::new());

/// Share of the picture covered by all objects whose name starts with one of `kinds`.
fn share(objects: &[Object], kinds: &[&str]) -> f32 {
    let area: f32 = objects.iter().filter(|o| kinds.iter().any(|k| o.name.starts_with(k))).map(|o| o.mask.d.iter().sum::<f32>()).sum();
    objects.first().map_or(0.0, |o| area / o.mask.d.len() as f32)
}

/// What the things in the picture say the room is. A studio shows more than one, so all that apply are named.
pub fn room(objects: &[Object]) -> String {
    let mut all = Vec::new();
    let appliances = share(objects, &["appliance", "dishwasher", "oven", "microwave", "hood"]);
    let fittings = share(objects, &["bathroom fitting"]);
    if share(objects, &["bed "]) > 0.04 {
        all.push("bedroom");
    }
    if (appliances > 0.005 && appliances + share(objects, &["counter", "cupboard"]) > 0.05) || share(objects, &["counter"]) > 0.08 {
        all.push("kitchen");
    } else if fittings > 0.02 {
        all.push("bathroom");
    }
    if share(objects, &["sofa"]) > 0.02 {
        all.push("living room");
    }
    if all.is_empty() {
        // a way through has floor to walk on; a shower cubicle shows doors and none
        all.push(if share(objects, &["door"]) > 0.06 && share(objects, &["floor"]) > 0.03 { "hallway or entrance" } else { "other" });
    }
    all.join(", ")
}

/// The share of the places `of` picks out (by index) that `wrong` holds for, and how many places there were.
fn part(n: usize, of: impl Fn(usize) -> bool, wrong: impl Fn(usize) -> bool) -> (f32, usize) {
    let (mut all, mut bad) = (0, 0);
    for i in (0..n).filter(|&i| of(i)) {
        all += 1;
        bad += wrong(i) as usize;
    }
    (bad as f32 / all.max(1) as f32, all)
}

/// Look over one finished picture. `glass` is its window mask; `objects` carry their masks at draft size.
pub fn measure(name: &str, picture: &Rgb, glass: &Plane, objects: &[Object]) {
    let Some(first) = objects.first() else { return };
    let (w, h) = (first.mask.w, first.mask.h);
    let small: Rgb = std::array::from_fn(|c| resize_area(&picture[c], w, h));
    let glass = resize_area(glass, w, h);
    let [l, a, b] = to_lab(&small);
    let of = |kinds: &[&str]| {
        objects.iter().filter(|o| kinds.iter().any(|k| o.name.starts_with(k))).fold(Plane::new(w, h, 0.0), |acc, o| acc.zip(&o.mask, f32::max))
    };
    let (white, screens) = (of(&["wall", "ceiling"]), of(&["screen"]));
    let n = w * h;
    let checks = [
        // (what is wrong, share of the places concerned, the share from which it is worth a look)
        ("blue view in the windows", part(n, |i| glass.d[i] > 0.6, |i| b.d[i] < -18.0), 0.25),
        ("colour on walls or ceiling", part(n, |i| white.d[i] > 0.6 && glass.d[i] < 0.1, |i| a.d[i].hypot(b.d[i]) > 10.0), 0.05),
        ("blown out", part(n, |i| glass.d[i] < 0.1, |i| l.d[i] > 98.5), 0.08),
        ("very dark", part(n, |_| true, |i| l.d[i] < 8.0), 0.12),
        ("blue reflection in a screen", part(n, |i| screens.d[i] > 0.6, |i| b.d[i] < -20.0), 0.2),
    ];
    let mut faults = Vec::new();
    let mut score = 0.0;
    for (what, (bad, places), limit) in checks {
        // a handful of pixels is no fault, however large a share of a tiny window they are
        if places * 200 > n && bad > limit {
            faults.push(format!("{what} {:.0}%", 100.0 * bad));
            score += bad / limit;
        }
    }
    DONE.lock().expect("review").push(Report { name: name.into(), room: room(objects), faults, score });
}

pub fn clear() {
    DONE.lock().expect("review").clear();
}

/// Take over the lines of an earlier list for photos that were finished before the program had to start again.
pub fn carry(list: &str, names: &[String]) {
    let mut done = DONE.lock().expect("review");
    for line in list.lines() {
        let Some((name, rest)) = line.split_once("  [") else { continue };
        let Some((room, faults)) = rest.split_once("]  ") else { continue };
        if names.iter().any(|n| n == name) && !done.iter().any(|r| r.name == name) {
            let faults: Vec<String> = faults.split("; ").filter(|f| *f != "nothing flagged").map(str::to_string).collect();
            done.push(Report { name: name.into(), room: room.into(), score: faults.len() as f32, faults });
        }
    }
}

/// The list for this run, the photos most in need of a look first.
pub fn text() -> Option<String> {
    let mut done = DONE.lock().expect("review");
    if done.is_empty() {
        return None;
    }
    done.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.name.cmp(&b.name)));
    let flagged = done.iter().filter(|r| !r.faults.is_empty()).count();
    let lines: String = done
        .iter()
        .map(|r| format!("{}  [{}]  {}\n", r.name, r.room, if r.faults.is_empty() { "nothing flagged".into() } else { r.faults.join("; ") }))
        .collect();
    Some(format!("{flagged} of {} photos flagged for a look\n\n{lines}", done.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::Care;

    #[test]
    fn a_room_is_named_by_its_things() {
        let thing = |name: &str, part: usize| Object { name: name.into(), care: Care::Keep, mask: Plane::from_fn(10, 10, |_, y| (y < part) as u8 as f32) };
        assert_eq!(room(&[thing("bed 1", 3), thing("sofa 1", 1)]), "bedroom, living room");
        assert_eq!(room(&[thing("bathroom fitting 1", 2)]), "bathroom");
        assert_eq!(room(&[thing("appliance 1", 1), thing("counter 1", 1)]), "kitchen");
    }
}
