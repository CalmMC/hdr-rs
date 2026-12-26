//! Turn the soft window mask into straight-sided panes that reach the frames. A soft, rounded mask leaves a rim in
//! each pane where the view and room exposures mix (blue outlines, dim rounded patches).

use crate::img::*;

const SEARCH: f32 = 0.02; // how far (fraction of width) a side may move out to meet the frame
const MIN_AREA: f32 = 0.002; // smallest pane (fraction of the picture)
const AGREE: f32 = 0.82; // a pane and its fitted four-sided outline must overlap this much (shared / combined area)
const TILT_STEP: f32 = 0.04;
const TILT_GAIN: f32 = 1.25; // how much clearer a tilted edge must be to win
const LEAN: f32 = 0.5; // largest slope of a side away from level or upright

/// Line `v = a + b * u` through (u, v) points, refitted twice without the points far from it.
fn fit(pts: &[(f32, f32)]) -> Option<(f32, f32)> {
    let mut used = pts.to_vec();
    let mut line = (0.0, 0.0);
    for pass in 0..3 {
        if used.len() < 8 {
            return None;
        }
        let n = used.len() as f64;
        let (mu, mv) = used.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 as f64 / n, s.1 + p.1 as f64 / n));
        let (uv, uu) = used.iter().fold((0.0, 0.0), |s, p| {
            let (du, dv) = (p.0 as f64 - mu, p.1 as f64 - mv);
            (s.0 + du * dv, s.1 + du * du)
        });
        let b = uv / uu.max(1e-9);
        line = ((mv - b * mu) as f32, b as f32);
        if pass < 2 {
            let mut off: Vec<f32> = used.iter().map(|p| (p.1 - line.0 - line.1 * p.0).abs()).collect();
            let limit = (2.0 * median(&off)).max(2.0);
            off.clear();
            used.retain(|p| (p.1 - line.0 - line.1 * p.0).abs() <= limit);
        }
    }
    Some(line)
}

/// Move a side outwards (`sign`) to the first clear edge of the scene. `along_x`: the side runs horizontally.
fn to_frame(z: &Plane, line: (f32, f32), from: f32, to: f32, sign: f32, along_x: bool) -> (f32, f32) {
    // A dark object against the frame can tilt the fitted side, so nearby tilts are tried about its middle as well.
    let middle = (from + to) / 2.0;
    let (straight, base) = edge_at(z, line, from, to, sign, along_x);
    let mut chosen = (straight, base);
    for step in [-4, -3, -2, -1, 1, 2, 3, 4] {
        let slope = line.1 + step as f32 * TILT_STEP;
        if slope.abs() > LEAN {
            continue;
        }
        let tilted = (line.0 + (line.1 - slope) * middle, slope);
        let (moved, score) = edge_at(z, tilted, from, to, sign, along_x);
        if score > chosen.1 && score > TILT_GAIN * base {
            chosen = (moved, score);
        }
    }
    chosen.0
}

fn edge_at(z: &Plane, line: (f32, f32), from: f32, to: f32, sign: f32, along_x: bool) -> ((f32, f32), f32) {
    let reach = (SEARCH * z.w as f32) as i32;
    let at = |u: f32, v: f32| {
        let (x, y) = if along_x { (u, v) } else { (v, u) };
        z.d[(y.round().max(0.0) as usize).min(z.h - 1) * z.w + (x.round().max(0.0) as usize).min(z.w - 1)]
    };
    let first = -(reach / 6);
    let score: Vec<f32> = (first..=reach)
        .map(|d| {
            let (mut sum, mut n) = (0.0, 0);
            let mut u = from;
            while u <= to {
                let v = line.0 + line.1 * u + sign * d as f32;
                sum += (at(u, v + 2.0) - at(u, v - 2.0)).abs().min(1.5);
                n += 1;
                u += 2.0;
            }
            sum / n.max(1) as f32
        })
        .collect();
    let best = score.iter().copied().fold(0.0, f32::max);
    if best < 0.15 {
        return (line, 0.0);
    }
    let pick = (0..score.len())
        .find(|&i| score[i] >= 0.6 * best && score[i] >= *score.get(i + 1).unwrap_or(&0.0) && (i == 0 || score[i] >= score[i - 1]))
        .unwrap_or_else(|| score.iter().position(|&s| s == best).expect("non-empty"));
    ((line.0 + sign * (first + pick as i32) as f32, line.1), score[pick])
}

const BAR_STEPS: [f32; 3] = [1.5, 1.0, 0.5]; // levels above the frame bars tried as the edge of glass, in stops
const BAR_WIDTH: f32 = 0.025; // widest frame bar between a pane and its neighbour (fraction of picture width)
const SPLAY: f32 = 0.12; // most two upright sides of one pane may lean apart (a floor reflection fans out)
const EDGE_BAND: f32 = 0.012; // strip along a pane's outline (fraction of picture width) checked for frame
const ASTRAY: f32 = 0.12; // how far a level side may differ in slope from what the other bars of the window say
const BAR_EVEN: f32 = 1.2; // most a frame bar varies along its height, in stops
const BAR_DEEP: f32 = 2.2; // a pale frame in the glare is no further than this below the view
const BAR_STEP: f32 = 0.6; // how much darker than the view on both sides it is
const CELL_AGREE: f32 = 0.85; // how closely a cell between frame bars must follow a four-sided outline

/// Add the panes the brightness rule missed. A pale view can be no brighter than the lit room, but it is still
/// clearly brighter than the frame bars that enclose it, so every cell of the window grid next to panes already
/// found can be picked out by the bars around it.
/// Returns the area under the window, where anything bright is something in the room, and the cells themselves.
fn grid_cells(m: &mut Plane, z: &Plane, blocked: &Plane) -> (Plane, Plane) {
    let (w, h) = (m.w, m.h);
    let (lab, st) = components(&m.map(|v| (v > 0.5) as u8 as f32));
    let found: Vec<bool> = st
        .iter()
        .enumerate()
        .map(|(k, s)| k > 0 && s.area as f32 >= MIN_AREA * (w * h) as f32 && s.area as f32 >= 0.5 * (s.w * s.h) as f32)
        .collect();
    let panes: Vec<_> = st.iter().zip(&found).filter(|p| *p.1).map(|p| p.0).collect();
    let mut under = Plane::new(w, h, 0.0);
    if panes.is_empty() {
        return (under, Plane::new(w, h, 0.0));
    }
    let inside = Plane::from_vec(w, h, lab.iter().map(|&l| found[l as usize] as u8 as f32).collect());
    let (near, far) = (dilate(&inside, &Elem::rect(7, 7)), dilate(&inside, &Elem::rect(31, 31)));
    let ring: Vec<f32> = (0..w * h).filter(|&i| far.d[i] > 0.5 && near.d[i] < 0.5 && blocked.d[i] < 0.5).map(|i| z.d[i]).collect();
    if ring.len() < 100 {
        return (under, Plane::new(w, h, 0.0));
    }
    let mut lowest = vec![0usize; w]; // per column of the picture, where the glass of accepted cells ends
    let mut kept = Plane::new(w, h, 0.0);
    let mut sides: Vec<[(f32, f32); 4]> = Vec::new(); // left, right, top, bottom of every accepted cell
    let bars = percentile(&ring, 10.0).min(0.0); // frames are never brighter than the wall tone
    let sizes = |f: &dyn Fn(&&Stat) -> f32| median(&panes.iter().map(f).collect::<Vec<_>>());
    let (area, tall) = (sizes(&|s| s.area as f32), sizes(&|s| s.h as f32));
    let left = panes.iter().map(|s| s.x).min().unwrap_or(0) as f32;
    let right = panes.iter().map(|s| s.x + s.w).max().unwrap_or(0) as f32;
    let top = panes.iter().map(|s| s.y).min().unwrap_or(0) as f32;
    let bottom = panes.iter().map(|s| s.y + s.h).max().unwrap_or(0) as f32;
    let wide = sizes(&|s| s.w as f32);
    let margin = (BAR_WIDTH * w as f32) as usize;
    let mut joined = dilate(&inside, &Elem::rect(2 * margin + 1, 2 * margin + 1));
    let soft_z = gauss(z, 1.0);
    // one level does not suit every part of a window, so cells that hold up at any of them are kept
    // sides of accepted cells with the rows below them: the upright bars carry on there, even where they are sunlit
    let mut columns: Vec<((f32, f32), (f32, f32), usize, usize)> = Vec::new();
    for step in BAR_STEPS.into_iter().chain(BAR_STEPS) {
    let mut open = soft_z.zip(blocked, |z, b| (z > bars + step && b < 0.5) as u8 as f32);
    for &(l, r, from, to) in &columns {
        for y in from..to.min(h) {
            for side in [l.0 + l.1 * y as f32 - 4.0, r.0 + r.1 * y as f32 + 4.0] {
                let x = side.round() as isize;
                for x in (x - 1).max(0)..(x + 2).min(w as isize) {
                    open.d[y * w + x as usize] = 0.0;
                }
            }
        }
    }
    let (cells, stc) = components(&open);
    for (k, s) in stc.iter().enumerate().skip(1) {
        let centre = s.x as f32 + s.w as f32 / 2.0;
        let placed = centre > left - 0.25 * (right - left)
            && centre < right + 0.25 * (right - left)
            && s.y as f32 > top - 0.2 * tall
            && (s.y as f32) < bottom + 1.5 * tall
            && s.h as f32 > 0.4 * tall
            && 4 * s.w > s.h;
        if !placed || (s.area as f32) < 0.2 * area || s.area as f32 > 4.0 * area || s.w as f32 > 1.6 * wide {
            continue;
        }
        // fill the dark details of the view: a pixel belongs if the cell surrounds it along its row and its column
        let mine = |x: usize, y: usize| cells[y * w + x] == k as u32;
        let rows: Vec<Option<(usize, usize)>> = (s.y..s.y + s.h)
            .map(|y| Some(((s.x..s.x + s.w).find(|&x| mine(x, y))?, (s.x..s.x + s.w).rev().find(|&x| mine(x, y))?)))
            .collect();
        let cols: Vec<Option<(usize, usize)>> = (s.x..s.x + s.w)
            .map(|x| Some(((s.y..s.y + s.h).find(|&y| mine(x, y))?, (s.y..s.y + s.h).rev().find(|&y| mine(x, y))?)))
            .collect();
        let filled = |x: usize, y: usize| {
            matches!(rows[y - s.y], Some((a, b)) if x >= a && x <= b) && matches!(cols[x - s.x], Some((a, b)) if y >= a && y <= b)
        };
        let (mut left_pts, mut right_pts, mut top_pts, mut bottom_pts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for y in s.y + s.h / 10..s.y + s.h - s.h / 10 {
            if let Some((a, b)) = rows[y - s.y] {
                left_pts.push((y as f32, a as f32));
                right_pts.push((y as f32, b as f32));
            }
        }
        for x in s.x + s.w / 10..s.x + s.w - s.w / 10 {
            if let Some((a, b)) = cols[x - s.x] {
                top_pts.push((x as f32, a as f32));
                bottom_pts.push((x as f32, b as f32));
            }
        }
        let (Some(l), Some(r), Some(t), Some(b)) = (fit(&left_pts), fit(&right_pts), fit(&top_pts), fit(&bottom_pts)) else { continue };
        if [l.1, r.1, t.1, b.1].iter().any(|slope| slope.abs() > LEAN) || (l.1 - r.1).abs() > SPLAY {
            continue;
        }
        let (mut shared, mut combined, mut lit, mut all) = (0u32, 0u32, 0u32, 0u32);
        for y in s.y..s.y + s.h {
            for x in s.x..s.x + s.w {
                let (fx, fy) = (x as f32, y as f32);
                let fitted = fx >= l.0 + l.1 * fy && fx <= r.0 + r.1 * fy && fy >= t.0 + t.1 * fx && fy <= b.0 + b.1 * fx;
                let here = filled(x, y);
                shared += (fitted && here) as u32;
                combined += (fitted || here) as u32;
                all += here as u32;
                lit += mine(x, y) as u32;
            }
        }
        if (shared as f32) < CELL_AGREE * combined as f32 || (lit as f32) < 0.55 * all as f32 {
            continue;
        }
        // only cells a frame bar away from a pane belong to the same window
        let beside = (s.y..s.y + s.h).flat_map(|y| (s.x..s.x + s.w).map(move |x| (x, y))).filter(|&(x, y)| filled(x, y) && joined.d[y * w + x] > 0.5).count();
        if beside < s.w.min(s.h) {
            continue;
        }
        let mut cell = Plane::new(w, h, 0.0);
        let end = bars_end(z, l, r, s.y, s.y + s.h);
        if end < s.y + (0.4 * tall) as usize {
            continue;
        }
        if end < s.y + s.h {
            // whatever hides the bars stands in front of the window, so nothing below them is glass
            for y in end..(end + tall as usize).min(h) {
                for x in s.x..s.x + s.w {
                    m.d[y * w + x] = 0.0;
                }
            }
        }
        for y in s.y..end {
            for x in s.x..s.x + s.w {
                if filled(x, y) {
                    m.d[y * w + x] = 1.0;
                    cell.d[y * w + x] = 1.0;
                }
            }
        }
        grow_into(&mut joined, &cell, s, margin);
        for x in s.x..s.x + s.w {
            if let Some(y) = (s.y..end).rev().find(|&y| filled(x, y)) {
                lowest[x] = lowest[x].max(y + 1);
            }
        }
        kept = kept.zip(&cell, f32::max);
        if end == s.y + s.h {
            sides.push([l, r, t, b]);
        }
        if end == s.y + s.h {
            columns.push((l, r, end, end + (2.0 * tall) as usize));
        }
    }
    }
    // A pane found in one column gives the row for its neighbours: same top and bottom bar, their own sides.
    let at = |line: (f32, f32), u: f32| line.0 + line.1 * u;
    for row in sides.clone() {
        for column in sides.clone() {
            let [l, r, _, above] = column;
            let [_, _, t, b] = row;
            let mid = |u: f32| (at(l, u) + at(r, u)) / 2.0;
            let x = mid(at(above, mid(at(above, w as f32 / 2.0))));
            let gap = at(t, x) - at(above, x);
            if gap <= 0.0 || gap > 1.5 * BAR_WIDTH * w as f32 {
                continue;
            }
            let (from, to) = (at(t, x).max(0.0) as usize, (at(b, x).max(0.0) as usize).min(h));
            let inside_it: Vec<usize> = (from.saturating_sub(tall as usize / 4)..(to + tall as usize / 4).min(h))
                .flat_map(|y| {
                    let (a, z) = (at(l, y as f32).max(0.0) as usize, (at(r, y as f32).max(0.0) as usize).min(w - 1));
                    (a..=z).filter(move |&x| y as f32 >= at(t, x as f32) && y as f32 <= at(b, x as f32)).map(move |x| y * w + x)
                })
                .collect();
            let count = |f: &dyn Fn(usize) -> bool| inside_it.iter().filter(|&&i| f(i)).count() as f32 / inside_it.len().max(1) as f32;
            if inside_it.is_empty()
                || count(&|i| kept.d[i] > 0.5) > 0.2
                || count(&|i| soft_z.d[i] > bars + 0.5 && blocked.d[i] < 0.5) < 0.75
                || bars_end(z, l, r, from, to) < to
            {
                continue;
            }
            for &i in &inside_it {
                m.d[i] = 1.0;
                kept.d[i] = 1.0;
                lowest[i % w] = lowest[i % w].max(i / w + 1);
            }
        }
    }
    // clear below the whole window: only under its lowest row, so that no pane higher up is cut
    let first = lowest.iter().position(|&v| v > 0).unwrap_or(0);
    let last = lowest.iter().rposition(|&v| v > 0).unwrap_or(0);
    let floor = lowest.iter().copied().max().unwrap_or(0);
    if floor > 0 {
        for y in floor + 3..(floor + 2 * tall as usize).min(h) {
            for x in first.saturating_sub(margin)..(last + margin).min(w) {
                under.d[y * w + x] = 1.0;
                m.d[y * w + x] = 0.0;
            }
        }
    }
    (under, kept)
}

/// Mark everything within `by` pixels of a cell. Only the cell's own neighbourhood is worked on: a window has
/// dozens of cells, and growing each one across the whole picture costs more than all the rest of the search.
fn grow_into(joined: &mut Plane, cell: &Plane, s: &Stat, by: usize) {
    let (x0, y0) = (s.x.saturating_sub(by), s.y.saturating_sub(by));
    let (x1, y1) = ((s.x + s.w + by).min(cell.w), (s.y + s.h + by).min(cell.h));
    let part = Plane::from_fn(x1 - x0, y1 - y0, |x, y| cell.d[(y0 + y) * cell.w + x0 + x]);
    let grown = dilate(&part, &Elem::rect(2 * by + 1, 2 * by + 1));
    for y in y0..y1 {
        for x in x0..x1 {
            let at = y * cell.w + x;
            joined.d[at] = joined.d[at].max(grown.d[(y - y0) * grown.w + x - x0]);
        }
    }
}

/// How far down a cell keeps a frame bar on both of its upright sides. Furniture in front of a window hides the bars
/// between its panes even where it is as bright as the view.
fn bars_end(z: &Plane, l: (f32, f32), r: (f32, f32), from: usize, to: usize) -> usize {
    const RUN: usize = 12; // rows without a bar before the cell is taken to have ended
    let at = |x: f32, y: usize| z.d[y * z.w + (x.round().max(0.0) as usize).min(z.w - 1)];
    let mut missing = 0;
    for y in from..to {
        // a bar shows as a sharp step close to the side; a surface in front of the window runs straight across it
        let barred = [l, r].iter().all(|side| {
            let edge = side.0 + side.1 * y as f32;
            (-14..=14).any(|d| (at(edge + d as f32 - 2.0, y) - at(edge + d as f32 + 2.0, y)).abs() > 0.3)
        });
        missing = if barred { 0 } else { missing + 1 };
        if missing == RUN {
            return y + 1 - RUN;
        }
    }
    to
}

struct Fit {
    k: usize,
    sides: [(f32, f32); 4], // left, right, top, bottom
}

/// The level bars of one window run to one vanishing point, so their slope changes evenly with height. A top or bottom
/// that disagrees with the rest comes from a pane whose view was only partly picked out: give it the common slant and
/// let it move out to the frame again.
fn converge(fits: &mut [Fit], st: &[Stat], z: &Plane) {
    let middle = |s: &Stat| s.x as f32 + s.w as f32 / 2.0;
    let points: Vec<(f32, f32)> = fits
        .iter()
        .flat_map(|f| [f.sides[2], f.sides[3]].map(|line| (line.0 + line.1 * middle(&st[f.k]), line.1)))
        .collect();
    if points.len() < 6 {
        return; // fewer than three panes cannot outvote a bad one
    }
    // Theil-Sen: the median of the slopes between pairs ignores the sides that are wrong
    let apart = 0.02 * z.h as f32;
    let pairs: Vec<f32> = points
        .iter()
        .enumerate()
        .flat_map(|(i, a)| points[i + 1..].iter().filter(move |b| (b.0 - a.0).abs() > apart).map(move |b| (b.1 - a.1) / (b.0 - a.0)))
        .collect();
    if pairs.is_empty() {
        return;
    }
    let rate = median(&pairs);
    let base = median(&points.iter().map(|p| p.1 - rate * p.0).collect::<Vec<_>>());
    for f in fits {
        let s = &st[f.k];
        let u = middle(s);
        let (from, to) = ((s.x + s.w / 10) as f32, (s.x + s.w - s.w / 10) as f32);
        for (side, sign) in [(2, -1.0f32), (3, 1.0)] {
            let line = f.sides[side];
            let at = line.0 + line.1 * u;
            let common = base + rate * at;
            if (line.1 - common).abs() > ASTRAY {
                f.sides[side] = to_frame(z, (at - common * u, common), from, to, sign, true);
            }
        }
    }
}

/// Looks for a frame bar running down from `rows.0` to `rows.1` near the line `side`, and takes it out of the window.
/// Glare can make a bar as bright as parts of the view, but it is a straight, narrow dip that stays even from top to
/// bottom, which nothing in the view does.
fn clear_bar(quad: &mut Plane, z: &Plane, side: (f32, f32), rows: (usize, usize), bar: usize, (kx, ky): (f32, f32)) -> Option<f32> {
    let value = |x: usize, y: usize| z.d[y * z.w + x.min(z.w - 1)];
    // how far a pixel dips below what is within a bar's width on both sides of it
    let depth = |x: usize, y: usize| {
        let left = (x.saturating_sub(bar)..x).map(|i| value(i, y)).fold(f32::MIN, f32::max);
        let right = (x + 1..(x + 1 + bar).min(z.w)).map(|i| value(i, y)).fold(f32::MIN, f32::max);
        left.min(right) - value(x, y)
    };
    let mut hits = Vec::new();
    let mut tall = 0; // rows where this line runs through a lower pane
    for y in rows.0..rows.1 {
        let middle = (side.0 + side.1 * y as f32).max(0.0) as usize;
        let inside = |x: usize| {
            let (qx, qy) = ((x as f32 * kx) as usize, (y as f32 * ky) as usize);
            qx < quad.w && qy < quad.h && quad.d[qy * quad.w + qx] > 0.0
        };
        tall += (middle.saturating_sub(2 * bar)..(middle + 2 * bar).min(z.w)).any(inside) as usize;
        // the bottom of every narrow dip in this row
        hits.extend(
            (middle.saturating_sub(2 * bar).max(1)..(middle + 2 * bar).min(z.w - 1))
                .filter(|&x| inside(x) && value(x, y) <= value(x - 1, y) && value(x, y) < value(x + 1, y) && depth(x, y) > BAR_STEP)
                .map(|x| (y, x as f32)),
        );
    }
    // the straight line near the pane's side that passes through dips in the most rows
    let mut best = (0, 0.0, 0.0); // rows, where it starts, slope
    for step in -10..=10 {
        let slope = side.1 + step as f32 * 0.005;
        let mut at: Vec<(i32, usize)> = hits.iter().map(|&(y, x)| ((x - slope * y as f32).floor() as i32, y)).collect();
        at.sort_unstable();
        let mut from = 0;
        for to in 0..at.len() {
            while at[to].0 - at[from].0 > 3 {
                from += 1;
            }
            if to - from >= best.0 {
                best = (to - from + 1, at[from].0 as f32 + 2.0, slope);
            }
        }
    }
    let (start, slope) = (best.1, best.2);
    let mut on: Vec<(usize, f32)> = hits.iter().filter(|p| (p.1 - start - slope * p.0 as f32).abs() <= 2.5).map(|p| (p.0, value(p.1 as usize, p.0))).collect();
    on.dedup_by_key(|p| p.0);
    if on.len() * 5 <= tall * 4 {
        return None;
    }
    let mut even: Vec<f32> = on.iter().map(|p| p.1).collect();
    even.sort_by(f32::total_cmp);
    if even[even.len() * 9 / 10] - even[even.len() / 10] > BAR_EVEN {
        return None;
    }
    let line = (start, slope);
    // a frame runs on from the pane's side, not somewhere out in the view
    let top = rows.0 as f32;
    if (line.0 + line.1 * top - side.0 - side.1 * top).abs() > 1.5 * bar as f32 {
        return None;
    }
    // clear it from the pane down, at the one width it has over most of its height
    let dark = even[even.len() / 2] + BAR_STEP / 2.0;
    let (mut before, mut after): (Vec<usize>, Vec<usize>) = on
        .iter()
        .map(|&(y, _)| {
            let middle = (line.0 + line.1 * y as f32).round().max(0.0) as usize;
            let left = (middle.saturating_sub(bar)..middle).rev().take_while(|&x| value(x, y) < dark).count();
            let right = (middle + 1..(middle + bar).min(z.w)).take_while(|&x| value(x, y) < dark).count();
            (left, right)
        })
        .unzip();
    before.sort_unstable();
    after.sort_unstable();
    let (left, right) = (before[before.len() / 2] as f32 + 1.0, after[after.len() / 2] as f32 + 2.0);
    // far darker than the view beside it is a dark thing, a post or a rail outside, and it is meant to look dark
    let dips: Vec<f32> = on.iter().map(|&(y, _)| depth((line.0 + line.1 * y as f32).round().max(0.0) as usize, y).max(0.0)).collect();
    if median(&dips) > BAR_DEEP {
        return None;
    }
    for qy in (rows.0 as f32 * ky) as usize..((rows.1 as f32 * ky) as usize).min(quad.h) {
        let middle = line.0 + line.1 * qy as f32 / ky;
        for qx in ((middle - left).max(0.0) * kx) as usize..(((middle + right) * kx) as usize).min(quad.w) {
            quad.d[qy * quad.w + qx] = 0.0;
        }
    }
    Some(line.0 + line.1 * top)
}

/// Two opposite sides that lean apart too much: the steeper one takes the other's slope about its middle.
fn alike(a: (f32, f32), b: (f32, f32), middle: f32) -> ((f32, f32), (f32, f32)) {
    let turn = |line: (f32, f32), slope: f32| (line.0 + (line.1 - slope) * middle, slope);
    if (a.1 - b.1).abs() <= SPLAY {
        (a, b)
    } else if a.1.abs() > b.1.abs() {
        (turn(a, b.1), b)
    } else {
        (a, turn(b, a.1))
    }
}

/// `mask` is the soft window mask, `z` the scene brightness in stops over the wall, `blocked` marks things that stand
/// in front of the glass (strongly coloured and not bright: curtains).
pub fn square_up(mask: &Plane, z: &Plane, blocked: &Plane) -> Plane {
    let (w, h) = (mask.w / 2, mask.h / 2);
    let mut m = resize_area(mask, w, h);
    let z = resize_area(z, w, h);
    let blocked = resize_area(blocked, w, h);
    let (under_cells, cells) = grid_cells(&mut m, &z, &blocked);
    let (lab, st) = components(&m.map(|v| (v > 0.5) as u8 as f32));
    let mut quad = Plane::new(mask.w, mask.h, 0.0); // drawn at full size so slanted sides stay straight
    let (front, fronts) = components(&blocked.map(|v| (v > 0.5) as u8 as f32));
    let mut squared = vec![false; st.len()];
    let mut in_grid = vec![0usize; st.len()];
    for (&k, _) in lab.iter().zip(&cells.d).filter(|p| *p.1 > 0.5) {
        in_grid[k as usize] += 1;
    }
    // a lower door pane sits a frame bar under an upper one; a lit floor or table does not
    let bar = (BAR_WIDTH * w as f32) as usize;
    let hangs = |s: &Stat| {
        st.iter().skip(1).any(|u| {
            let shared = (u.x + u.w).min(s.x + s.w).saturating_sub(u.x.max(s.x));
            2 * u.y <= h && u.area as f32 >= MIN_AREA * (w * h) as f32 && 2 * shared > s.w && s.y <= u.y + u.h + bar
        })
    };
    let below: Vec<bool> = st.iter().enumerate().map(|(k, s)| k > 0 && 2 * s.y > h && 4 * in_grid[k] < s.area && !hangs(s)).collect();
    let mut fits = Vec::new();
    for (k, s) in st.iter().enumerate().skip(1) {
        if below[k] || (s.area as f32) < MIN_AREA * (w * h) as f32 {
            continue;
        }
        let inside = |x: usize, y: usize| lab[y * w + x] == k as u32;
        let (mut left, mut right, mut top, mut bottom) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (y0, y1) = (s.y + s.h / 10, s.y + s.h - s.h / 10);
        let (x0, x1) = (s.x + s.w / 10, s.x + s.w - s.w / 10);
        for y in y0..y1 {
            if let (Some(a), Some(b)) = ((s.x..s.x + s.w).find(|&x| inside(x, y)), (s.x..s.x + s.w).rev().find(|&x| inside(x, y))) {
                left.push((y as f32, a as f32));
                right.push((y as f32, b as f32));
            }
        }
        for x in x0..x1 {
            if let (Some(a), Some(b)) = ((s.y..s.y + s.h).find(|&y| inside(x, y)), (s.y..s.y + s.h).rev().find(|&y| inside(x, y))) {
                top.push((x as f32, a as f32));
                bottom.push((x as f32, b as f32));
            }
        }
        let (Some(l), Some(r), Some(t), Some(b)) = (fit(&left), fit(&right), fit(&top), fit(&bottom)) else { continue };
        if [l.1, r.1, t.1, b.1].iter().any(|slope| slope.abs() > LEAN) {
            continue;
        }
        // several panes joined into one blob fit no quadrilateral: leave those soft
        let (mut shared, mut combined) = (0u32, 0u32);
        for y in s.y..s.y + s.h {
            for x in s.x..s.x + s.w {
                let (fx, fy) = (x as f32, y as f32);
                let fitted = fx >= l.0 + l.1 * fy && fx <= r.0 + r.1 * fy && fy >= t.0 + t.1 * fx && fy <= b.0 + b.1 * fx;
                shared += (fitted && inside(x, y)) as u32;
                combined += (fitted || inside(x, y)) as u32;
            }
        }
        if (shared as f32) < AGREE * combined as f32 {
            continue;
        }
        let (from_y, to_y) = (y0 as f32, y1 as f32);
        let (mut l1, mut r1) = (to_frame(&z, l, from_y, to_y, -1.0, false), to_frame(&z, r, from_y, to_y, 1.0, false));
        if (l1.1 - r1.1).abs() > SPLAY {
            // a tilt found something other than the frame: move out without tilting
            (l1, r1) = (edge_at(&z, l, from_y, to_y, -1.0, false).0, edge_at(&z, r, from_y, to_y, 1.0, false).0);
        }
        let (l, r) = (l1, r1);
        let (from_x, to_x) = (x0 as f32, x1 as f32);
        let (mut t1, mut b1) = (to_frame(&z, t, from_x, to_x, -1.0, true), to_frame(&z, b, from_x, to_x, 1.0, true));
        if (t1.1 - b1.1).abs() > SPLAY {
            // the steeper of the two is the doubtful one: give it the other's slant about its own middle
            let (t2, b2) = alike(t, b, (from_x + to_x) / 2.0);
            (t1, b1) = (edge_at(&z, t2, from_x, to_x, -1.0, true).0, edge_at(&z, b2, from_x, to_x, 1.0, true).0);
        }
        fits.push(Fit { k, sides: [l, r, t1, b1] });
    }
    // one upright side leaning away from the other is a corner the blob lacks
    for f in &mut fits {
        let s = &st[f.k];
        let [l, r, ..] = f.sides;
        if (l.1 - r.1).abs() > SPLAY {
            let (from, to) = ((s.y + s.h / 10) as f32, (s.y + s.h - s.h / 10) as f32);
            let (l2, r2) = alike(l, r, (from + to) / 2.0);
            (f.sides[0], f.sides[1]) = (edge_at(&z, l2, from, to, -1.0, false).0, edge_at(&z, r2, from, to, 1.0, false).0);
        }
    }
    converge(&mut fits, &st, &z);
    let mut uprights = Vec::new(); // sides and foot of every squared pane
    for Fit { k, sides: [l, r, t, b] } in fits {
        let s = &st[k];
        squared[k] = true;
        uprights.push((l, r, b.0 + b.1 * (s.x + s.w / 2) as f32, s.h));
        let pad = (SEARCH * w as f32) as usize + 2;
        let (kx, ky) = (mask.w as f32 / w as f32, mask.h as f32 / h as f32);
        let (from, to) = (s.y.saturating_sub(pad), (s.y + s.h + pad).min(h));
        let (first, last) = (s.x.saturating_sub(pad), (s.x + s.w + pad).min(w));
        for y in (from as f32 * ky) as usize..((to as f32 * ky) as usize).min(mask.h) {
            for x in (first as f32 * kx) as usize..((last as f32 * kx) as usize).min(mask.w) {
                let (fx, fy) = ((x as f32 + 0.5) / kx - 0.5, (y as f32 + 0.5) / ky - 0.5);
                // distance inside each side, in full-size pixels, gives a soft edge about one pixel wide
                let inset = [
                    (fx - l.0 - l.1 * fy) * kx,
                    (r.0 + r.1 * fy - fx) * kx,
                    (fy - t.0 - t.1 * fx) * ky,
                    (b.0 + b.1 * fx - fy) * ky,
                ];
                let inside_by = inset.into_iter().fold(f32::MAX, f32::min);
                let mut cover = (inside_by / 2.0 + 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let at = (fy.round().max(0.0) as usize).min(h - 1) * w + (fx.round().max(0.0) as usize).min(w - 1);
                // a curtain reaches well past the pane; dark furniture seen through the glass stays inside it
                let k = front[at] as usize;
                let curtain = k > 0 && {
                    let c = &fronts[k];
                    c.y + pad < s.y || c.y + c.h > s.y + s.h + pad || c.x + pad < s.x || c.x + c.w > s.x + s.w + pad
                };
                // near the outline, pixels well darker than the wall are frame that a slightly crooked side took in
                if inside_by < EDGE_BAND * mask.w as f32 {
                    cover *= ((z.d[at] + 0.5) / 0.3).clamp(0.0, 1.0);
                }
                if !curtain {
                    let v = &mut quad.d[y * mask.w + x];
                    *v = v.max(cover);
                }
            }
        }
    }
    // The frames beside a pane carry on downwards, and a lower section outlined as one wide pane takes them in.
    let (kx, ky) = (mask.w as f32 / w as f32, mask.h as f32 / h as f32);
    let mut cleared: Vec<f32> = Vec::new(); // where the bars found so far stand
    for (l, r, foot, tall) in uprights {
        let (from, to) = (foot.max(0.0) as usize, (foot.max(0.0) as usize + 2 * tall).min(h));
        for side in [l, r] {
            // two panes share the frame between them: it is looked for once
            let at = side.0 + side.1 * from as f32;
            if cleared.iter().all(|c| (c - at).abs() > bar as f32) {
                cleared.extend(clear_bar(&mut quad, &z, side, (from, to), bar, (kx, ky)));
            }
        }
    }
    let dropped = Plane::from_vec(w, h, lab.iter().map(|&l| below[l as usize] as u8 as f32).collect());
    let dropped = resize_linear(&dilate(&dropped, &Elem::rect(17, 17)), mask.w, mask.h);
    if !squared.iter().any(|&v| v) {
        return mask.zip(&dropped, |m, d| m * (1.0 - d.clamp(0.0, 1.0)));
    }
    // Ragged or flat bright patches under the panes are lit things in the room (a bed, a table top), not glass.
    let panes: Vec<_> = st.iter().zip(&squared).filter(|p| *p.1).map(|p| p.0).collect();
    let left = panes.iter().map(|s| s.x).min().unwrap_or(0);
    let right = panes.iter().map(|s| s.x + s.w).max().unwrap_or(0);
    let top = panes.iter().map(|s| s.y).min().unwrap_or(0);
    let bottom = panes.iter().map(|s| s.y + s.h).max().unwrap_or(0);
    let under = bottom - (bottom - top) / 10;
    let stray: Vec<bool> = st
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let ragged = (s.area as f32) < 0.75 * (s.w * s.h) as f32 || 2 * s.h < s.w;
            below[k] || (k > 0 && !squared[k] && ragged && s.y >= under && s.x < right && s.x + s.w > left)
        })
        .collect();
    // the soft rim around a squared pane is replaced by its crisp outline
    let owned = Plane::from_vec(w, h, lab.iter().map(|&l| squared[l as usize] as u8 as f32).collect());
    let near = dilate(&owned, &Elem::rect(17, 17));
    let near = resize_linear(&near, mask.w, mask.h);
    let gone = Plane::from_vec(w, h, lab.iter().map(|&l| stray[l as usize] as u8 as f32).collect());
    let gone = resize_linear(&dilate(&gone, &Elem::rect(17, 17)), mask.w, mask.h);
    let near = near.zip(&gone, f32::max).zip(&resize_linear(&under_cells, mask.w, mask.h), f32::max);
    let soft = mask.zip(&near, |m, n| m * (1.0 - n.clamp(0.0, 1.0)));
    soft.zip(&quad, f32::max)
}
