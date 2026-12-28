//! Float image planes and the filters the pipeline needs. Border handling and kernel sizes follow OpenCV so the
//! tuned settings from the Python version keep their meaning. Rows are processed in parallel.

use rayon::prelude::*;

#[derive(Clone)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

pub type Rgb = [Plane; 3];

impl Plane {
    pub fn new(w: usize, h: usize, v: f32) -> Self {
        Self { w, h, d: vec![v; w * h] }
    }
    pub fn from_vec(w: usize, h: usize, d: Vec<f32>) -> Self {
        assert_eq!(d.len(), w * h);
        Self { w, h, d }
    }
    pub fn from_fn(w: usize, h: usize, f: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let mut d = vec![0.0; w * h];
        d.par_chunks_mut(w).enumerate().for_each(|(y, row)| row.iter_mut().enumerate().for_each(|(x, v)| *v = f(x, y)));
        Self { w, h, d }
    }
    pub fn map(&self, f: impl Fn(f32) -> f32 + Sync) -> Self {
        Self { w: self.w, h: self.h, d: self.d.par_iter().map(|&a| f(a)).collect() }
    }
    pub fn zip(&self, o: &Plane, f: impl Fn(f32, f32) -> f32 + Sync) -> Self {
        assert_eq!((self.w, self.h), (o.w, o.h));
        Self { w: self.w, h: self.h, d: self.d.par_iter().zip(&o.d).map(|(&a, &b)| f(a, b)).collect() }
    }
    pub fn apply(&mut self, f: impl Fn(f32) -> f32 + Sync) {
        self.d.par_iter_mut().for_each(|a| *a = f(*a));
    }
    pub fn max(&self) -> f32 {
        self.d.par_iter().copied().reduce(|| f32::MIN, f32::max)
    }
    pub fn count(&self, f: impl Fn(f32) -> bool + Sync) -> usize {
        self.d.par_iter().filter(|&&a| f(a)).count()
    }
}

// ------------------------------------------------------------------------------------------------ statistics
/// numpy-style percentile (linear interpolation). The input is reordered.
pub fn percentile_mut(v: &mut [f32], p: f32) -> f32 {
    let _t = crate::prof::span("filter percentile_mut");
    assert!(!v.is_empty());
    let pos = (p as f64 / 100.0) * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let (_, &mut a, rest) = v.select_nth_unstable_by(lo, f32::total_cmp);
    let frac = (pos - lo as f64) as f32;
    if frac == 0.0 || rest.is_empty() {
        return a;
    }
    let b = rest.iter().copied().fold(f32::MAX, f32::min);
    a + (b - a) * frac
}
pub fn percentile(v: &[f32], p: f32) -> f32 {
    percentile_mut(&mut v.to_vec(), p)
}
pub fn median(v: &[f32]) -> f32 {
    percentile(v, 50.0)
}

// ------------------------------------------------------------------------------------------------ separable filters
#[inline]
fn reflect(mut i: isize, n: isize) -> usize {
    if n == 1 {
        return 0;
    }
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

fn transpose(p: &Plane) -> Plane {
    const B: usize = 32;
    let (w, h) = (p.w, p.h);
    let mut d = vec![0.0; w * h];
    d.par_chunks_mut(h * B).enumerate().for_each(|(bx, block)| {
        let x0 = bx * B;
        let cols = block.len() / h;
        for y0 in (0..h).step_by(B) {
            for x in 0..cols {
                for y in y0..(y0 + B).min(h) {
                    block[x * h + y] = p.d[y * w + x0 + x];
                }
            }
        }
    });
    Plane { w: h, h: w, d }
}

/// Convolution along x with a symmetric kernel: mirrored taps are added before the one multiplication they share.
fn convolve_rows(p: &Plane, k: &[f32]) -> Plane {
    let w = p.w;
    let r = k.len() / 2;
    let mut d = vec![0.0; p.d.len()];
    d.par_chunks_mut(w).zip(p.d.par_chunks(w)).for_each_init(Vec::new, |ext, (out, row)| {
        ext.clear();
        ext.extend((-(r as isize)..(w + r) as isize).map(|i| row[reflect(i, w as isize)]));
        for (o, &s) in out.iter_mut().zip(&ext[r..r + w]) {
            *o = k[r] * s;
        }
        for j in 0..r {
            for ((o, &a), &b) in out.iter_mut().zip(&ext[j..j + w]).zip(&ext[2 * r - j..2 * r - j + w]) {
                *o += k[j] * (a + b);
            }
        }
    });
    Plane { w, h: p.h, d }
}

/// The same along y, a whole row at a time, so the picture is never turned on its side and back.
fn convolve_cols(p: &Plane, k: &[f32]) -> Plane {
    let w = p.w;
    let r = k.len() / 2;
    let row = |y: isize| {
        let y = reflect(y, p.h as isize);
        &p.d[y * w..(y + 1) * w]
    };
    let mut d = vec![0.0; p.d.len()];
    d.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for (o, &s) in out.iter_mut().zip(row(y as isize)) {
            *o = k[r] * s;
        }
        for j in 0..r {
            let (above, below) = (row(y as isize + j as isize - r as isize), row(y as isize + r as isize - j as isize));
            for ((o, &a), &b) in out.iter_mut().zip(above).zip(below) {
                *o += k[j] * (a + b);
            }
        }
    });
    Plane { w, h: p.h, d }
}

fn kernel(sigma: f32) -> Vec<f32> {
    let n = ((sigma * 8.0 + 1.0).round() as usize) | 1;
    let c = (n / 2) as f32;
    let mut k: Vec<f32> = (0..n).map(|i| (-((i as f32 - c).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

/// Planes and work (pixels x taps) from which the transfer to the graphics card pays off.
/// Pixel sizes in the filters were tuned on pictures this long; other sizes scale with them.
const TUNED_LONG: f32 = 6000.0;

/// How much larger this picture is than the tuned size: multiply pixel radii and blur widths by it.
pub fn size_factor(w: usize, h: usize) -> f32 {
    w.max(h) as f32 / TUNED_LONG
}

/// An odd window width of `n` tuned pixels on a picture with size factor `k`.
pub fn odd(n: usize, k: f32) -> usize {
    ((n as f32 * k).round() as usize).max(3) | 1
}

pub const GPU_PIXELS: usize = 400_000;
const GPU_WORK: usize = 12_000_000;
const GPU_MAX_WORK: usize = 5_000_000_000; // one dispatch must stay well under the driver's time limit

/// Filter passes on the GPU (see filter.wgsl), or `None` to do the work on the CPU. A pass is (mode, count, data).
fn on_gpu(p: &Plane, passes: &[(u32, usize, Vec<u32>)]) -> Option<Plane> {
    let gpu = crate::gpu::shared()?;
    let params: Vec<Vec<u32>> =
        passes.iter().map(|(mode, count, data)| [*mode, p.w as u32, p.h as u32, *count as u32].iter().chain(data).copied().collect()).collect();
    let params: Vec<&[u32]> = params.iter().map(Vec::as_slice).collect();
    let groups = ((p.w as u32).div_ceil(8), (p.h as u32).div_ceil(8));
    match gpu.chain(include_str!("filter.wgsl"), &p.d, p.d.len(), &params, groups) {
        Ok(d) => Some(Plane::from_vec(p.w, p.h, d)),
        Err(e) => {
            eprintln!("GPU filter failed, using the CPU: {e:#}");
            None
        }
    }
}

fn worth_gpu(p: &Plane, taps: usize) -> bool {
    p.d.len() >= GPU_PIXELS && (GPU_WORK..GPU_MAX_WORK).contains(&(p.d.len() * taps))
}

fn gauss_exact(p: &Plane, sx: f32, sy: f32) -> Plane {
    // the processor beats sending the plane to the graphics card and back, most of all with several photos at once
    convolve_cols(&convolve_rows(p, &kernel(sx)), &kernel(sy))
}

/// Gaussian blur; wide ones run on a reduced copy (same rule as the Python fastops.gauss).
pub fn gauss(p: &Plane, sigma: f32) -> Plane {
    let _t = crate::prof::span("filter gauss");
    const FULL_BELOW: f32 = 6.0;
    const TARGET: f32 = 4.0;
    if sigma <= FULL_BELOW {
        return gauss_exact(p, sigma, sigma);
    }
    let f = (sigma / TARGET).min(p.w.min(p.h) as f32 / 16.0);
    if f <= 1.2 {
        return gauss_exact(p, sigma, sigma);
    }
    let (sw, sh) = (((p.w as f32 / f).round() as usize).max(1), ((p.h as f32 / f).round() as usize).max(1));
    let small = resize_area(p, sw, sh);
    let small = gauss_exact(&small, sigma * sw as f32 / p.w as f32, sigma * sh as f32 / p.h as f32);
    resize_linear(&small, p.w, p.h)
}

fn box_rows(p: &Plane, r: usize) -> Plane {
    let w = p.w;
    let mut d = vec![0.0; p.d.len()];
    let norm = 1.0 / (2 * r + 1) as f64;
    d.par_chunks_mut(w).zip(p.d.par_chunks(w)).for_each_init(Vec::new, |ext, (out, row)| {
        // the row with its mirrored ends, so the running sum needs no edge cases
        ext.clear();
        ext.extend((-(r as isize)..(w + r + 1) as isize).map(|i| row[reflect(i, w as isize)] as f64));
        let mut s: f64 = ext[..2 * r + 1].iter().sum();
        for ((o, &next), &last) in out.iter_mut().zip(&ext[2 * r + 1..]).zip(ext.iter()) {
            *o = (s * norm) as f32;
            s += next - last;
        }
    });
    Plane { w, h: p.h, d }
}

/// The same along y: one running sum per column, a whole row at a time, in bands that run side by side.
fn box_cols(p: &Plane, r: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let mut d = vec![0.0; p.d.len()];
    let norm = 1.0 / (2 * r + 1) as f64;
    let band = h.div_ceil(4 * rayon::current_num_threads()).max(2 * r + 1);
    let row = |y: isize| {
        let y = reflect(y, h as isize);
        &p.d[y * w..(y + 1) * w]
    };
    d.par_chunks_mut(w * band).enumerate().for_each(|(n, out)| {
        let y0 = (n * band) as isize;
        let mut sums = vec![0.0f64; w];
        for y in y0 - r as isize..=y0 + r as isize {
            for (s, &v) in sums.iter_mut().zip(row(y)) {
                *s += v as f64;
            }
        }
        for (j, out) in out.chunks_mut(w).enumerate() {
            let y = y0 + j as isize;
            for (((o, s), &next), &last) in out.iter_mut().zip(&mut sums).zip(row(y + r as isize + 1)).zip(row(y - r as isize)) {
                *o = (*s * norm) as f32;
                *s += next as f64 - last as f64;
            }
        }
    });
    Plane { w, h, d }
}

/// Mean over (2r+1) x (2r+1).
pub fn box_mean(p: &Plane, r: usize) -> Plane {
    let _t = crate::prof::span("filter box_mean");
    // running sums cost the same at any radius, so the processor beats sending the plane to the graphics card and back
    box_cols(&box_rows(p, r), r)
}

/// Self-guided filter (edge preserving smoothing).
pub fn guided(i: &Plane, r: usize, eps: f32) -> Plane {
    let m = box_mean(i, r);
    let mm = box_mean(&i.map(|v| v * v), r);
    let a = m.zip(&mm, |m, mm| {
        let var = mm - m * m;
        var / (var + eps)
    });
    let b = a.zip(&m, |a, m| m - a * m);
    let (a, b) = (box_mean(&a, r), box_mean(&b, r));
    let mut out = a.zip(i, |a, i| a * i);
    out.d.par_iter_mut().zip(&b.d).for_each(|(o, &b)| *o += b);
    out
}

/// Guided-filter refinement of a smooth layer `p` so its edges follow the guide `i`.
pub fn guided_up(i: &Plane, p: &Plane, r: usize, eps: f32) -> Plane {
    let _t = crate::prof::span("filter guided_up");
    let mi = box_mean(i, r);
    let mp = box_mean(p, r);
    let cov = box_mean(&i.zip(p, |a, b| a * b), r);
    let var = box_mean(&i.map(|v| v * v), r);
    let mut a = cov;
    a.d.par_iter_mut().enumerate().for_each(|(n, c)| {
        let (m, mpv) = (mi.d[n], mp.d[n]);
        *c = (*c - m * mpv) / (var.d[n] - m * m + eps);
    });
    let mut b = mp;
    b.d.par_iter_mut().enumerate().for_each(|(n, v)| *v -= a.d[n] * mi.d[n]);
    let (a, b) = (box_mean(&a, r), box_mean(&b, r));
    let mut out = a.zip(i, |a, i| a * i);
    out.d.par_iter_mut().zip(&b.d).for_each(|(o, &b)| *o += b);
    out
}

// ------------------------------------------------------------------------------------------------ resize
/// Area-weighted reduction (OpenCV INTER_AREA when shrinking).
pub fn resize_area(p: &Plane, nw: usize, nh: usize) -> Plane {
    let _t = crate::prof::span("filter resize_area");
    fn weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
        let scale = src as f64 / dst as f64;
        (0..dst)
            .map(|i| {
                let (a, b) = (i as f64 * scale, ((i + 1) as f64 * scale).min(src as f64));
                let first = a.floor() as usize;
                let last = (b.ceil() as usize).min(src).max(first + 1);
                let w = (first..last).map(|s| ((b.min(s as f64 + 1.0) - a.max(s as f64)).max(0.0) / (b - a)) as f32).collect();
                (first, w)
            })
            .collect()
    }
    let (wx, wy) = (weights(p.w, nw), weights(p.h, nh));
    let mut d = vec![0.0; nw * nh];
    d.par_chunks_mut(nw).enumerate().for_each(|(y, out)| {
        let mut row = vec![0.0f32; p.w];
        let (fy, ky) = &wy[y];
        for (j, &k) in ky.iter().enumerate() {
            for (o, &s) in row.iter_mut().zip(&p.d[(fy + j) * p.w..(fy + j + 1) * p.w]) {
                *o += k * s;
            }
        }
        for (o, (fx, kx)) in out.iter_mut().zip(&wx) {
            *o = kx.iter().zip(&row[*fx..]).map(|(k, s)| k * s).sum();
        }
    });
    Plane { w: nw, h: nh, d }
}

fn resize_taps<const N: usize>(p: &Plane, nw: usize, nh: usize, weights: impl Fn(f32) -> [f32; N] + Sync) -> Plane {
    let _t = crate::prof::span("filter resize_taps");
    let taps = |src: usize, dst: usize| -> Vec<([usize; N], [f32; N])> {
        let scale = src as f64 / dst as f64;
        (0..dst)
            .map(|i| {
                let c = (i as f64 + 0.5) * scale - 0.5;
                let base = c.floor();
                let first = base as isize - (N as isize / 2 - 1);
                let idx = std::array::from_fn(|k| (first + k as isize).clamp(0, src as isize - 1) as usize);
                (idx, weights((c - base) as f32))
            })
            .collect()
    };
    let (tx, ty) = (taps(p.w, nw), taps(p.h, nh));
    let mut d = vec![0.0; nw * nh];
    d.par_chunks_mut(nw).enumerate().for_each(|(y, out)| {
        let (iy, ky) = &ty[y];
        let mut row = vec![0.0f32; p.w];
        for n in 0..N {
            for (o, &s) in row.iter_mut().zip(&p.d[iy[n] * p.w..(iy[n] + 1) * p.w]) {
                *o += ky[n] * s;
            }
        }
        for (o, (ix, kx)) in out.iter_mut().zip(&tx) {
            *o = (0..N).map(|n| kx[n] * row[ix[n]]).sum();
        }
    });
    Plane { w: nw, h: nh, d }
}

pub fn resize_linear(p: &Plane, nw: usize, nh: usize) -> Plane {
    resize_taps::<2>(p, nw, nh, |t| [1.0 - t, t])
}

pub fn cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75; // OpenCV's bicubic
    let c0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let c2 = ((A + 2.0) * (1.0 - t) - (A + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

pub fn resize_cubic(p: &Plane, nw: usize, nh: usize) -> Plane {
    resize_taps::<4>(p, nw, nh, cubic_weights)
}

/// Reduce by a factor (rounded size, at least 1).
pub fn scale_area(p: &Plane, s: f64) -> Plane {
    resize_area(p, ((p.w as f64 * s).round() as usize).max(1), ((p.h as f64 * s).round() as usize).max(1))
}

// ------------------------------------------------------------------------------------------------ morphology
/// Structuring element as half-open column spans per row offset.
pub struct Elem(Vec<(isize, isize, isize)>);

impl Elem {
    pub fn rect(w: usize, h: usize) -> Self {
        let (ax, ay) = ((w / 2) as isize, (h / 2) as isize);
        Elem((0..h as isize).map(|i| (i - ay, -ax, w as isize - ax)).collect())
    }
    pub fn ellipse(k: usize) -> Self {
        let r = (k / 2) as isize;
        let rows = (0..k as isize).map(|i| {
            let dy = i - r;
            let dx = if r > 0 { (r as f64 * (((r * r - dy * dy) as f64) / (r * r) as f64).max(0.0).sqrt()).round() as isize } else { 0 };
            (dy, (r - dx).max(0) - r, (r + dx + 1).min(k as isize) - r)
        });
        Elem(rows.collect())
    }
}

/// Sliding extreme of src[x+a..x+b] (clipped to the row) for every x.
/// Van Herk / Gil-Werman: running extremes forwards and backwards in blocks of the window length, then one comparison
/// per pixel. The cost does not depend on the window, and the loops have no data-dependent branches.
fn slide(src: &[f32], a: isize, b: isize, max: bool, out: &mut [f32], work: &mut Vec<f32>) {
    let empty = if max { f32::MIN } else { f32::MAX };
    if b <= a {
        out.fill(empty);
    } else if max {
        van_herk(src, a, (b - a) as usize, empty, f32::max, out, work);
    } else {
        van_herk(src, a, (b - a) as usize, empty, f32::min, out, work);
    }
}

#[inline]
fn van_herk(src: &[f32], a: isize, k: usize, empty: f32, pick: impl Fn(f32, f32) -> f32 + Copy, out: &mut [f32], work: &mut Vec<f32>) {
    let n = src.len();
    let m = n + k - 1; // every position any window touches
    work.clear();
    work.resize(3 * m, empty);
    let (row, rest) = work.split_at_mut(m);
    let (ahead, back) = rest.split_at_mut(m);
    // row[j] = src[j + a]
    let from = (-a).clamp(0, m as isize) as usize;
    let to = (n as isize - a).clamp(from as isize, m as isize) as usize;
    if to > from {
        let s = (from as isize + a) as usize;
        row[from..to].copy_from_slice(&src[s..s + to - from]);
    }
    for ((row, ahead), back) in row.chunks(k).zip(ahead.chunks_mut(k)).zip(back.chunks_mut(k)) {
        let mut v = empty;
        for (o, &s) in ahead.iter_mut().zip(row) {
            v = pick(v, s);
            *o = v;
        }
        let mut v = empty;
        for (o, &s) in back.iter_mut().zip(row).rev() {
            v = pick(v, s);
            *o = v;
        }
    }
    for ((o, &l), &r) in out.iter_mut().zip(back.iter()).zip(&ahead[k - 1..]) {
        *o = pick(l, r);
    }
}

fn morph_gpu(p: &Plane, e: &Elem, max: bool) -> Option<Plane> {
    let area: usize = e.0.iter().map(|r| (r.2 - r.1).max(0) as usize).sum();
    if !worth_gpu(p, area) {
        return None;
    }
    let mode = 2 + max as u32;
    let pass = |rows: &[(isize, isize, isize)]| {
        (mode, rows.len(), rows.iter().flat_map(|r| [r.0, r.1, r.2].map(|v| v as i32 as u32)).collect())
    };
    let &(_, a, b) = e.0.first()?;
    if e.0.iter().all(|r| (r.1, r.2) == (a, b)) {
        // a rectangle splits into a row pass and a column pass
        let down: Vec<_> = e.0.iter().map(|r| (r.0, 0, 1)).collect();
        return on_gpu(p, &[pass(&[(0, a, b)]), pass(&down)]);
    }
    on_gpu(p, &[pass(&e.0)])
}

/// Rectangles up to this many rows are quickest on the processor: a row pass, then whole rows combined.
const SMALL_RECT: usize = 41;

fn morph_small_rect(p: &Plane, e: &Elem, max: bool) -> Option<Plane> {
    let &(dy, a, b) = e.0.first()?;
    let rows = e.0.len();
    if rows > SMALL_RECT || !e.0.iter().enumerate().all(|(n, r)| *r == (dy + n as isize, a, b)) {
        return None;
    }
    let (w, h) = (p.w, p.h);
    let empty = if max { f32::MIN } else { f32::MAX };
    let mut across = vec![0.0; p.d.len()];
    across.par_chunks_mut(w).zip(p.d.par_chunks(w)).for_each_init(Vec::new, |work, (o, s)| slide(s, a, b, max, o, work));
    let mut out = Plane::new(w, h, empty);
    out.d.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for sy in (y as isize + dy).max(0)..(y as isize + dy + rows as isize).min(h as isize) {
            let row = &across[sy as usize * w..(sy as usize + 1) * w];
            // chosen once per row, so the inner loop is one instruction wide
            if max {
                o.iter_mut().zip(row).for_each(|(o, &v)| *o = if v > *o { v } else { *o });
            } else {
                o.iter_mut().zip(row).for_each(|(o, &v)| *o = if v < *o { v } else { *o });
            }
        }
    });
    Some(out)
}

fn morph(p: &Plane, e: &Elem, max: bool) -> Plane {
    let _t = crate::prof::span("filter morph");
    if let Some(out) = morph_small_rect(p, e, max) {
        return out;
    }
    if let Some(out) = morph_gpu(p, e, max) {
        return out;
    }
    let w = p.w;
    if let Some(&(dy, a, b)) = e.0.first()
        && e.0.len() > 8
        && e.0.iter().enumerate().all(|(n, r)| *r == (dy + n as isize, a, b))
    {
        // a tall rectangle: slide along the rows, then along the columns
        let pass = |p: &Plane, a: isize, b: isize| {
            let mut out = Plane::new(p.w, p.h, 0.0);
            out.d.par_chunks_mut(p.w).zip(p.d.par_chunks(p.w)).for_each_init(Vec::new, |work, (o, s)| slide(s, a, b, max, o, work));
            out
        };
        let across = transpose(&pass(p, a, b));
        return transpose(&pass(&across, dy, dy + e.0.len() as isize));
    }
    // one sliding pass per distinct span, then combine the shifted rows
    let mut spans: Vec<(isize, isize)> = e.0.iter().map(|&(_, a, b)| (a, b)).collect();
    spans.sort();
    spans.dedup();
    let empty = if max { f32::MIN } else { f32::MAX };
    let mut out = Plane::new(w, p.h, empty);
    for (a, b) in spans {
        let mut rows = vec![0.0; p.d.len()];
        rows.par_chunks_mut(w).zip(p.d.par_chunks(w)).for_each_init(Vec::new, |work, (o, s)| slide(s, a, b, max, o, work));
        let offsets: Vec<isize> = e.0.iter().filter(|r| (r.1, r.2) == (a, b)).map(|r| r.0).collect();
        out.d.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            for &dy in &offsets {
                let sy = y as isize + dy;
                if sy < 0 || sy >= p.h as isize {
                    continue;
                }
                for (o, &v) in o.iter_mut().zip(&rows[sy as usize * w..(sy as usize + 1) * w]) {
                    *o = if max { o.max(v) } else { o.min(v) };
                }
            }
        });
    }
    out
}

pub fn dilate(p: &Plane, e: &Elem) -> Plane {
    morph(p, e, true)
}
pub fn erode(p: &Plane, e: &Elem) -> Plane {
    morph(p, e, false)
}
pub fn close(p: &Plane, e: &Elem) -> Plane {
    erode(&dilate(p, e), e)
}

// ------------------------------------------------------------------------------------------------ regions
#[derive(Clone, Copy, Default)]
pub struct Stat {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub area: usize,
    pub cx: f32,
    pub cy: f32,
}

/// 8-connected regions of pixels > 0.5. Returns labels (0 = background) and stats (index 0 unused).
pub fn components(p: &Plane) -> (Vec<u32>, Vec<Stat>) {
    let _t = crate::prof::span("filter components");
    let (w, h) = (p.w, p.h);
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut lab = vec![0u32; w * h];
    let mut parent = vec![0u32];
    for y in 0..h {
        for x in 0..w {
            if p.d[y * w + x] <= 0.5 {
                continue;
            }
            let mut l = 0u32;
            let mut join = |n: u32, parent: &mut Vec<u32>, l: &mut u32| {
                if n == 0 {
                    return;
                }
                let r = find(parent, n);
                if *l == 0 {
                    *l = r;
                } else if r != *l {
                    let (a, b) = (r.min(*l), r.max(*l));
                    parent[b as usize] = a;
                    *l = a;
                }
            };
            if x > 0 {
                join(lab[y * w + x - 1], &mut parent, &mut l);
            }
            if y > 0 {
                for nx in x.saturating_sub(1)..(x + 2).min(w) {
                    join(lab[(y - 1) * w + nx], &mut parent, &mut l);
                }
            }
            if l == 0 {
                l = parent.len() as u32;
                parent.push(l);
            }
            lab[y * w + x] = l;
        }
    }
    let mut id = vec![0u32; parent.len()];
    let mut stats = vec![Stat::default()];
    let mut sums: Vec<(f64, f64, usize, usize)> = vec![(0.0, 0.0, 0, 0)];
    for y in 0..h {
        for x in 0..w {
            let l = lab[y * w + x];
            if l == 0 {
                continue;
            }
            let r = find(&mut parent, l) as usize;
            if id[r] == 0 {
                id[r] = stats.len() as u32;
                stats.push(Stat { x, y, ..Default::default() });
                sums.push((0.0, 0.0, x, y));
            }
            let n = id[r] as usize;
            lab[y * w + x] = n as u32;
            let (s, m) = (&mut stats[n], &mut sums[n]);
            s.x = s.x.min(x);
            s.area += 1;
            m.0 += x as f64;
            m.1 += y as f64;
            m.2 = m.2.max(x);
            m.3 = m.3.max(y);
        }
    }
    for (s, m) in stats.iter_mut().zip(&sums).skip(1) {
        s.w = m.2 - s.x + 1;
        s.h = m.3 - s.y + 1;
        s.cx = (m.0 / s.area as f64) as f32;
        s.cy = (m.1 / s.area as f64) as f32;
    }
    (lab, stats)
}

/// Set pixels that are enclosed by a region (not reachable from the border through background).
pub fn fill_holes(p: &Plane) -> Plane {
    let (w, h) = (p.w, p.h);
    let mut outside = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let border = (0..w).flat_map(|x| [x, (h - 1) * w + x]).chain((0..h).flat_map(|y| [y * w, y * w + w - 1]));
    let mut push = |i: usize, outside: &mut Vec<bool>, stack: &mut Vec<usize>| {
        if p.d[i] <= 0.5 && !outside[i] {
            outside[i] = true;
            stack.push(i);
        }
    };
    for i in border {
        push(i, &mut outside, &mut stack);
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        if x > 0 {
            push(i - 1, &mut outside, &mut stack);
        }
        if x + 1 < w {
            push(i + 1, &mut outside, &mut stack);
        }
        if y > 0 {
            push(i - w, &mut outside, &mut stack);
        }
        if y + 1 < h {
            push(i + w, &mut outside, &mut stack);
        }
    }
    Plane { w, h, d: outside.iter().map(|&o| if o { 0.0 } else { 1.0 }).collect() }
}

/// Gradient magnitude from 3x3 Sobel kernels.
pub fn sobel_mag(p: &Plane) -> Plane {
    let (w, h) = (p.w, p.h);
    Plane::from_fn(w, h, |x, y| {
        let at = |dx: isize, dy: isize| p.d[reflect(y as isize + dy, h as isize) * w + reflect(x as isize + dx, w as isize)];
        let gx = at(1, -1) + 2.0 * at(1, 0) + at(1, 1) - at(-1, -1) - 2.0 * at(-1, 0) - at(-1, 1);
        let gy = at(-1, 1) + 2.0 * at(0, 1) + at(1, 1) - at(-1, -1) - 2.0 * at(0, -1) - at(1, -1);
        gx.hypot(gy)
    })
}

#[cfg(test)]
mod filter_tests {
    use super::*;

    fn picture(w: usize, h: usize) -> Plane {
        Plane::from_fn(w, h, |x, y| ((x * 37 + y * 91 + x * y % 13) % 101) as f32 / 10.0)
    }

    #[test]
    fn box_means_and_rectangles_match_a_plain_count() {
        for (w, h) in [(1, 5), (7, 3), (64, 301), (333, 90)] {
            let p = picture(w, h);
            for r in [1usize, 4, 9] {
                let mean = box_mean(&p, r);
                let rows = Plane::from_fn(w, h, |x, y| ((-(r as isize)..=r as isize).map(|d| p.d[y * w + reflect(x as isize + d, w as isize)] as f64).sum::<f64>() / (2 * r + 1) as f64) as f32);
                for y in 0..h {
                    for x in 0..w {
                        let want = (-(r as isize)..=r as isize).map(|d| rows.d[reflect(y as isize + d, h as isize) * w + x] as f64).sum::<f64>() / (2 * r + 1) as f64;
                        assert!((mean.d[y * w + x] - want as f32).abs() < 1e-4, "box {w}x{h} r{r}");
                    }
                }
                let e = Elem::rect(2 * r + 1, 2 * r + 1);
                for max in [false, true] {
                    let got = morph_small_rect(&p, &e, max).unwrap();
                    for y in 0..h {
                        for x in 0..w {
                            let near = e.0.iter().flat_map(|&(dy, a, b)| (a..b).map(move |dx| (x as isize + dx, y as isize + dy)));
                            let values = near.filter(|&(x, y)| x >= 0 && y >= 0 && x < w as isize && y < h as isize).map(|(x, y)| p.d[y as usize * w + x as usize]);
                            let want = if max { values.fold(f32::MIN, f32::max) } else { values.fold(f32::MAX, f32::min) };
                            assert_eq!(got.d[y * w + x], want, "morph {w}x{h} r{r} {max}");
                        }
                    }
                }
            }
        }
    }
}
