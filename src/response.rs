//! Camera JPEGs have their own tone curve (highlights squeezed, shadows lifted). The bracket reveals it: the same spot
//! seen at two exposures must differ by exactly the exposure ratio. Solve for the 256-step inverse curve that fits.

const SMOOTH: f64 = 30.0;
const CLIP_LEVEL: usize = 250; // levels from here up count as clipped (1.0)

/// `frames` are 8-bit samples of the same spots (darkest first), `evs` their exposure values. `None` if the bracket does
/// not cover enough of the range to tell.
pub fn inverse_curve(frames: &[Vec<u8>], evs: &[f32]) -> Option<[f32; 256]> {
    let mut a = vec![[0.0f64; 256]; 256];
    let mut b = [0.0f64; 256];
    let mut add = |terms: &[(usize, f64)], rhs: f64| {
        for &(i, x) in terms {
            b[i] += x * rhs;
            for &(j, y) in terms {
                a[i][j] += x * y;
            }
        }
    };
    let mut pairs = 0;
    for k in 1..frames.len() {
        let stops = (evs[k] - evs[k - 1]) as f64;
        if stops <= 0.0 {
            continue;
        }
        for (&lo, &hi) in frames[k - 1].iter().zip(&frames[k]) {
            let (lo, hi) = (lo as usize, hi as usize);
            if lo < 5 || hi > CLIP_LEVEL || hi <= lo {
                continue;
            }
            let w = lo.min(255 - lo).min(hi).min(255 - hi) as f64 / 127.0 + 0.05;
            add(&[(hi, w), (lo, -w)], w * stops);
            pairs += 1;
        }
    }
    if pairs < 2000 {
        return None;
    }
    for j in 0..254 {
        add(&[(j, SMOOTH), (j + 1, -2.0 * SMOOTH), (j + 2, SMOOTH)], 0.0);
    }
    add(&[(128, 10.0)], 0.0); // the overall scale is free; pin one point
    // Gaussian elimination; the matrix is symmetric positive definite
    for i in 0..256 {
        let pivot = a[i][i];
        if pivot.abs() < 1e-12 {
            return None;
        }
        let row = a[i];
        for r in i + 1..256 {
            let f = a[r][i] / pivot;
            if f != 0.0 {
                for c in i..256 {
                    a[r][c] -= f * row[c];
                }
                b[r] -= f * b[i];
            }
        }
    }
    let mut g = [0.0f64; 256];
    for i in (0..256).rev() {
        let s: f64 = (i + 1..256).map(|c| a[i][c] * g[c]).sum();
        g[i] = (b[i] - s) / a[i][i];
    }
    for i in 1..256 {
        g[i] = g[i].max(g[i - 1]);
    }
    let mut lut: [f32; 256] = std::array::from_fn(|i| (g[i] - g[CLIP_LEVEL]).exp2().min(1.0) as f32);
    lut[0] = 0.0;
    // the lowest levels have no data; run them straight down to black
    for i in 1..5 {
        lut[i] = lut[5] * i as f32 / 5.0;
    }
    Some(lut)
}

#[cfg(test)]
mod tests {
    #[test]
    fn recovers_a_known_curve() {
        // a camera that squeezes highlights: encoded = (light / (light + 0.35)) rescaled
        let encode = |l: f32| (255.0 * (l / (l + 0.35)) * 1.35).min(255.0).round() as u8;
        let spots: Vec<f32> = (0..20000).map(|i| (-9.0 + 11.0 * i as f32 / 20000.0).exp2()).collect();
        let evs = [-2.0, 0.0, 2.0];
        let frames: Vec<Vec<u8>> = evs.iter().map(|&e: &f32| spots.iter().map(|&s| encode(s * e.exp2())).collect()).collect();
        let lut = super::inverse_curve(&frames, &evs).expect("curve");
        // light ratios between two levels must match the true curve within a quarter stop
        let truth = |v: f32| 0.35 * (v / 255.0 / 1.35) / (1.0 - v / 255.0 / 1.35);
        for (lo, hi) in [(40, 120), (120, 200), (200, 240)] {
            let got = (lut[hi] / lut[lo]).log2();
            let want = (truth(hi as f32) / truth(lo as f32)).log2();
            assert!((got - want).abs() < 0.25, "{lo}..{hi}: got {got} stops, want {want}");
        }
    }
}
