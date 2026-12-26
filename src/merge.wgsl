// Adds one frame of a bracket to the running sums, warped onto the reference frame on the way; a last pass divides.
// src: the frame's three planes (R, G, B), linear. acc: four planes (sum R, G, B, sum of weights).
// p: width, height, mode (0 first frame, 1 later frame, 2 divide), 1 if the frame needs no warping,
// exposure gain, then the 3x3 map from reference to frame in coordinates centred and scaled by half the width.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> acc: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

fn m(i: u32) -> f32 {
    return bitcast<f32>(p[5u + i]);
}

fn sample(plane: u32, x: f32, y: f32) -> f32 {
    let w = p[0];
    let h = p[1];
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let fx = x - floor(x);
    let fy = y - floor(y);
    let o = plane * w * h;
    let top = mix(src[o + y0 * w + x0], src[o + y0 * w + x1], fx);
    let bottom = mix(src[o + y1 * w + x0], src[o + y1 * w + x1], fx);
    return mix(top, bottom, fy);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = p[0];
    let h = p[1];
    if (id.x >= w || id.y >= h) { return; }
    let n = w * h;
    let i = id.y * w + id.x;
    if (p[2] == 2u) {
        let d = max(acc[3u * n + i], 1e-6);
        acc[i] = acc[i] / d;
        acc[n + i] = acc[n + i] / d;
        acc[2u * n + i] = acc[2u * n + i] / d;
        return;
    }
    var rgb: vec3<f32>;
    if (p[3] == 1u) {
        rgb = vec3<f32>(src[i], src[n + i], src[2u * n + i]);
    } else {
        let half_width = f32(w) * 0.5;
        let cx = (f32(w) - 1.0) * 0.5;
        let cy = (f32(h) - 1.0) * 0.5;
        let u = (f32(id.x) - cx) / half_width;
        let v = (f32(id.y) - cy) / half_width;
        let z = m(6u) * u + m(7u) * v + m(8u);
        let x = (m(0u) * u + m(1u) * v + m(2u)) / z * half_width + cx;
        let y = (m(3u) * u + m(4u) * v + m(5u)) / z * half_width + cy;
        // outside the frame there is nothing to add
        if (x < 0.0 || y < 0.0 || x > f32(w - 1u) || y > f32(h - 1u)) { return; }
        rgb = vec3<f32>(sample(0u, x, y), sample(1u, x, y), sample(2u, x, y));
    }
    let top = max(rgb.r, max(rgb.g, rgb.b));
    var weight = clamp((top - 0.01) / 0.05, 0.0, 1.0) * clamp((0.93 - top) / 0.10, 0.0, 1.0) * (0.2 + rgb.g);
    var gain = bitcast<f32>(p[4]);
    if (p[2] == 0u) {
        weight = max(weight, 1e-3); // the darkest frame always contributes
        acc[i] = 0.0;
        acc[n + i] = 0.0;
        acc[2u * n + i] = 0.0;
        acc[3u * n + i] = 0.0;
    }
    acc[i] = acc[i] + rgb.r * gain * weight;
    acc[n + i] = acc[n + i] + rgb.g * gain * weight;
    acc[2u * n + i] = acc[2u * n + i] + rgb.b * gain * weight;
    acc[3u * n + i] = acc[3u * n + i] + weight;
}
