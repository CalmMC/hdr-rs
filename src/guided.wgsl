// Edge-following filter guided by three colours, for one tile, in the steps the CPU version takes (objects.rs).
// input: per pixel (r, g, b, p), colours centred on zero. x, y: working buffers of up to four values per pixel,
// stored as whole planes one after the other. params: width, height, step, radius, slots, eps as f32 bits.
struct Params {
    w: u32,
    h: u32,
    mode: u32,
    radius: u32,
    slots: u32,
    eps: u32,
}
@group(0) @binding(0) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> params: Params;

// Mirror a position outside the line back into it, the edge pixel not repeated (as the CPU filters do).
fn reflect(i: i32, n: i32) -> i32 {
    if (n == 1) { return 0; }
    let period = 2 * n - 2;
    let m = abs(i) % period;
    return select(m, period - m, m >= n);
}

// Mean over 2r+1 along one line, as a running sum; `rows` says which way the line lies.
fn mean_line(line: u32, rows: bool) {
    let w = i32(params.w);
    let h = i32(params.h);
    let r = i32(params.radius);
    let length = select(h, w, rows);
    let stride = select(w, 1, rows);
    let start = select(i32(line), i32(line) * w, rows);
    let norm = 1.0 / f32(2 * r + 1);
    for (var s = 0u; s < params.slots; s = s + 1u) {
        let base = i32(s) * w * h + start;
        var sum = vec4<f32>(0.0);
        for (var k = -r; k <= r; k = k + 1) {
            let at = base + reflect(k, length) * stride;
            if (rows) { sum = sum + x[at]; } else { sum = sum + y[at]; }
        }
        for (var i = 0; i < length; i = i + 1) {
            if (rows) { y[base + i * stride] = sum * norm; } else { x[base + i * stride] = sum * norm; }
            let entering = base + reflect(i + r + 1, length) * stride;
            let leaving = base + reflect(i - r, length) * stride;
            if (rows) { sum = sum + x[entering] - x[leaving]; } else { sum = sum + y[entering] - y[leaving]; }
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = params.w;
    let h = params.h;
    let n = w * h;
    // line steps: 1 along rows (x -> y), 2 down columns (y -> x)
    if (params.mode == 1u) {
        if (id.x < h) { mean_line(id.x, true); }
        return;
    }
    if (params.mode == 2u) {
        if (id.x < w) { mean_line(id.x, false); }
        return;
    }
    if (id.x >= w || id.y >= h) { return; }
    let i = id.y * w + id.x;
    let g = input[i];
    if (params.mode == 0u) {
        x[i] = g;
        x[n + i] = vec4<f32>(g.r * g.a, g.g * g.a, g.b * g.a, g.g * g.g);
        x[2u * n + i] = vec4<f32>(g.r * g.r, g.r * g.g, g.r * g.b, g.g * g.b);
        x[3u * n + i] = vec4<f32>(g.b * g.b, 0.0, 0.0, 0.0);
    } else if (params.mode == 3u) {
        let m = x[i];
        let cross = x[n + i];
        let second = x[2u * n + i];
        let eps = bitcast<f32>(params.eps);
        let rr = second.x - m.r * m.r + eps;
        let rg = second.y - m.r * m.g;
        let rb = second.z - m.r * m.b;
        let gg = cross.w - m.g * m.g + eps;
        let gb = second.w - m.g * m.b;
        let bb = x[3u * n + i].x - m.b * m.b + eps;
        let c0 = gg * bb - gb * gb;
        let c1 = gb * rb - rg * bb;
        let c2 = rg * gb - gg * rb;
        let c3 = rr * bb - rb * rb;
        let c4 = rg * rb - rr * gb;
        let c5 = rr * gg - rg * rg;
        let det = max(rr * c0 + rg * c1 + rb * c2, 1e-12);
        let s = cross.xyz - m.rgb * m.a;
        let k = vec3<f32>(dot(vec3<f32>(c0, c1, c2), s), dot(vec3<f32>(c1, c3, c4), s), dot(vec3<f32>(c2, c4, c5), s)) / det;
        y[i] = vec4<f32>(k, m.a - dot(k, m.rgb));
    } else if (params.mode == 4u) {
        // one-slot means are taken from x, so the coefficients move there first
        x[i] = y[i];
    } else {
        let k = x[i];
        y[i] = vec4<f32>(dot(k.rgb, g.rgb) + k.a, 0.0, 0.0, 0.0);
    }
}
