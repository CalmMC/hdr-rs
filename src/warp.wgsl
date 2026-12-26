// Lens-distortion + vertical/roll correction of one plane (bicubic, edges replicated).
// p: width, height, then f32 bit patterns: focal*zoom, focal, the 9 rotation coefficients (dst ray -> src ray),
// then the lens curve sample count (0 = none) and its samples.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

fn num(i: u32) -> f32 { return bitcast<f32>(p[i]); }

fn weights(t: f32) -> vec4<f32> {
    let a = -0.75;
    let c0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a;
    let c1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let u = 1.0 - t;
    let c2 = ((a + 2.0) * u - (a + 3.0)) * u * u + 1.0;
    return vec4<f32>(c0, c1, c2, 1.0 - c0 - c1 - c2);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = p[0];
    let h = p[1];
    if (id.x >= w || id.y >= h) { return; }
    let cx = f32(w) / 2.0;
    let cy = f32(h) / 2.0;
    let x = (f32(id.x) - cx) / num(2u);
    let y = (f32(id.y) - cy) / num(2u);
    let dz = num(10u) * x + num(11u) * y + num(12u);
    let xu = (num(4u) * x + num(5u) * y + num(6u)) / dz;
    let yu = (num(7u) * x + num(8u) * y + num(9u)) / dz;
    let f = num(3u);
    var px = xu * f;
    var py = yu * f;
    let n = p[13];
    if (n > 1u) {
        let rho = clamp(length(vec2<f32>(px, py)) / length(vec2<f32>(cx, cy)), 0.0, 1.0) * f32(n - 1u);
        let i = min(u32(rho), n - 2u);
        let s = 1.0 + mix(num(14u + i), num(15u + i), rho - f32(i));
        px *= s;
        py *= s;
    }
    let sx = px + cx;
    let sy = py + cy;
    let bx = floor(sx);
    let by = floor(sy);
    let wx = weights(sx - bx);
    let wy = weights(sy - by);
    var sum = 0.0;
    for (var j = 0; j < 4; j++) {
        let yy = u32(clamp(i32(by) - 1 + j, 0, i32(h) - 1));
        var row = 0.0;
        for (var k = 0; k < 4; k++) {
            row += wx[k] * src[yy * w + u32(clamp(i32(bx) - 1 + k, 0, i32(w) - 1))];
        }
        sum += wy[j] * row;
    }
    dst[id.y * w + id.x] = sum;
}
