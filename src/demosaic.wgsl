// Malvar-He-Cutler gradient-corrected demosaic of a Bayer plane, followed by the camera -> sRGB matrix.
// src: white-balanced CFA values 0..1. dst: three planes (R, G, B). p: width, height, colour of the 2x2 cell (4 words),
// then the 9 matrix coefficients as f32 bit patterns.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

fn mirror(i: i32, n: i32) -> i32 {
    // reflection that keeps the Bayer phase
    if (i < 0) { return -i; }
    if (i >= n) { return 2 * n - 2 - i; }
    return i;
}

fn at(x: i32, y: i32) -> f32 {
    let w = i32(p[0]);
    return src[mirror(y, i32(p[1])) * w + mirror(x, w)];
}

fn colour(x: u32, y: u32) -> u32 {
    let c = p[2u + (y & 1u) * 2u + (x & 1u)];
    return select(c, 1u, c == 3u); // second green
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p[0] || id.y >= p[1]) { return; }
    let x = i32(id.x);
    let y = i32(id.y);
    let c = at(x, y);
    let n1 = at(x, y - 1) + at(x, y + 1);
    let h1 = at(x - 1, y) + at(x + 1, y);
    let n2 = at(x, y - 2) + at(x, y + 2);
    let h2 = at(x - 2, y) + at(x + 2, y);
    let diag = at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1);

    var rgb = vec3<f32>(c, c, c);
    let own = colour(id.x, id.y);
    if (own == 1u) {
        // green site: one of red/blue lies in this row, the other in this column
        let row = (5.0 * c + 4.0 * h1 - h2 + 0.5 * n2 - diag) / 8.0;
        let col = (5.0 * c + 4.0 * n1 - n2 + 0.5 * h2 - diag) / 8.0;
        if (colour(id.x + 1u, id.y) == 0u) {
            rgb = vec3<f32>(row, c, col);
        } else {
            rgb = vec3<f32>(col, c, row);
        }
    } else {
        let g = (4.0 * c + 2.0 * (n1 + h1) - (n2 + h2)) / 8.0;
        let other = (6.0 * c + 2.0 * diag - 1.5 * (n2 + h2)) / 8.0;
        if (own == 0u) {
            rgb = vec3<f32>(c, g, other);
        } else {
            rgb = vec3<f32>(other, g, c);
        }
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    let i = id.y * p[0] + id.x;
    let n = p[0] * p[1];
    for (var k = 0u; k < 3u; k++) {
        let v = bitcast<f32>(p[6u + 3u * k]) * rgb.x + bitcast<f32>(p[7u + 3u * k]) * rgb.y + bitcast<f32>(p[8u + 3u * k]) * rgb.z;
        dst[k * n + i] = clamp(v, 0.0, 1.0);
    }
}
