// Neighbourhood filters on one plane.
// p: mode, width, height, count, then per mode:
//   0 / 1  weighted sum along x / y: `count` weights (f32 bits), borders mirrored
//   2 / 3  smallest / largest value under an element: `count` rows of (dy, from, to), outside the picture ignored
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

fn mirror(i: i32, n: i32) -> i32 {
    if (n == 1) { return 0; }
    var j = i;
    while (j < 0 || j >= n) {
        if (j < 0) { j = -j; } else { j = 2 * n - 2 - j; }
    }
    return j;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let mode = p[0];
    let w = i32(p[1]);
    let h = i32(p[2]);
    let count = i32(p[3]);
    let x = i32(id.x);
    let y = i32(id.y);
    if (x >= w || y >= h) { return; }
    var acc: f32 = 0.0;
    if (mode < 2u) {
        for (var j = 0; j < count; j++) {
            let o = j - count / 2;
            var pos = y * w + mirror(x + o, w);
            if (mode == 1u) { pos = mirror(y + o, h) * w + x; }
            acc += bitcast<f32>(p[4 + j]) * src[pos];
        }
    } else {
        let largest = mode == 3u;
        acc = select(3.4e38, -3.4e38, largest);
        for (var j = 0; j < count; j++) {
            let sy = y + bitcast<i32>(p[4 + 3 * j]);
            if (sy < 0 || sy >= h) { continue; }
            let first = max(x + bitcast<i32>(p[5 + 3 * j]), 0);
            let last = min(x + bitcast<i32>(p[6 + 3 * j]), w);
            for (var sx = first; sx < last; sx++) {
                let v = src[sy * w + sx];
                acc = select(min(acc, v), max(acc, v), largest);
            }
        }
    }
    dst[y * w + x] = acc;
}
