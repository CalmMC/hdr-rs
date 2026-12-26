// The room model's operations. A feature map is rows of pixels, each row holding its channels, so data is
// [rows][channels]. Numbers are read four at a time; channel counts that are summed over are multiples of four.
struct Params {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
    i: u32,
    j: u32,
}
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> p: Params;
@group(0) @binding(4) var<storage, read> extra: array<f32>;
@group(0) @binding(5) var<storage, read> extra2: array<f32>;

// dst[rows][outputs] += src[first_at(row)][inputs] * weight[outputs][offset + input]
// a rows, b inputs, c outputs, d offset into a weight row, e length of a weight row,
// f, g width and height of the source map, h, i of the output map (nearest enlargement), j bias in extra
fn source_row(row: u32) -> u32 {
    if (p.f == p.h) { return row; }
    let x = (row % p.h) * p.f / p.h;
    let y = (row / p.h) * p.g / p.i;
    return y * p.f + x;
}

// The same buffers seen as groups of four: one load fetches four numbers.
@group(0) @binding(0) var<storage, read> src4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weight4: array<vec4<f32>>;

// A tile is 32 rows by 32 outputs; the inputs are walked 64 numbers (16 groups) at a time. Each tile is fetched once
// into the card's shared memory, where all 64 threads use it; a thread works out a 4 x 4 block of the result.
var<workgroup> row_tile: array<array<vec4<f32>, 16>, 32>;
var<workgroup> col_tile: array<array<vec4<f32>, 16>, 32>;

@compute @workgroup_size(8, 8)
fn matmul(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    let row0 = group.x * 32u;
    let col0 = group.y * 32u;
    let block = vec2<u32>(me % 8u, me / 8u) * 4u;
    let groups = p.b / 4u;
    var acc: mat4x4<f32>; // acc[r][c]
    for (var k0 = 0u; k0 < groups; k0 += 16u) {
        workgroupBarrier();
        // each thread fetches its share: 8 groups for the rows, 8 for the outputs
        for (var n = 0u; n < 8u; n++) {
            let at = me + n * 64u;
            let line = at / 16u;
            let k = k0 + at % 16u;
            var a = vec4<f32>(0.0);
            var w = vec4<f32>(0.0);
            if (k < groups) {
                if (row0 + line < p.a) { a = src4[source_row(row0 + line) * groups + k]; }
                if (col0 + line < p.c) { w = weight4[((col0 + line) * p.e + p.d) / 4u + k]; }
            }
            row_tile[line][at % 16u] = a;
            col_tile[line][at % 16u] = w;
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k++) {
            let w = mat4x4<f32>(col_tile[block.y][k], col_tile[block.y + 1u][k], col_tile[block.y + 2u][k], col_tile[block.y + 3u][k]);
            acc[0] += row_tile[block.x][k] * w;
            acc[1] += row_tile[block.x + 1u][k] * w;
            acc[2] += row_tile[block.x + 2u][k] * w;
            acc[3] += row_tile[block.x + 3u][k] * w;
        }
    }
    for (var r = 0u; r < 4u; r++) {
        let row = row0 + block.x + r;
        if (row >= p.a) { break; }
        for (var c = 0u; c < 4u; c++) {
            let col = col0 + block.y + c;
            if (col >= p.c) { break; }
            var v = acc[r][c];
            if (p.j == 1u) { v += extra[col]; }
            dst[row * p.c + col] += v;
        }
    }
}

// a input channels, b output channels, c kernel size, d stride, e padding, f, g input width and height,
// h, i output width and height, j 1 when each channel has its own kernel
@compute @workgroup_size(8, 8)
fn conv(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x;
    let out = id.y;
    if (pixel >= p.h * p.i || out >= p.b) { return; }
    let ox = i32((pixel % p.h) * p.d) - i32(p.e);
    let oy = i32((pixel / p.h) * p.d) - i32(p.e);
    let own = p.j == 1u;
    let inputs = select(p.a, 1u, own);
    var sum = extra[out];
    for (var ky = 0u; ky < p.c; ky++) {
        let y = oy + i32(ky);
        if (y < 0 || y >= i32(p.g)) { continue; }
        for (var kx = 0u; kx < p.c; kx++) {
            let x = ox + i32(kx);
            if (x < 0 || x >= i32(p.f)) { continue; }
            let at = (u32(y) * p.f + u32(x)) * p.a;
            for (var n = 0u; n < inputs; n++) {
                let channel = select(n, out, own);
                sum += src[at + channel] * weight[((out * inputs + n) * p.c + ky) * p.c + kx];
            }
        }
    }
    dst[pixel * p.b + out] = sum;
}

// The two common convolutions four numbers at a time, with the weights rearranged to match (see Network::new).
// Parameters as for conv; a and b are multiples of four.
@group(0) @binding(2) var<storage, read_write> dst4: array<vec4<f32>>;

// every output sees every input: weight is [outputs][ky][kx][inputs]. A thread works out four outputs.
@compute @workgroup_size(8, 8)
fn conv_dense(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x;
    let out = id.y * 4u;
    if (pixel >= p.h * p.i || out >= p.b) { return; }
    let ox = i32((pixel % p.h) * p.d) - i32(p.e);
    let oy = i32((pixel / p.h) * p.d) - i32(p.e);
    let quads = p.a / 4u;
    let per_out = p.c * p.c * quads;
    var sum = vec4<f32>(extra[out], extra[out + 1u], extra[out + 2u], extra[out + 3u]);
    for (var ky = 0u; ky < p.c; ky++) {
        let y = oy + i32(ky);
        if (y < 0 || y >= i32(p.g)) { continue; }
        for (var kx = 0u; kx < p.c; kx++) {
            let x = ox + i32(kx);
            if (x < 0 || x >= i32(p.f)) { continue; }
            let from_src = (u32(y) * p.f + u32(x)) * quads;
            let from_weight = out * per_out + (ky * p.c + kx) * quads;
            for (var n = 0u; n < quads; n++) {
                let a = src4[from_src + n];
                let at = from_weight + n;
                sum += a * mat4x4<f32>(weight4[at], weight4[at + per_out], weight4[at + 2u * per_out], weight4[at + 3u * per_out]);
            }
        }
    }
    dst4[(pixel * p.b + out) / 4u] = sum;
}

// each channel on its own: weight is [ky][kx][channels]. A thread works out four channels.
@compute @workgroup_size(8, 8)
fn conv_own(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = id.x;
    let quad = id.y;
    let quads = p.b / 4u;
    if (pixel >= p.h * p.i || quad >= quads) { return; }
    let ox = i32((pixel % p.h) * p.d) - i32(p.e);
    let oy = i32((pixel / p.h) * p.d) - i32(p.e);
    var sum = vec4<f32>(extra[quad * 4u], extra[quad * 4u + 1u], extra[quad * 4u + 2u], extra[quad * 4u + 3u]);
    for (var ky = 0u; ky < p.c; ky++) {
        let y = oy + i32(ky);
        if (y < 0 || y >= i32(p.g)) { continue; }
        for (var kx = 0u; kx < p.c; kx++) {
            let x = ox + i32(kx);
            if (x < 0 || x >= i32(p.f)) { continue; }
            sum += src4[(u32(y) * p.f + u32(x)) * quads + quad] * weight4[(ky * p.c + kx) * quads + quad];
        }
    }
    dst4[pixel * quads + quad] = sum;
}

// a rows, b channels, c epsilon bits; extra scale, extra2 shift
@compute @workgroup_size(64)
fn layer_norm(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.a) { return; }
    let quads = p.b / 4u;
    let base = id.x * quads;
    var total = vec4<f32>(0.0);
    for (var n = 0u; n < quads; n++) { total += src4[base + n]; }
    let mean = dot(total, vec4<f32>(1.0)) / f32(p.b);
    var spread = vec4<f32>(0.0);
    for (var n = 0u; n < quads; n++) {
        let d = src4[base + n] - mean;
        spread += d * d;
    }
    let scale = inverseSqrt(dot(spread, vec4<f32>(1.0)) / f32(p.b) + bitcast<f32>(p.c));
    for (var n = 0u; n < quads; n++) {
        let c = n * 4u;
        let gain = vec4<f32>(extra[c], extra[c + 1u], extra[c + 2u], extra[c + 3u]);
        let shift = vec4<f32>(extra2[c], extra2[c + 1u], extra2[c + 2u], extra2[c + 3u]);
        dst4[base + n] = (src4[base + n] - mean) * scale * gain + shift;
    }
}

// batch norm as used after training (fixed mean and variance), then relu.
// a values, b channels, c epsilon bits; weight holds mean then variance, extra scale, extra2 shift
@compute @workgroup_size(64)
fn batch_relu(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let at = id.x + id.y * groups.x * 64u;
    if (at >= p.a) { return; }
    let c = at % p.b;
    let v = (src[at] - weight[c]) * inverseSqrt(weight[p.b + c] + bitcast<f32>(p.c));
    dst[at] = max(v * extra[c] + extra2[c], 0.0);
}

fn erf(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let r = 1.0 - t * exp(poly);
    return select(-r, r, x >= 0.0);
}

// a values
@compute @workgroup_size(64)
fn gelu(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let at = id.x + id.y * groups.x * 64u;
    if (at >= p.a) { return; }
    let v = src[at];
    dst[at] = 0.5 * v * (1.0 + erf(v * 0.70710678118));
}

// a values: dst += src
@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let at = id.x + id.y * groups.x * 64u;
    if (at >= p.a) { return; }
    dst[at] += src[at];
}

// Attention of each query row over all keys, one head at a time: a query rows, b key rows, c channels, d heads.
// src queries, weight keys, extra values. 64 queries share each tile of 16 keys and values, fetched once into shared
// memory; the softmax is built up as the tiles are read.
var<workgroup> key_tile: array<array<vec4<f32>, 16>, 16>;
var<workgroup> value_tile: array<array<vec4<f32>, 16>, 16>;
@group(0) @binding(4) var<storage, read> values4: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) me: u32) {
    let row = group.x * 64u + me;
    let head = group.y;
    let quads = p.c / p.d / 4u;
    let stride = p.c / 4u;
    let first = head * quads;
    var q: array<vec4<f32>, 16>;
    var out: array<vec4<f32>, 16>;
    let scale = inverseSqrt(f32(quads * 4u));
    for (var n = 0u; n < quads; n++) {
        if (row < p.a) { q[n] = src4[row * stride + first + n] * scale; }
        out[n] = vec4<f32>(0.0);
    }
    var top = -1e30;
    var total = 0.0;
    for (var k0 = 0u; k0 < p.b; k0 += 16u) {
        workgroupBarrier();
        for (var at = me; at < 16u * quads; at += 64u) {
            let key = k0 + at / quads;
            if (key < p.b) {
                let from_key = key * stride + first + at % quads;
                key_tile[at / quads][at % quads] = weight4[from_key];
                value_tile[at / quads][at % quads] = values4[from_key];
            }
        }
        workgroupBarrier();
        let here = min(16u, p.b - k0);
        for (var key = 0u; key < here; key++) {
            var score = 0.0;
            for (var n = 0u; n < quads; n++) { score += dot(q[n], key_tile[key][n]); }
            var keep = 1.0;
            if (score > top) {
                keep = exp(top - score);
                top = score;
            }
            let share = exp(score - top);
            total = total * keep + share;
            for (var n = 0u; n < quads; n++) { out[n] = out[n] * keep + share * value_tile[key][n]; }
        }
    }
    if (row >= p.a) { return; }
    for (var n = 0u; n < quads; n++) {
        let v = out[n] / total;
        let at = row * p.c + (first + n) * 4u;
        dst[at] = v.x;
        dst[at + 1u] = v.y;
        dst[at + 2u] = v.z;
        dst[at + 3u] = v.w;
    }
}

// a rows, b channels
@compute @workgroup_size(64)
fn softmax(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.a) { return; }
    let first_at = id.x * p.b;
    var top = src[first_at];
    for (var c = 1u; c < p.b; c++) { top = max(top, src[first_at + c]); }
    var total = 0.0;
    for (var c = 0u; c < p.b; c++) { total += exp(src[first_at + c] - top); }
    for (var c = 0u; c < p.b; c++) { dst[first_at + c] = exp(src[first_at + c] - top) / total; }
}

// The tracer's own steps (trace_gpu.rs).

// The smoother gelu that network was trained with. a values
@compute @workgroup_size(64)
fn gelu_tanh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let at = id.x + id.y * groups.x * 64u;
    if (at >= p.a) { return; }
    let v = src[at];
    dst[at] = 0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
}

// Cut a map into square windows, or put the windows back: a output rows, b channels, c map width, d map height,
// e window side, f windows across, g 0 to cut and 1 to put back. Places outside the map are zero.
@compute @workgroup_size(64)
fn windows(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let row = id.x + id.y * groups.x * 64u;
    if (row >= p.a) { return; }
    var other: u32;
    var inside = true;
    if (p.g == 0u) {
        let size = p.e * p.e;
        let window = row / size;
        let x = (window % p.f) * p.e + row % size % p.e;
        let y = (window / p.f) * p.e + row % size / p.e;
        inside = x < p.c && y < p.d;
        other = y * p.c + x;
    } else {
        let x = row % p.c;
        let y = row / p.c;
        other = ((y / p.e) * p.f + x / p.e) * p.e * p.e + (y % p.e) * p.e + x % p.e;
    }
    for (var c = 0u; c < p.b; c++) {
        var v = 0.0;
        if (inside) { v = src[other * p.b + c]; }
        dst[row * p.b + c] = v;
    }
}

// Attention inside each window, one head at a time, with a learned weight for every pair of places.
// a rows, b places in a window, c head size (32), d heads; src holds per head its query, key and value;
// weight holds the pair weights [heads][places][places]
@compute @workgroup_size(8, 8)
fn window_attention(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    let head = id.y;
    if (row >= p.a || head >= p.d) { return; }
    let quads = p.c / 4u;
    let stride = p.d * p.c * 3u;
    let at_head = head * p.c * 3u;
    let first = (row / p.b) * p.b;
    let pairs = (head * p.b + row % p.b) * p.b;
    var q: array<vec4<f32>, 8>;
    var out: array<vec4<f32>, 8>;
    let scale = inverseSqrt(f32(p.c));
    for (var n = 0u; n < quads; n++) {
        let at = row * stride + at_head + n * 4u;
        q[n] = vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]) * scale;
        out[n] = vec4<f32>(0.0);
    }
    var top = -1e30;
    var total = 0.0;
    for (var key = 0u; key < p.b; key++) {
        let base = (first + key) * stride + at_head;
        var score = weight[pairs + key];
        for (var n = 0u; n < quads; n++) {
            let at = base + p.c + n * 4u;
            score += dot(q[n], vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]));
        }
        var keep = 1.0;
        if (score > top) {
            keep = exp(top - score);
            top = score;
        }
        let share = exp(score - top);
        total = total * keep + share;
        for (var n = 0u; n < quads; n++) {
            let at = base + 2u * p.c + n * 4u;
            out[n] = out[n] * keep + share * vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]);
        }
    }
    for (var n = 0u; n < quads; n++) {
        let v = out[n] / total;
        let at = (row * p.d + head) * p.c + n * 4u;
        dst[at] = v.x;
        dst[at + 1u] = v.y;
        dst[at + 2u] = v.z;
        dst[at + 3u] = v.w;
    }
}
