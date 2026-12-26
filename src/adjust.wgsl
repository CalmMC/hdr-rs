// The user's own adjustments, one pixel at a time, so a small preview and the full photo come out alike.
struct Values { room_light: f32, room_warmth: f32, window_light: f32, window_warmth: f32, window_colour: f32, colour: f32, shadows: f32, count: u32 }

@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>; // red, green, blue, window mask
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v: Values;

fn linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.y * groups.x * 64u + id.x;
    if i >= v.count { return; }
    let p = source[i];
    let glass = p.w;
    let light = mix(v.room_light, v.window_light, glass);
    let warmth = mix(v.room_warmth, v.window_warmth, glass);
    let gain = exp2(light) * vec3<f32>(exp2(0.25 * warmth), 1.0, exp2(-0.25 * warmth));
    var c = linear(p.rgb) * gain;
    // what a brighter setting would push past white rolls off instead of clipping
    if light > 0.0 {
        c = select(c, 0.8 + 0.2 * tanh((c - 0.8) / 0.2), c > vec3<f32>(0.8));
    }
    c = srgb(c);
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lift = v.shadows * 0.25 * (1.0 - smoothstep(0.0, 0.6, luma)) * smoothstep(0.0, 0.08, luma);
    let strength = max(0.0, 1.0 + v.colour + glass * v.window_colour);
    c = vec3<f32>(luma + lift) + (c - vec3<f32>(luma)) * strength;
    result[i] = vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
