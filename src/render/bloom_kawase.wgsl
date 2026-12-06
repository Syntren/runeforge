struct BloomUniform {
    texel_size: vec2<f32>,
    threshold: f32,
    offset: f32,
};

@group(0) @binding(0)
var<uniform> cfg: BloomUniform;

@group(0) @binding(1)
var src_tex: texture_2d<f32>;

@group(0) @binding(2)
var src_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let hp = cfg.texel_size * cfg.offset;
    var sum = textureSample(src_tex, src_sampler, in.uv).rgb * 4.0;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x, -hp.y)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x,  hp.y)).rgb;
    let avg = sum / 8.0;
    let luma = dot(avg, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = max(0.0, luma - cfg.threshold) / max(luma, 0.0001);
    return vec4<f32>(avg * soft, 1.0);
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let hp = cfg.texel_size * cfg.offset;
    var sum = vec3<f32>(0.0);
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x * 2.0, 0.0)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x * 2.0, 0.0)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0, -hp.y * 2.0)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0,  hp.y * 2.0)).rgb;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x, -hp.y)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x,  hp.y)).rgb * 2.0;
    return vec4<f32>(sum / 12.0, 1.0);
}
