// Poisson Rouge — Single-Draw-Call Instanced 2D Rounded-Rect & Glyph Shader
// Inspired by Ryan Fleury's RAD Debugger (src/render) — one shader renders
// every panel, border, drop shadow, KV bar, sparkline, selection, and Retina glyph.

#include <metal_stdlib>
using namespace metal;

struct UiUniforms {
    float2 viewport_size; // logical points (w, h)
    float  dpi_scale;     // backingScaleFactor (e.g. 2.0 on Retina)
    float  _pad;
};

struct UiRectInst {
    float4 rect;          // x0, y0, x1, y1 (logical points, top-left origin)
    float4 uv;            // u0, v0, u1, v1 (normalized [0,1] in R8 glyph atlas)
    float4 color_tl;      // RGBA
    float4 color_tr;      // RGBA
    float4 color_bl;      // RGBA
    float4 color_br;      // RGBA
    float4 clip_rect;     // x0, y0, x1, y1 (logical points)
    float4 corner_radii;  // tl, tr, br, bl (logical points)
    float4 params;        // x=border_thickness, y=edge_softness, z=tex_weight (0=solid, 1=R8 glyph), w=unused
};

struct UiVertOut {
    float4 position [[position]];
    float2 local_pos;     // logical points relative to rect center
    float2 half_size;     // logical points half-extent
    float2 screen_pos;    // logical points in viewport
    float2 uv;
    float4 color;
    float4 clip_rect;
    float  corner_radius;
    float  border_thickness;
    float  edge_softness;
    float  tex_weight;
};

// Triangle strip per quad: 4 vertices (0=TL, 1=TR, 2=BL, 3=BR)
vertex UiVertOut ui_rect_vs(
    uint vertex_id [[vertex_id]],
    uint inst_id   [[instance_id]],
    constant UiUniforms &u       [[buffer(0)]],
    device const UiRectInst *ins [[buffer(1)]]
) {
    UiRectInst r = ins[inst_id];
    float2 p0 = r.rect.xy;
    float2 p1 = r.rect.zw;
    float2 center = 0.5f * (p0 + p1);
    float2 half_sz = max(0.5f * (p1 - p0), float2(0.0f));

    // Slight pad when edge_softness > 1 (e.g. soft drop shadows)
    float pad = max(0.0f, r.params.y - 1.0f);
    float2 ext0 = p0 - float2(pad);
    float2 ext1 = p1 + float2(pad);

    float2 corner = float2((vertex_id & 1u) ? 1.0f : 0.0f,
                           (vertex_id & 2u) ? 1.0f : 0.0f);
    float2 pos = mix(ext0, ext1, corner);
    float2 uv  = mix(r.uv.xy, r.uv.zw, corner);

    float4 col;
    float rad;
    if (vertex_id == 0u)      { col = r.color_tl; rad = r.corner_radii.x; }
    else if (vertex_id == 1u) { col = r.color_tr; rad = r.corner_radii.y; }
    else if (vertex_id == 2u) { col = r.color_bl; rad = r.corner_radii.w; }
    else                      { col = r.color_br; rad = r.corner_radii.z; }

    float2 ndc;
    ndc.x = (pos.x / max(u.viewport_size.x, 1.0f)) * 2.0f - 1.0f;
    ndc.y = 1.0f - (pos.y / max(u.viewport_size.y, 1.0f)) * 2.0f;

    UiVertOut out;
    out.position         = float4(ndc, 0.0f, 1.0f);
    out.local_pos        = pos - center;
    out.half_size        = half_sz;
    out.screen_pos       = pos;
    out.uv               = uv;
    out.color            = col;
    out.clip_rect        = r.clip_rect;
    out.corner_radius    = min(rad, min(half_sz.x, half_sz.y));
    out.border_thickness = r.params.x;
    out.edge_softness    = max(r.params.y, 0.5f / max(u.dpi_scale, 1.0f));
    out.tex_weight       = r.params.z;
    return out;
}

static inline float rect_sdf(float2 sample_pos, float2 half_sz, float r) {
    float2 q = abs(sample_pos) - half_sz + float2(r);
    return min(max(q.x, q.y), 0.0f) + length(max(q, float2(0.0f))) - r;
}

fragment float4 ui_rect_fs(
    UiVertOut in [[stage_in]],
    texture2d<float> glyph_atlas [[texture(0)]],
    texture2d<float> image_tex   [[texture(1)]],
    sampler          atlas_samp  [[sampler(0)]]
) {
    // Per-instance software clip rect (zero Metal scissor flushes!)
    if (in.screen_pos.x < in.clip_rect.x || in.screen_pos.x > in.clip_rect.z ||
        in.screen_pos.y < in.clip_rect.y || in.screen_pos.y > in.clip_rect.w) {
        discard_fragment();
    }

    float4 color = in.color;

    // Full-color RGBA image / PDF-page path (with rounded-rect clip)
    if (in.tex_weight > 1.5f) {
        float4 texel = image_tex.sample(atlas_samp, in.uv);
        float d_outer = rect_sdf(in.local_pos, in.half_size, in.corner_radius);
        float outer_alpha = 1.0f - smoothstep(-in.edge_softness, in.edge_softness, d_outer);
        float4 out_col = float4(texel.rgb * color.rgb, texel.a * color.a * outer_alpha);
        if (out_col.a <= 0.002f) discard_fragment();
        return out_col;
    }

    // Glyph path: sample R8 alpha coverage from CoreText Retina atlas
    if (in.tex_weight > 0.5f) {
        float cov = glyph_atlas.sample(atlas_samp, in.uv).r;
        color.a *= cov;
        if (color.a <= 0.002f) discard_fragment();
        return color;
    }

    // Rounded-rect SDF + optional hollow border
    float softness = in.edge_softness;
    float d_outer = rect_sdf(in.local_pos, in.half_size, in.corner_radius);
    float outer_alpha = 1.0f - smoothstep(-softness, softness, d_outer);

    float border_alpha = 1.0f;
    if (in.border_thickness > 0.0f) {
        float2 inner_half = max(in.half_size - float2(in.border_thickness), float2(0.0f));
        float inner_r = max(in.corner_radius - in.border_thickness, 0.0f);
        float d_inner = rect_sdf(in.local_pos, inner_half, inner_r);
        border_alpha = smoothstep(-softness, softness, d_inner);
    }

    color.a *= outer_alpha * border_alpha;
    if (color.a <= 0.002f) discard_fragment();
    return color;
}
