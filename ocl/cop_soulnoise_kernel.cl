// ============================================================================
// SOULNOISE v1.0 COPERNICUS OPENCL KERNEL (Seam-Free 3D UV & 2D Mode)
// ============================================================================
// Fixes 3D UV-seam misalignment in Copernicus:
// 1. Exact integer pixel indexing (CLK_FILTER_NEAREST) + coverage unpremult
//    + 3x3 nearest-valid-interior neighbor fallback for UV gutters.
// 2. Full 32-bit float (fp32) coordinate precision (no fp16 quantization).
// 3. Strictly forces is_2d = 0 when `pos` is bound in Auto or 3D modes.
// 4. Seam-safe filter_width (rejects UV seam jumps > threshold).
// 5. True tangent-space normal projection (dP/du, dP/dv -> T, B -> uv_grad)
//    so Output 3 (`normal`) is seamless across arbitrarily rotated UV islands.
// ============================================================================

#include "soulnoise_core.h"

__constant sampler_t sn_nearest_sampler =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

// Exact integer pixel read with coverage/alpha unpremultiplication
static inline int sn_read_pos_exact(
    __read_only image2d_t pos_img,
    int ix,
    int iy,
    int width,
    int height,
    float3* out_p
) {
    int cx = clamp(ix, 0, width - 1);
    int cy = clamp(iy, 0, height - 1);
    float4 p4 = read_imagef(pos_img, sn_nearest_sampler, (int2)(cx, cy));

    // Treat zero-alpha or near-zero background as empty UV gutter
    if (p4.w <= 1e-5f) {
        *out_p = (float3)(0.0f);
        return 0;
    }
    float3 p3 = (p4.w < 0.9999f) ? (p4.xyz / p4.w) : p4.xyz;
    if (dot(p3, p3) <= 1e-12f) {
        *out_p = (float3)(0.0f);
        return 0;
    }
    *out_p = p3;
    return 1;
}

// Nearest-valid-interior 3x3 fallback for rasterized UV seam gutters
static inline int sn_sample_pos_seam_safe(
    __read_only image2d_t pos_img,
    int ix,
    int iy,
    int width,
    int height,
    float3* out_p
) {
    if (sn_read_pos_exact(pos_img, ix, iy, width, height, out_p)) {
        return 1;
    }
    for (int r = 1; r <= 2; r++) {
        for (int dy = -r; dy <= r; dy++) {
            for (int dx = -r; dx <= r; dx++) {
                if (abs(dx) != r && abs(dy) != r) continue;
                float3 cand;
                if (sn_read_pos_exact(pos_img, ix + dx, iy + dy, width, height, &cand)) {
                    *out_p = cand;
                    return 1;
                }
            }
        }
    }
    *out_p = (float3)(0.0f);
    return 0;
}

// Seam-safe finite difference along one axis (rejects UV seam jumps)
static inline int sn_seam_safe_diff(
    __read_only image2d_t pos_img,
    int ix, int iy,
    int step_x, int step_y,
    int width, int height,
    float3 p_center,
    float seam_thresh,
    float3* out_dp
) {
    float3 p_fwd;
    int ok_fwd = sn_read_pos_exact(pos_img, ix + step_x, iy + step_y, width, height, &p_fwd);
    float3 d_fwd = p_fwd - p_center;
    if (ok_fwd && length(d_fwd) < seam_thresh) {
        float3 p_bwd;
        int ok_bwd = sn_read_pos_exact(pos_img, ix - step_x, iy - step_y, width, height, &p_bwd);
        float3 d_bwd = p_center - p_bwd;
        if (ok_bwd && length(d_bwd) < seam_thresh) {
            *out_dp = 0.5f * (p_fwd - p_bwd);
            return 1;
        }
        *out_dp = d_fwd;
        return 1;
    }
    float3 p_bwd;
    int ok_bwd = sn_read_pos_exact(pos_img, ix - step_x, iy - step_y, width, height, &p_bwd);
    float3 d_bwd = p_center - p_bwd;
    if (ok_bwd && length(d_bwd) < seam_thresh) {
        *out_dp = d_bwd;
        return 1;
    }
    *out_dp = (float3)(0.0f);
    return 0;
}

__kernel void cop_soulnoise_kernel(
    // Image Bindings (fp32 precision on coordinate layers)
    __read_only  image2d_t pos_img,     // Input 1: Optional 3D Position (fp32)
    __read_only  image2d_t warp_img,    // Input 2: Optional 3D Warp (fp32)
    __read_only  image2d_t mask_img,    // Input 3: Optional Scalar Mask
    __write_only image2d_t out_noise_img,  // Output 1: Mono noise
    __write_only image2d_t out_color_img,  // Output 2: RGBA color
    __write_only image2d_t out_normal_img, // Output 3: Tangent-space normal
    __write_only image2d_t out_grad_img,   // Output 4: Raw analytical gradient / curl
    __write_only image2d_t out_roughness_img, // Output 5: Mono roughness
    __write_only image2d_t out_metallic_img,  // Output 6: Mono metallic
    __write_only image2d_t out_height_img,    // Output 7: Mono height

    // Connection Flags
    int pos_bound,
    int warp_bound,
    int mask_bound,

    // Pattern & Fractal Parameters
    int   noise_type,
    uint  seed,
    float octaves,
    float lacunarity,
    float gain,
    float3 sub_offset,
    int   voronoi_mode,
    int   cell_metric,
    float minkowski_p,
    float jitter,
    float self_warp,
    float3 gabor_dir,
    float gabor_aniso,

    // Transform & Coordinate Space
    int   coord_space,   // 0: Auto, 1: 2D UV, 2: 3D Position, 3: 4D Torus Tileable
    float2 tile_period,
    float scale,
    float3 rel_scale,
    float3 offset,
    float3 rotate_deg,
    float ext_warp_amp,
    float anti_alias,

    // Animation
    float phase,
    float anim_speed,
    float sim_time,
    int   do_loop,
    float loop_period,

    // Maxon Post-Processing & Output
    float low_clip,
    float high_clip,
    float soft_clip,
    float brightness,
    float contrast,
    float gamma,
    int   invert,
    int   do_abs,
    float cycle_waves,
    int   range_mapping,
    float bump_amp,
    float4 color1,
    float4 color2,

    // PBR Map Remapping Parameters
    float color_saturation,
    float color_brightness,
    float roughness_min,
    float roughness_max,
    int   roughness_invert,
    float metallic_min,
    float metallic_max,
    int   metallic_invert,
    float height_scale,
    float height_bias,
    int   height_invert,
    int   flip_y,
    int   normal_encoded
) {
    int ix = get_global_id(0);
    int iy = get_global_id(1);
    int width  = get_image_width(out_noise_img);
    int height = get_image_height(out_noise_img);
    if (ix >= width || iy >= height) return;

    float2 uv = ((float2)(ix, iy) + 0.5f) / (float2)(width, height);

    // 1. Force is_2d = 0 whenever `pos` is connected in Auto or 3D modes
    int use_3d_pos = (pos_bound != 0) && (coord_space == 0 || coord_space == 2);
    int is_2d = (coord_space == 1) || (coord_space == 0 && pos_bound == 0);

    float3 P_sample = (float3)(uv.x, uv.y, 0.0f);
    int valid_pos = 1;
    if (use_3d_pos) {
        valid_pos = sn_sample_pos_seam_safe(pos_img, ix, iy, width, height, &P_sample);
    }

    // Exact integer pixel read on @warp (no bilinear bleeding against empty borders)
    if (warp_bound != 0 && ext_warp_amp != 0.0f) {
        float4 w4 = read_imagef(warp_img, sn_nearest_sampler, (int2)(ix, iy));
        P_sample += w4.xyz * ext_warp_amp;
    }

    // 2. Transform (Scale, Rel Scale, Offset, Rotation)
    float3 safe_rel = max(rel_scale, (float3)(0.001f));
    float3 freq_scale3 = scale / safe_rel;
    float3 P_trans = (P_sample + offset) * freq_scale3;
    if (dot(rotate_deg, rotate_deg) > 1e-6f) {
        P_trans = sn_rotate3D(P_trans, rotate_deg);
    }

    // 3. Seam-Safe Filter Width & Tangent Frame (dP/du, dP/dv)
    float fw = 0.0f;
    float3 T = (float3)(1.0f, 0.0f, 0.0f);
    float3 B = (float3)(0.0f, 1.0f, 0.0f);
    int has_tangent_frame = 0;

    if (use_3d_pos && valid_pos) {
        // Reject neighbor jumps across UV seams (threshold scales with local coordinate scale)
        float seam_thresh = max(length(P_sample) * 0.1f, 0.5f);
        float3 dPdu, dPdv;
        int ok_u = sn_seam_safe_diff(pos_img, ix, iy, 1, 0, width, height, P_sample, seam_thresh, &dPdu);
        int ok_v = sn_seam_safe_diff(pos_img, ix, iy, 0, 1, width, height, P_sample, seam_thresh, &dPdv);

        if (ok_u && ok_v && dot(dPdu, dPdu) > 1e-12f && dot(dPdv, dPdv) > 1e-12f) {
            float3 dPdu_s = dPdu * freq_scale3;
            float3 dPdv_s = dPdv * freq_scale3;
            fw = (anti_alias > 0.0f) ? (max(length(dPdu_s), length(dPdv_s)) * anti_alias) : 0.0f;

            // Orthonormalize UV tangent frame for seamless rotated-island normal maps
            float3 N_surf = normalize(cross(dPdu, dPdv));
            T = normalize(dPdu);
            B = normalize(dPdv - T * dot(dPdv, T));
            if (dot(cross(T, B), N_surf) < 0.0f) B = -B;
            has_tangent_frame = 1;
        } else {
            // Fallback uniform texel footprint at isolated border texels
            fw = (anti_alias > 0.0f) ? ((scale / (float)max(width, height)) * anti_alias) : 0.0f;
        }
    } else if (anti_alias > 0.0f) {
        fw = (max(freq_scale3.x / (float)width, freq_scale3.y / (float)height)) * anti_alias;
    }

    // 4. Time & Noise Evaluation (supports circular loop across all spaces including 4D Torus)
    float time_w = phase + sim_time * anim_speed;
    float4 ng = (float4)(0.0f);
    float ng_dw = 0.0f;
    int used_uv_space = 0;

    int use_tile2d = (coord_space == 3);
    float2 tp = max(tile_period, (float2)(1.0f));
    int2 tile_per = (int2)(clamp((int)round(tp.x * scale * 0.5f), 1, 256), clamp((int)round(tp.y * scale * 0.5f), 1, 256));
    float2 tile_uv = sn_fract2(uv + offset.xy * 0.1f);
    float r1 = (tp.x * scale) / SN_TAU;
    float r2 = (tp.y * scale) / SN_TAU;
    float a1 = tile_uv.x * SN_TAU;
    float a2 = tile_uv.y * SN_TAU;

    if (do_loop != 0 && loop_period > 0.001f) { // Circular Time Loop (including 4D Torus)
        float t0 = fmod(time_w, loop_period);
        if (t0 < 0.0f) t0 += loop_period;
        float t1 = t0 - loop_period;
        float blend = 0.5f - 0.5f * cos((t0 / loop_period) * SN_TAU);

        float dw0 = 0.0f, dw1 = 0.0f;
        int u0 = 0, u1 = 0;
        float4 p0 = use_tile2d
            ? (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + t0)
            : (float4)(P_trans, t0);
        float4 p1 = use_tile2d
            ? (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + t1)
            : (float4)(P_trans, t1);

        float4 ng0 = evaluate_soulnoise_ex(
            noise_type, p0, tile_uv, tile_per, use_tile2d,
            octaves, lacunarity, gain, sub_offset,
            cell_metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
            voronoi_mode, use_tile2d ? 0 : is_2d, seed, fw, &dw0, &u0
        );
        float4 ng1 = evaluate_soulnoise_ex(
            noise_type, p1, tile_uv, tile_per, use_tile2d,
            octaves, lacunarity, gain, sub_offset,
            cell_metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
            voronoi_mode, use_tile2d ? 0 : is_2d, seed, fw, &dw1, &u1
        );
        ng = mix(ng0, ng1, blend);
        ng_dw = mix(dw0, dw1, blend);
        used_uv_space = u0;
    } else if (use_tile2d) {
        float4 p_torus = (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + time_w);
        ng = evaluate_soulnoise_ex(
            noise_type, p_torus, tile_uv, tile_per, 1,
            octaves, lacunarity, gain, sub_offset,
            cell_metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
            voronoi_mode, 0, seed, fw, &ng_dw, &used_uv_space
        );
    } else {
        ng = evaluate_soulnoise(
            noise_type, (float4)(P_trans, time_w), octaves, lacunarity, gain, sub_offset,
            cell_metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
            voronoi_mode, is_2d, seed, fw
        );
    }

    float val = ng.x;
    float3 grad = ng.yzw;

    // Exact 4D torus Jacobian -> seamless 2D UV gradient (dN/du, dN/dv, 0)
    if (use_tile2d && !used_uv_space) {
        float du = (tp.x * scale) * (-sin(a1) * grad.x + cos(a1) * grad.y);
        float dv = (tp.y * scale) * (-sin(a2) * grad.z + cos(a2) * ng_dw);
        grad = (float3)(du, dv, 0.0f);
    }

    // 5. Maxon Post-Processing & Chain-Rule Derivative Propagation
    float d_post = 1.0f;

    if (do_abs != 0) {
        float s = val * 2.0f - 1.0f;
        d_post *= (s >= 0.0f) ? 2.0f : -2.0f;
        val = fabs(s);
    }
    if (cycle_waves > 0.0001f) {
        float arg = val * SN_TAU * cycle_waves;
        d_post *= (0.5f * SN_TAU * cycle_waves * sin(arg));
        val = 0.5f - 0.5f * cos(arg);
    }
    if (invert != 0) {
        val = 1.0f - val;
        d_post = -d_post;
    }

    float denom = max(high_clip - low_clip, 0.0001f);
    float inv_denom = 1.0f / denom;
    float clipped = (val - low_clip) * inv_denom;
    if (soft_clip > 0.001f) {
        float c01 = clamp(clipped, 0.0f, 1.0f);
        float sc = smoothstep(0.0f, 1.0f, c01);
        float d_sc = (clipped > 0.0f && clipped < 1.0f) ? (6.0f * c01 * (1.0f - c01)) : 0.0f;
        d_post *= mix(1.0f, d_sc, soft_clip) * inv_denom;
        val = mix(clipped, sc, soft_clip);
    } else {
        d_post *= inv_denom;
        val = clipped;
    }

    val = (val - 0.5f) * (1.0f + contrast) + 0.5f + brightness;
    d_post *= (1.0f + contrast);

    if (gamma != 1.0f) {
        if (val > 0.0f) {
            float inv_g = 1.0f / max(gamma, 0.01f);
            d_post *= inv_g * pow(val, inv_g - 1.0f);
            val = pow(val, inv_g);
        } else {
            d_post = 0.0f;
        }
    }

    if (range_mapping == 0) {
        if (val <= 0.0f || val >= 1.0f) d_post = 0.0f;
        val = clamp(val, 0.0f, 1.0f);
    } else if (range_mapping == 1) {
        float th = tanh((val - 0.5f) * 2.0f);
        d_post *= (1.0f - th * th);
        val = 0.5f + 0.5f * th;
    } else if (range_mapping == 3) {
        val = sn_fract(val);
    } else if (range_mapping == 4) {
        float f2 = sn_fract(val * 0.5f) * 2.0f - 1.0f;
        if (f2 < 0.0f) d_post = -d_post;
        val = fabs(f2);
    } else if (range_mapping == 5) {
        val = (val >= 0.5f) ? 1.0f : 0.0f;
        d_post = 0.0f;
    } else if (range_mapping == 6) {
        val = val * 2.0f - 1.0f;
        d_post *= 2.0f;
    }

    float mask_val = 1.0f;
    if (mask_bound != 0) {
        mask_val = read_imagef(mask_img, sn_nearest_sampler, (int2)(ix, iy)).x;
    }

    val *= mask_val;
    grad *= (d_post * mask_val);

    // 6. Tangent-Space Normal Map Projection (Seamless Across Rotated UV Islands)
    float n_gain = bump_amp * height_scale * (height_invert != 0 ? -1.0f : 1.0f);
    float2 uv_grad = has_tangent_frame ? (float2)(dot(grad, T), dot(grad, B)) : grad.xy;
    uv_grad *= n_gain;
    if (flip_y != 0) uv_grad.y = -uv_grad.y;
    float3 out_norm = normalize((float3)(-uv_grad.x, -uv_grad.y, 1.0f));
    float3 encoded_norm = (normal_encoded != 0) ? (out_norm * 0.5f + 0.5f) : out_norm;

    // 7. Compute Synchronized PBR Channels & Write All 7 Outputs
    float t01 = clamp(val, 0.0f, 1.0f);
    float4 c_mix = mix(color1, color2, t01);
    float luma = dot(c_mix.xyz, (float3)(0.2126f, 0.7152f, 0.0722f));
    c_mix.xyz = max(mix((float3)(luma), c_mix.xyz, max(color_saturation, 0.0f)) * max(color_brightness, 0.0f), (float3)(0.0f));

    float r01 = (roughness_invert != 0) ? (1.0f - t01) : t01;
    float rough_val = clamp(mix(roughness_min, roughness_max, r01), 0.0f, 1.0f);

    float m01 = (metallic_invert != 0) ? (1.0f - t01) : t01;
    float metal_val = clamp(mix(metallic_min, metallic_max, m01), 0.0f, 1.0f);

    float h0 = (height_invert != 0) ? (1.0f - val) : val;
    float hgt_val = h0 * height_scale + height_bias;

    write_imagef(out_noise_img,     (int2)(ix, iy), (float4)(val, val, val, 1.0f));
    write_imagef(out_color_img,     (int2)(ix, iy), c_mix);
    write_imagef(out_normal_img,    (int2)(ix, iy), (float4)(encoded_norm, 1.0f));
    write_imagef(out_grad_img,      (int2)(ix, iy), (float4)(grad, 1.0f));
    write_imagef(out_roughness_img, (int2)(ix, iy), (float4)(rough_val, rough_val, rough_val, 1.0f));
    write_imagef(out_metallic_img,  (int2)(ix, iy), (float4)(metal_val, metal_val, metal_val, 1.0f));
    write_imagef(out_height_img,    (int2)(ix, iy), (float4)(hgt_val, hgt_val, hgt_val, 1.0f));
}
