#ifndef __SOULNOISE_CORE_H__
#define __SOULNOISE_CORE_H__

// ============================================================================
// SOULNOISE v1.0 GPU MATH ENGINE (Copernicus OpenCL)
// ============================================================================
// 100% Bitwise PCG3D/PCG4D Hashing, Chain-Rule Analytical Derivatives,
// Smooth C^inf Orbital Worley 4D, Analytical Gabor & Sparse Convolution,
// Spectral Filter-Width Anti-Aliasing, and Full 35-Pattern Catalog.
// ============================================================================

#define SN_PI  3.14159265358979323846f
#define SN_TAU 6.28318530717958647692f
#define SN_INV_2POW32 (1.0f / 4294967296.0f)

// ----------------------------------------------------------------------------
// 1. BITWISE INTEGER PCG HASH FUNCTIONS (Zero Float Precision Drift)
// ----------------------------------------------------------------------------

// OpenCL-compliant fractional part (OpenCL fract() requires 2 arguments)
static inline float  sn_fract(float x)   { return x - floor(x); }
static inline float2 sn_fract2(float2 x) { return x - floor(x); }
static inline float3 sn_fract3(float3 x) { return x - floor(x); }
static inline float4 sn_fract4(float4 x) { return x - floor(x); }

// 2D Bitwise PCG Hash
static inline uint2 sn_pcg2d(uint2 v, uint seed) {
    v += (uint2)(
        seed * 747796405u + 2891336453u,
        seed * 1664525u   + 1013904223u
    );
    v = v * 1664525u + 1013904223u;
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= (v >> 16u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= (v >> 16u);
    return v;
}

// 3D Bitwise PCG Hash (Jarzynski & Olano)
static inline uint3 sn_pcg3d(uint3 v, uint seed) {
    v += (uint3)(
        seed * 747796405u  + 2891336453u,
        seed * 1664525u    + 1013904223u,
        seed * 2246822519u + 3266489917u
    );
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// 4D Bitwise PCG Hash (Jarzynski & Olano)
static inline uint4 sn_pcg4d(uint4 v, uint seed) {
    v += (uint4)(
        seed * 747796405u  + 2891336453u,
        seed * 1664525u    + 1013904223u,
        seed * 2246822519u + 3266489917u,
        seed * 668265263u  + 374761393u
    );
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= (v >> 16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

// Seeded Float Hash Interfaces
// 2D -> 2D in [-1.0, 1.0]
static inline float2 sn_hash22_seed(float2 p, uint seed) {
    uint2 h = sn_pcg2d(as_uint2(convert_int2(floor(p))), seed);
    return convert_float2(h) * SN_INV_2POW32 * 2.0f - 1.0f;
}

// 2D -> 1D in [0.0, 1.0]
static inline float sn_hash21_seed(float2 p, uint seed) {
    uint2 h = sn_pcg2d(as_uint2(convert_int2(floor(p))), seed);
    return (float)h.x * SN_INV_2POW32;
}

// 3D -> 3D in [-1.0, 1.0]
static inline float3 sn_hash33_seed(float3 p, uint seed) {
    uint3 h = sn_pcg3d(as_uint3(convert_int3(floor(p))), seed);
    return convert_float3(h) * SN_INV_2POW32 * 2.0f - 1.0f;
}

// 3D -> 1D in [0.0, 1.0]
static inline float sn_hash31_seed(float3 p, uint seed) {
    uint3 h = sn_pcg3d(as_uint3(convert_int3(floor(p))), seed);
    return (float)h.x * SN_INV_2POW32;
}

// 4D -> 4D in [-1.0, 1.0]
static inline float4 sn_hash44_seed(float4 p, uint seed) {
    uint4 h = sn_pcg4d(as_uint4(convert_int4(floor(p))), seed);
    return convert_float4(h) * SN_INV_2POW32 * 2.0f - 1.0f;
}

// 4D -> 1D in [0.0, 1.0]
static inline float sn_hash41_seed(float4 p, uint seed) {
    uint4 h = sn_pcg4d(as_uint4(convert_int4(floor(p))), seed);
    return (float)h.x * SN_INV_2POW32;
}

// Unseeded Compatibility Wrappers
static inline float2 sn_hash22(float2 p) { return sn_hash22_seed(p, 0u); }
static inline float  sn_hash21(float2 p) { return sn_hash21_seed(p, 0u); }
static inline float3 sn_hash33(float3 p) { return sn_hash33_seed(p, 0u); }
static inline float  sn_hash31(float3 p) { return sn_hash31_seed(p, 0u); }
static inline float4 sn_hash44(float4 p) { return sn_hash44_seed(p, 0u); }
static inline float  sn_hash41(float4 p) { return sn_hash41_seed(p, 0u); }

// ----------------------------------------------------------------------------
// 2. MATH HELPERS & INTERPOLATION
// ----------------------------------------------------------------------------

// 2D Quintic smooth interpolation polynomial: 6t^5 - 15t^4 + 10t^3
static inline float2 sn_quintic2(float2 t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
static inline float2 sn_quintic2_deriv(float2 t) {
    return 30.0f * t * t * (t * (t - 2.0f) + 1.0f);
}

// 4D Quintic smooth interpolation polynomial: 6t^5 - 15t^4 + 10t^3
static inline float4 sn_quintic(float4 t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// Analytical first derivative of quintic: 30t^4 - 60t^3 + 30t^2
static inline float4 sn_quintic_deriv(float4 t) {
    return 30.0f * t * t * (t * (t - 2.0f) + 1.0f);
}

// Smooth Minimum (polynomial smin) for organic cellular blending
static inline float sn_smin(float a, float b, float k) {
    float h = clamp(0.5f + 0.5f * (b - a) / max(k, 0.0001f), 0.0f, 1.0f);
    return mix(b, a, h) - k * h * (1.0f - h);
}

// Smooth Minimum with Exact Analytical Gradient
// Note: d/dh(mix(b, a, h) - k*h*(1-h)) == 0 on (0,1), so dh terms vanish.
static inline float sn_smin_grad(float a, float b, float k, float3 grad_a, float3 grad_b, float3* out_grad) {
    float h = clamp(0.5f + 0.5f * (b - a) / max(k, 0.0001f), 0.0f, 1.0f);
    *out_grad = mix(grad_b, grad_a, h);
    return mix(b, a, h) - k * h * (1.0f - h);
}

// 3D Euler XYZ Rotation
static inline float3 sn_rotate3D(float3 p, float3 rot_deg) {
    float3 rad = rot_deg * (SN_PI / 180.0f);
    float cx = cos(rad.x), sx = sin(rad.x);
    float cy = cos(rad.y), sy = sin(rad.y);
    float cz = cos(rad.z), sz = sin(rad.z);

    float3 r = p;
    r = (float3)(r.x, r.y * cx - r.z * sx, r.y * sx + r.z * cx);
    r = (float3)(r.x * cy + r.z * sy, r.y, -r.x * sy + r.z * cy);
    r = (float3)(r.x * cz - r.y * sz, r.x * sz + r.y * cz, r.z);
    return r;
}

// ----------------------------------------------------------------------------
// 3. CORE BASIS FUNCTIONS (With Analytical Derivatives)
// ----------------------------------------------------------------------------

// 4D Value Noise Basis in [-1.0, 1.0]
static float sn_value4D(float4 p, uint seed) {
    int4 pi = convert_int4(floor(p));
    float4 pf = p - convert_float4(pi);
    float4 u = sn_quintic(pf);

    float res = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int4 ci = (int4)(i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1);
        uint4 h = sn_pcg4d(as_uint4(pi + ci), seed);
        float v = ((float)h.x * SN_INV_2POW32) * 2.0f - 1.0f;

        float wx = ci.x ? u.x : (1.0f - u.x);
        float wy = ci.y ? u.y : (1.0f - u.y);
        float wz = ci.z ? u.z : (1.0f - u.z);
        float ww = ci.w ? u.w : (1.0f - u.w);
        res += v * wx * wy * wz * ww;
    }
    return res;
}

// 4D Perlin Gradient Noise with Analytical Derivatives
// Returns float4(noise_value, dN/dx, dN/dy, dN/dz)
static float4 sn_perlin4D_grad(float4 p, uint seed) {
    int4 pi = convert_int4(floor(p));
    float4 pf = p - convert_float4(pi);
    float4 u  = sn_quintic(pf);
    float4 du = sn_quintic_deriv(pf);

    float val = 0.0f;
    float3 grad = (float3)(0.0f);

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int4 ci = (int4)(i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1);
        uint4 h = sn_pcg4d(as_uint4(pi + ci), seed);
        float4 g = convert_float4(h) * SN_INV_2POW32 * 2.0f - 1.0f;
        float4 d = pf - convert_float4(ci);
        float dot_gd = dot(g, d);

        float wx = ci.x ? u.x : (1.0f - u.x);
        float wy = ci.y ? u.y : (1.0f - u.y);
        float wz = ci.z ? u.z : (1.0f - u.z);
        float ww = ci.w ? u.w : (1.0f - u.w);

        float dwx = ci.x ? du.x : -du.x;
        float dwy = ci.y ? du.y : -du.y;
        float dwz = ci.z ? du.z : -du.z;

        val += dot_gd * wx * wy * wz * ww;

        grad.x += (g.x * wx + dot_gd * dwx) * wy * wz * ww;
        grad.y += (g.y * wy + dot_gd * dwy) * wx * wz * ww;
        grad.z += (g.z * wz + dot_gd * dwz) * wx * wy * ww;
    }
    float scaled = val * 1.5f;
    float3 out_grad = (fabs(scaled) > 1.0f) ? (float3)(0.0f) : (grad * 1.5f);
    return (float4)(clamp(scaled, -1.0f, 1.0f), out_grad);
}

// Scalar 4D Perlin Gradient Noise (without analytical derivatives)
static inline float sn_perlin4D_val(float4 p, uint seed) {
    int4 pi = convert_int4(floor(p));
    float4 pf = p - convert_float4(pi);
    float4 u  = sn_quintic(pf);

    float val = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int4 ci = (int4)(i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1);
        uint4 h = sn_pcg4d(as_uint4(pi + ci), seed);
        float4 g = convert_float4(h) * SN_INV_2POW32 * 2.0f - 1.0f;
        float4 d = pf - convert_float4(ci);
        float dot_gd = dot(g, d);

        float wx = ci.x ? u.x : (1.0f - u.x);
        float wy = ci.y ? u.y : (1.0f - u.y);
        float wz = ci.z ? u.z : (1.0f - u.z);
        float ww = ci.w ? u.w : (1.0f - u.w);

        val += dot_gd * wx * wy * wz * ww;
    }
    return clamp(val * 1.5f, -1.0f, 1.0f);
}

static inline float sn_perlin4D(float4 p, uint seed) {
    return sn_perlin4D_val(p, seed);
}

// 3D Vector Gradient Field (for Domain Warping & Curl)
static inline float3 sn_perlin4D_vec3(float4 p, uint seed) {
    return (float3)(
        sn_perlin4D_val(p, seed),
        sn_perlin4D_val(p + (float4)(31.416f, 47.853f, 12.793f, 5.1f), seed),
        sn_perlin4D_val(p + (float4)(93.152f, 15.731f, 68.421f, 13.7f), seed)
    );
}

// Worley Result Structure with Analytical Gradients for F1 and F2
typedef struct {
    float  f1;
    float  f2;
    float  f3;
    float  id;
    float3 grad_f1;
    float3 grad_f2;
} sn_worley_res;

// 2D Cellular / Worley Basis with Smooth C^inf Orbital Time & Analytical Gradients
static sn_worley_res sn_worley2D_ex(float2 p, float time_w, int metric, float jitter, float minkowski_p, uint seed) {
    int2 pi = convert_int2(floor(p));
    float2 pf = p - convert_float2(pi);

    float f1 = 1e10f, f2 = 1e10f, f3 = 1e10f;
    float best_id = 0.0f;
    float3 g1 = (float3)(0.0f);
    float3 g2 = (float3)(0.0f);

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int2 offset_i = (int2)(x, y);
            int2 cell_i = pi + offset_i;

            uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, 0, 0)), seed);
            float4 h0 = convert_float4(hu) * SN_INV_2POW32;

            // Smooth C^inf harmonic orbital trajectory along time_w (no integer-boundary pops)
            float2 rnd = 0.5f + 0.45f * sin(h0.xy * SN_TAU + time_w * (0.5f + h0.zw * 0.5f));
            float2 feat = convert_float2(offset_i) + mix((float2)(0.5f), rnd, jitter);

            // Displacement vector from feature point to sample point: d = pf - feat
            float2 d = pf - feat;
            float2 ad = fabs(d);
            float2 sgn = (float2)(d.x >= 0.0f ? 1.0f : -1.0f, d.y >= 0.0f ? 1.0f : -1.0f);

            float dist = 0.0f;
            float2 grad2 = (float2)(0.0f);

            if (metric == 0) { // Euclidean L2
                dist = length(d);
                grad2 = d / max(dist, 1e-5f);
            } else if (metric == 1) { // Euclidean Squared
                dist = dot(d, d);
                grad2 = 2.0f * d;
            } else if (metric == 2) { // Manhattan L1
                dist = ad.x + ad.y;
                grad2 = sgn;
            } else if (metric == 3) { // Chebyshev
                if (ad.x >= ad.y) {
                    dist = ad.x;
                    grad2 = (float2)(sgn.x, 0.0f);
                } else {
                    dist = ad.y;
                    grad2 = (float2)(0.0f, sgn.y);
                }
            } else { // Minkowski Lp
                float mp = max(minkowski_p, 0.1f);
                dist = pow(max(pow(max(ad.x, 1e-6f), mp) + pow(max(ad.y, 1e-6f), mp), 1e-6f), 1.0f / mp);
                float inv_d = 1.0f / max(dist, 1e-5f);
                grad2 = (float2)(
                    pow(max(ad.x * inv_d, 1e-5f), mp - 1.0f) * sgn.x,
                    pow(max(ad.y * inv_d, 1e-5f), mp - 1.0f) * sgn.y
                );
            }

            float3 grad3 = (float3)(grad2.x, grad2.y, 0.0f);

            if (dist < f1) {
                f3 = f2;
                f2 = f1;
                g2 = g1;
                f1 = dist;
                g1 = grad3;
                best_id = h0.w;
            } else if (dist < f2) {
                f3 = f2;
                f2 = dist;
                g2 = grad3;
            } else if (dist < f3) {
                f3 = dist;
            }
        }
    }

    sn_worley_res res;
    res.f1 = f1;
    res.f2 = f2;
    res.f3 = f3;
    res.id = best_id;
    res.grad_f1 = g1;
    res.grad_f2 = g2;
    return res;
}

// 4D Cellular / Worley Basis (3D space + Smooth C^inf Orbital Time W) with Analytical Gradients
static sn_worley_res sn_worley4D_ex(float4 p, int metric, float jitter, float minkowski_p, uint seed) {
    int3 pi = convert_int3(floor(p.xyz));
    float3 pf = p.xyz - convert_float3(pi);

    float f1 = 1e10f, f2 = 1e10f, f3 = 1e10f;
    float best_id = 0.0f;
    float3 g1 = (float3)(0.0f);
    float3 g2 = (float3)(0.0f);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 offset_i = (int3)(x, y, z);
                int3 cell_i = pi + offset_i;

                uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, cell_i.z, 0)), seed);
                float4 h0 = convert_float4(hu) * SN_INV_2POW32;

                // Smooth C^inf harmonic orbital trajectory along p.w
                float3 rnd = 0.5f + 0.45f * sin(h0.xyz * SN_TAU + p.w * (0.5f + h0.wzx * 0.5f));
                float3 feat = convert_float3(offset_i) + mix((float3)(0.5f), rnd, jitter);

                // Displacement vector from feature point to sample point: d = pf - feat
                float3 d = pf - feat;
                float3 ad = fabs(d);
                float3 sgn = (float3)(
                    d.x >= 0.0f ? 1.0f : -1.0f,
                    d.y >= 0.0f ? 1.0f : -1.0f,
                    d.z >= 0.0f ? 1.0f : -1.0f
                );

                float dist = 0.0f;
                float3 grad3 = (float3)(0.0f);

                if (metric == 0) { // Euclidean L2
                    dist = length(d);
                    grad3 = d / max(dist, 1e-5f);
                } else if (metric == 1) { // Euclidean Squared
                    dist = dot(d, d);
                    grad3 = 2.0f * d;
                } else if (metric == 2) { // Manhattan L1
                    dist = ad.x + ad.y + ad.z;
                    grad3 = sgn;
                } else if (metric == 3) { // Chebyshev
                    if (ad.x >= ad.y && ad.x >= ad.z) {
                        dist = ad.x;
                        grad3 = (float3)(sgn.x, 0.0f, 0.0f);
                    } else if (ad.y >= ad.z) {
                        dist = ad.y;
                        grad3 = (float3)(0.0f, sgn.y, 0.0f);
                    } else {
                        dist = ad.z;
                        grad3 = (float3)(0.0f, 0.0f, sgn.z);
                    }
                } else { // Minkowski Lp
                    float mp = max(minkowski_p, 0.1f);
                    dist = pow(max(pow(max(ad.x, 1e-6f), mp) + pow(max(ad.y, 1e-6f), mp) + pow(max(ad.z, 1e-6f), mp), 1e-6f), 1.0f / mp);
                    float inv_d = 1.0f / max(dist, 1e-5f);
                    grad3 = (float3)(
                        pow(max(ad.x * inv_d, 1e-5f), mp - 1.0f) * sgn.x,
                        pow(max(ad.y * inv_d, 1e-5f), mp - 1.0f) * sgn.y,
                        pow(max(ad.z * inv_d, 1e-5f), mp - 1.0f) * sgn.z
                    );
                }

                if (dist < f1) {
                    f3 = f2;
                    f2 = f1;
                    g2 = g1;
                    f1 = dist;
                    g1 = grad3;
                    best_id = h0.w;
                } else if (dist < f2) {
                    f3 = f2;
                    f2 = dist;
                    g2 = grad3;
                } else if (dist < f3) {
                    f3 = dist;
                }
            }
        }
    }

    sn_worley_res res;
    res.f1 = f1;
    res.f2 = f2;
    res.f3 = f3;
    res.id = best_id;
    res.grad_f1 = g1;
    res.grad_f2 = g2;
    return res;
}

// Compatibility float4 wrappers for Worley
static inline float4 sn_worley2D(float2 p, float time_w, int metric, float jitter, float minkowski_p) {
    sn_worley_res r = sn_worley2D_ex(p, time_w, metric, jitter, minkowski_p, 0u);
    return (float4)(r.f1, r.f2, r.f3, r.id);
}
static inline float4 sn_worley4D(float4 p, int metric, float jitter, float minkowski_p) {
    sn_worley_res r = sn_worley4D_ex(p, metric, jitter, minkowski_p, 0u);
    return (float4)(r.f1, r.f2, r.f3, r.id);
}

// Sparse Convolution Basis with Analytical Gradient
// Returns float4(val, dN/dx, dN/dy, dN/dz)
static float4 sn_sparse_conv4D_grad(float4 p, int is_2d, uint seed) {
    int3 pi = convert_int3(floor(p.xyz));
    float3 pf = p.xyz - convert_float3(pi);

    float sum = 0.0f;
    float w_sum = 0.0f;
    float3 grad_sum = (float3)(0.0f);
    float3 grad_w = (float3)(0.0f);

    int z_min = is_2d ? 0 : -1;
    int z_max = is_2d ? 0 : 1;

    for (int z = z_min; z <= z_max; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 offset_i = (int3)(x, y, z);
                int3 cell_i = pi + offset_i;

                uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, cell_i.z, 0)), seed);
                float4 h0 = convert_float4(hu) * SN_INV_2POW32;

                // Smooth C^inf time-varying impulse offset & amplitude
                float3 pos = convert_float3(offset_i) + (0.5f + 0.45f * sin(h0.xyz * SN_TAU + p.w * (0.5f + h0.wzx * 0.5f)));
                if (is_2d) pos.z = 0.0f;

                float amp = h0.w * 2.0f - 1.0f;
                float3 d = pf - pos;
                if (is_2d) d.z = 0.0f;

                float r2 = dot(d, d);
                if (r2 < 1.0f) {
                    float one_minus_r2 = 1.0f - r2;
                    float filter = one_minus_r2 * one_minus_r2 * one_minus_r2;
                    float3 d_filter = (-6.0f * one_minus_r2 * one_minus_r2) * d;

                    sum += amp * filter;
                    grad_sum += amp * d_filter;
                    w_sum += filter;
                    grad_w += d_filter;
                }
            }
        }
    }

    if (w_sum > 0.0001f) {
        float val = (sum / w_sum) * 0.5f + 0.5f;
        float3 grad = 0.5f * (w_sum * grad_sum - sum * grad_w) / (w_sum * w_sum);
        return (float4)(val, grad);
    }
    return (float4)(0.5f, 0.0f, 0.0f, 0.0f);
}

// Procedural Gabor / Phasor Kernel with Analytical Product-Rule Gradient
// Returns float4(val, dN/dx, dN/dy, dN/dz)
static float4 sn_gabor_grad(float3 p, float3 dir, float freq, float aniso, float time_w, int is_2d, uint seed) {
    int3 pi = convert_int3(floor(p));
    float3 pf = p - convert_float3(pi);

    float sum = 0.0f;
    float total_w = 0.0f;
    float3 grad_sum = (float3)(0.0f);
    float3 grad_w = (float3)(0.0f);

    float3 udir = dir;
    if (is_2d) udir.z = 0.0f;
    float dir_len = length(udir);
    udir = (dir_len > 1e-5f) ? (udir / dir_len) : (float3)(1.0f, 0.0f, 0.0f);

    int z_min = is_2d ? 0 : -1;
    int z_max = is_2d ? 0 : 1;

    float k_gauss = -SN_PI * aniso;
    float k_wave  = SN_TAU * freq;

    for (int z = z_min; z <= z_max; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int3 offset_i = (int3)(x, y, z);
                int3 cell_i = pi + offset_i;

                uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, cell_i.z, 0)), seed);
                float4 h = convert_float4(hu) * SN_INV_2POW32;

                float3 d = pf - (convert_float3(offset_i) + h.xyz);
                if (is_2d) d.z = 0.0f;

                float r2 = dot(d, d);
                if (r2 < 1.0f) {
                    float gaussian = exp(k_gauss * r2);
                    float theta = k_wave * dot(d, udir) + h.w * SN_TAU + time_w;
                    float wave = cos(theta);
                    float swave = sin(theta);

                    // d(gaussian)/dp = 2 * k_gauss * gaussian * d
                    float3 dg = (2.0f * k_gauss * gaussian) * d;
                    // d(wave)/dp = -sin(theta) * k_wave * udir
                    float3 dw = (-k_wave * swave) * udir;

                    sum += gaussian * wave;
                    grad_sum += dg * wave + gaussian * dw;
                    total_w += gaussian;
                    grad_w += dg;
                }
            }
        }
    }

    if (total_w > 0.0001f) {
        float val = (sum / total_w) * 0.5f + 0.5f;
        float3 grad = 0.5f * (total_w * grad_sum - sum * grad_w) / (total_w * total_w);
        return (float4)(val, grad);
    }
    return (float4)(0.5f, 0.0f, 0.0f, 0.0f);
}

// Divergence-Free Curl Noise from 3D Potential Vector Field
static float4 sn_curl_noise3D(float4 p, uint seed) {
    float4 px = sn_perlin4D_grad(p, seed);
    float4 py = sn_perlin4D_grad(p + (float4)(31.41f, 47.85f, 12.79f, 0.0f), seed);
    float4 pz = sn_perlin4D_grad(p + (float4)(93.15f, 15.73f, 68.42f, 0.0f), seed);

    // Analytical curl: [d(pz)/dy - d(py)/dz, d(px)/dz - d(pz)/dx, d(py)/dx - d(px)/dy]
    float3 curl = (float3)(
        pz.z - py.w,
        px.w - pz.y,
        py.y - px.z
    );
    float mag = length(curl);
    return (float4)(clamp(mag * 0.5f, 0.0f, 1.0f), curl);
}

// Divergence-Free Curl Noise from 2D Potential Scalar Field
static float4 sn_curl_noise2D(float4 p, uint seed) {
    float4 px = sn_perlin4D_grad(p, seed);
    float3 curl = (float3)(px.z, -px.y, 0.0f);
    float mag = length(curl.xy);
    return (float4)(clamp(mag * 0.7071f, 0.0f, 1.0f), curl);
}

// ----------------------------------------------------------------------------
// 4. MASTER NOISE EVALUATOR (All 35 Distinct Algorithms + Analytical Gradients)
// ----------------------------------------------------------------------------

static __attribute__((overloadable)) float4 evaluate_soulnoise(
    int type,
    float4 p,
    float octaves_f,
    float lacunarity,
    float gain,
    float3 sub_offset,
    int metric,
    float jitter,
    float minkowski_p,
    float self_warp,
    float3 gabor_dir,
    float gabor_aniso,
    int voronoi_mode,
    int is_2d,
    uint seed,
    float filter_width
) {
    // Pre-Domain Self-Warp
    if (self_warp > 0.0001f) {
        float3 wv = sn_perlin4D_vec3(p * 0.5f, seed);
        if (is_2d) {
            p.xy += wv.xy * self_warp;
        } else {
            p.xyz += wv * self_warp;
        }
    }

    int max_oct = clamp((int)ceil(octaves_f), 1, 16);
    float last_oct_weight = sn_fract(octaves_f);
    if (last_oct_weight < 0.0001f) last_oct_weight = 1.0f;

    // --- CATEGORY A: LATTICE & VALUE NOISES (Single-Octave) ---
    if (type == 0) { // 00: Standard Perlin
        float4 ng = sn_perlin4D_grad(p, seed);
        if (is_2d) ng.w = 0.0f;
        return (float4)(ng.x * 0.5f + 0.5f, ng.yzw * 0.5f);
    }
    if (type == 1) { // 01: Box Noise (With Smooth Micro-Bevel Edge Gradient)
        float v = is_2d ? sn_hash21_seed(p.xy, seed) : sn_hash41_seed(p, seed);
        float bw = clamp(max(filter_width, 0.02f), 0.005f, 0.25f);
        float3 grad = (float3)(0.0f);
        if (is_2d) {
            float2 pf = sn_fract2(p.xy);
            float dx = min(pf.x, 1.0f - pf.x);
            float dy = min(pf.y, 1.0f - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(bw, 0.0f, edge) * 0.5f;
            float v_out = mix(v, 0.0f, bevel);
            if (edge > 0.0f && edge < bw) {
                float t = (bw - edge) / bw;
                float d_bevel = -(6.0f * t * (1.0f - t)) / bw * 0.5f;
                float d_v = -v * d_bevel;
                if (dx <= dy) grad.x = d_v * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else          grad.y = d_v * ((pf.y < 0.5f) ? 1.0f : -1.0f);
            }
            return (float4)(v_out, grad);
        } else {
            float3 pf = sn_fract3(p.xyz);
            float dx = min(pf.x, 1.0f - pf.x);
            float dy = min(pf.y, 1.0f - pf.y);
            float dz = min(pf.z, 1.0f - pf.z);
            float edge = min(dx, min(dy, dz));
            float bevel = smoothstep(bw, 0.0f, edge) * 0.5f;
            float v_out = mix(v, 0.0f, bevel);
            if (edge > 0.0f && edge < bw) {
                float t = (bw - edge) / bw;
                float d_bevel = -(6.0f * t * (1.0f - t)) / bw * 0.5f;
                float d_v = -v * d_bevel;
                if (dx <= dy && dx <= dz)      grad.x = d_v * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else if (dy <= dz)             grad.y = d_v * ((pf.y < 0.5f) ? 1.0f : -1.0f);
                else                           grad.z = d_v * ((pf.z < 0.5f) ? 1.0f : -1.0f);
            }
            return (float4)(v_out, grad);
        }
    }
    if (type == 2) { // 02: Mod Noise (Quantized with Beveled Cell Edges in 2D & 3D)
        float raw = is_2d ? sn_hash21_seed(p.xy, seed) : sn_hash41_seed(p, seed);
        float v_base = floor(raw * 8.0f) / 8.0f;
        float3 grad = (float3)(0.0f);
        if (is_2d) {
            float2 pf = sn_fract2(p.xy);
            float dx = min(pf.x, 1.0f - pf.x);
            float dy = min(pf.y, 1.0f - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(0.08f, 0.0f, edge) * 0.5f;
            float v = mix(v_base, 0.0f, bevel);
            if (edge > 0.0f && edge < 0.08f) {
                float t = (0.08f - edge) / 0.08f;
                float d_bevel_d_edge = -(6.0f * t * (1.0f - t)) / 0.08f * 0.5f;
                float d_v_d_edge = -v_base * d_bevel_d_edge;
                if (dx <= dy) grad.x = d_v_d_edge * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else          grad.y = d_v_d_edge * ((pf.y < 0.5f) ? 1.0f : -1.0f);
            }
            return (float4)(v, grad);
        } else {
            float3 pf = sn_fract3(p.xyz);
            float dx = min(pf.x, 1.0f - pf.x);
            float dy = min(pf.y, 1.0f - pf.y);
            float dz = min(pf.z, 1.0f - pf.z);
            float edge = min(dx, min(dy, dz));
            float bevel = smoothstep(0.08f, 0.0f, edge) * 0.5f;
            float v = mix(v_base, 0.0f, bevel);
            if (edge > 0.0f && edge < 0.08f) {
                float t = (0.08f - edge) / 0.08f;
                float d_bevel_d_edge = -(6.0f * t * (1.0f - t)) / 0.08f * 0.5f;
                float d_v_d_edge = -v_base * d_bevel_d_edge;
                if (dx <= dy && dx <= dz) grad.x = d_v_d_edge * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else if (dy <= dz)        grad.y = d_v_d_edge * ((pf.y < 0.5f) ? 1.0f : -1.0f);
                else                      grad.z = d_v_d_edge * ((pf.z < 0.5f) ? 1.0f : -1.0f);
            }
            return (float4)(v, grad);
        }
    }
    if (type == 3) { // 03: Cell Noise (Flat Cellular ID)
        sn_worley_res w = is_2d ? sn_worley2D_ex(p.xy, p.w, metric, jitter, minkowski_p, seed)
                                : sn_worley4D_ex(p, metric, jitter, minkowski_p, seed);
        return (float4)(w.id, 0.0f, 0.0f, 0.0f);
    }
    if (type == 4) { // 04: VL Noise (Variable Lacunarity)
        float3 d = sn_perlin4D_vec3(p + (float4)(4.2f, 1.3f, 8.7f, 0.0f), seed);
        float4 ng = sn_perlin4D_grad(p + (float4)(is_2d ? (float3)(d.xy, 0.0f) : d, 0.0f), seed);
        if (is_2d) ng.w = 0.0f;
        return (float4)(ng.x * 0.5f + 0.5f, ng.yzw * 0.5f);
    }

    // --- CATEGORY D: VORONOI & CELLULAR SUITE (Single Octave 24-27) ---
    if (type >= 24 && type <= 27) {
        sn_worley_res w = is_2d ? sn_worley2D_ex(p.xy, p.w, metric, jitter, minkowski_p, seed)
                                : sn_worley4D_ex(p, metric, jitter, minkowski_p, seed);
        float v = 0.0f;
        float3 grad = (float3)(0.0f);

        if (type == 24) { // 24: Voronoi 1
            if (voronoi_mode == 0) {
                v = w.f1;
                grad = w.grad_f1;
            } else if (voronoi_mode == 1) {
                v = w.f2;
                grad = w.grad_f2;
            } else if (voronoi_mode == 2) {
                v = w.f2 - w.f1;
                grad = w.grad_f2 - w.grad_f1;
            } else if (voronoi_mode == 3) {
                v = w.f1 + w.f2;
                grad = w.grad_f1 + w.grad_f2;
            } else if (voronoi_mode == 4) {
                v = sn_smin_grad(w.f1, w.f2, 0.2f, w.grad_f1, w.grad_f2, &grad);
            } else if (voronoi_mode == 5) {
                v = w.id;
                grad = (float3)(0.0f);
            } else {
                v = w.f1;
                grad = w.grad_f1;
            }
        } else if (type == 25) { // 25: Voronoi 2 (F2)
            v = w.f2;
            grad = w.grad_f2;
        } else if (type == 26) { // 26: Voronoi 3 (F2 - F1)
            v = w.f2 - w.f1;
            grad = w.grad_f2 - w.grad_f1;
        } else { // 27: Cell Voronoi (Beveled ID)
            float diff = w.f2 - w.f1;
            float edge = smoothstep(0.0f, 0.15f, diff);
            v = w.id * edge;
            if (diff > 0.0f && diff < 0.15f) {
                float t = diff / 0.15f;
                float d_edge = (6.0f * t * (1.0f - t)) / 0.15f;
                grad = (w.id * d_edge) * (w.grad_f2 - w.grad_f1);
            }
        }
        if (is_2d) grad.z = 0.0f;
        return (float4)(clamp(v, 0.0f, 1.0f), grad);
    }

    // --- CATEGORY F: TECH-ART EXTENSIONS (33, 34) ---
    if (type == 33) { // 33: Gabor / Phasor Anisotropic
        float4 g = sn_gabor_grad(p.xyz * 2.0f, gabor_dir, 2.0f, max(gabor_aniso, 0.1f), p.w, is_2d, seed);
        if (is_2d) g.w = 0.0f;
        return (float4)(g.x, g.yzw * 2.0f);
    }
    if (type == 34) { // 34: Divergence-Free Curl Noise
        return is_2d ? sn_curl_noise2D(p, seed) : sn_curl_noise3D(p, seed);
    }

    // --- MULTI-OCTAVE CASCADES (Types 5..23, 28..32) ---
    float sum = 0.0f;
    float amp = 0.5f;
    float max_amp = 0.0f;
    float3 total_grad = (float3)(0.0f);
    float4 cur_p = p;
    float weight = 1.0f;
    float freq_scale = 1.0f;

    for (int i = 0; i < 16; i++) {
        if (i >= max_oct) break;

        // Spectral Filter-Width Anti-Aliasing
        float aa_weight = 1.0f;
        if (filter_width > 0.0f) {
            aa_weight = smoothstep(0.5f, 0.125f, filter_width * freq_scale);
            if (aa_weight <= 0.0001f) break;
        }

        float oct_mult = (i == max_oct - 1) ? last_oct_weight : 1.0f;
        float cur_amp = amp * oct_mult * aa_weight;

        // Pattern-specific inter-octave coordinate modulation
        if (type == 22 && i > 0) { // 22: Zada (Isotropic 2D/3D Coordinate swirl)
            float angle = sum * SN_PI;
            float ca = cos(angle), sa = sin(angle);
            cur_p.xy = (float2)(cur_p.x * ca - cur_p.y * sa, cur_p.x * sa + cur_p.y * ca);
            if (!is_2d) {
                float ca2 = cos(angle * 0.75f), sa2 = sin(angle * 0.75f);
                cur_p.yz = (float2)(cur_p.y * ca2 - cur_p.z * sa2, cur_p.y * sa2 + cur_p.z * ca2);
            }
        }
        if (type == 13 || type == 9) { // 13: Luka / 09: Displaced Turbulence
            float3 lw = sn_perlin4D_vec3(cur_p * 0.65f + (float4)(13.1f), seed);
            if (is_2d) {
                cur_p.xy += lw.xy * 0.45f;
            } else {
                cur_p.xyz += lw * 0.45f;
            }
        }
        if (type == 7) { // 07: Wavy Turbulence
            if (is_2d) {
                cur_p.xy += sin(cur_p.yx * SN_PI) * 0.25f;
            } else {
                cur_p.xyz += sin(cur_p.yzx * SN_PI) * 0.25f;
            }
        }
        float4 eval_p = cur_p;
        if (type == 30) { // 30: Fire (Upward advection & pinch without compounding cur_p.y)
            eval_p.y -= cur_p.w * 1.5f;
            eval_p.x += sin(eval_p.y * 2.0f) * 0.15f;
            if (!is_2d) eval_p.z += cos(eval_p.y * 2.0f) * 0.15f;
        }

        float4 ng = sn_perlin4D_grad(eval_p, seed);
        if (is_2d) ng.w = 0.0f;

        float n = ng.x;
        float sig = 0.0f;
        float3 d_sig = (float3)(0.0f);

        if (type == 5) { // 05: FBM
            sig = n * 0.5f + 0.5f;
            d_sig = 0.5f * ng.yzw;
        } else if (type == 6 || type == 7 || type == 9 || type == 15 || type == 30) { // 06,07,09,15,30: Turbulence / Dents / Fire
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            sig = fabs(n);
            d_sig = sgn * ng.yzw;
        } else if (type == 8) { // 08: Blistered Turbulence
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            float b = 1.0f - fabs(n);
            float inner = b * b - 0.75f;
            float sgn_inner = (inner >= 0.0f) ? 1.0f : -1.0f;
            sig = fabs(inner);
            d_sig = (-2.0f * b * sgn * sgn_inner) * ng.yzw;
        } else if (type == 10) { // 10: Ridged Multi Fractal
            float s = 1.0f - fabs(n);
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            sig = s * s * weight;
            d_sig = (-2.0f * s * sgn * weight) * ng.yzw;
            weight = clamp(sig * 2.0f, 0.0f, 1.0f);
        } else if (type == 11) { // 11: Ober (Hybrid Multifractal)
            sig = (n + 0.7f) * weight;
            d_sig = weight * ng.yzw;
            weight = clamp(sig, 0.0f, 1.0f);
        } else if (type == 12) { // 12: Buya (Multiplicative Inverted Ridge)
            float s = 1.0f - fabs(n);
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            sig = s * weight;
            d_sig = (-sgn * weight) * ng.yzw;
            weight = clamp(weight * (1.0f - sig * 0.5f), 0.0f, 1.0f);
        } else if (type == 13) { // 13: Luka
            float s = 1.0f - fabs(n);
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            sig = s * s * weight;
            d_sig = (-2.0f * s * sgn * weight) * ng.yzw;
            weight = clamp(sig * 2.0f, 0.0f, 1.0f);
        } else if (type == 14) { // 14: StuPl (Stucco / Plastic)
            float s = 1.0f - fabs(n);
            float sgn = (n >= 0.0f) ? 1.0f : -1.0f;
            sig = s * s * s;
            d_sig = (-3.0f * s * s * sgn) * ng.yzw;
            if (is_2d) {
                cur_p.xy += ng.yz * 0.15f;
            } else {
                cur_p.xyz += ng.yzw * 0.15f;
            }
        } else if (type == 16) { // 16: Hama (Terraced contours)
            float f_val = sn_fract(n * 2.5f) * 2.0f - 1.0f;
            float sgn_f = (f_val >= 0.0f) ? 1.0f : -1.0f;
            sig = fabs(f_val);
            d_sig = (5.0f * sgn_f) * ng.yzw;
        } else if (type == 17) { // 17: Naki (Organic cellular blob)
            sn_worley_res w = is_2d ? sn_worley2D_ex(cur_p.xy, cur_p.w, 0, jitter, 2.0f, seed)
                                    : sn_worley4D_ex(cur_p, 0, jitter, 2.0f, seed);
            float abs_n = fabs(n);
            float sgn_n = (n >= 0.0f) ? 1.0f : -1.0f;
            float3 grad_abs_n = sgn_n * ng.yzw;
            sig = sn_smin_grad(w.f1, abs_n, 0.25f, w.grad_f1, grad_abs_n, &d_sig);
        } else if (type == 18) { // 18: Nutous (Brain coral convolutions)
            float z_coeff = is_2d ? 0.0f : 1.75f;
            float phase_arg = cur_p.x * 2.0f + 3.5f * n + cur_p.y * 1.5f + cur_p.z * z_coeff;
            sig = 0.5f + 0.5f * sin(phase_arg);
            d_sig = (0.5f * cos(phase_arg)) * (3.5f * ng.yzw + (float3)(2.0f, 1.5f, z_coeff));
        } else if (type == 19) { // 19: Pezo (Sedimentary mesas)
            if (i & 1) {
                sig = max(0.0f, n);
                d_sig = (n > 0.0f) ? ng.yzw : (float3)(0.0f);
            } else {
                sig = n * 0.5f + 0.5f;
                d_sig = 0.5f * ng.yzw;
            }
        } else if (type == 20) { // 20: Poxo (Volcanic pumice)
            if (i == 0) {
                sig = n * 0.5f + 0.5f;
                d_sig = 0.5f * ng.yzw;
            } else {
                sig = -n * n * 0.6f;
                d_sig = (-1.2f * n) * ng.yzw;
            }
        } else if (type == 21 || type == 23 || type == 28) { // 21: Sema / 23: Cranal / 28: Displaced Voronoi
            sn_worley_res w = is_2d
                ? sn_worley2D_ex(cur_p.xy + ng.yz * 0.35f, cur_p.w, metric, jitter, minkowski_p, seed)
                : sn_worley4D_ex(cur_p + (float4)(ng.yzw * 0.35f, 0.0f), metric, jitter, minkowski_p, seed);
            float3 grad_diff = w.grad_f2 - w.grad_f1;
            if (type == 23) { // 23: Cranal
                float d = clamp(1.0f - (w.f2 - w.f1), 0.0f, 1.0f);
                sig = d * d * d * d;
                d_sig = (-4.0f * d * d * d) * grad_diff;
            } else { // 21: Sema / 28: Displaced Voronoi
                sig = w.f2 - w.f1;
                d_sig = grad_diff;
            }
        } else if (type == 22) { // 22: Zada
            sig = n * 0.5f + 0.5f;
            d_sig = 0.5f * ng.yzw;
        } else if (type == 29) { // 29: Sparse Convolution
            float4 sc = sn_sparse_conv4D_grad(cur_p, is_2d, seed);
            sig = sc.x;
            d_sig = sc.yzw;
        } else if (type == 31) { // 31: Electric (Plasma filament)
            float4 ng2 = sn_perlin4D_grad(cur_p + (float4)(7.31f, 2.95f, 5.12f, -cur_p.w * 2.0f), seed);
            if (is_2d) ng2.w = 0.0f;
            float diff = n - ng2.x;
            float sgn_d = (diff >= 0.0f) ? 1.0f : -1.0f;
            float denom = 1.0f + 40.0f * fabs(diff);
            sig = 1.0f / denom;
            d_sig = (-40.0f * sgn_d / (denom * denom)) * (ng.yzw - ng2.yzw);
        } else if (type == 32) { // 32: Gaseous (Isotropic 3D Curl-Advected Smoke)
            if (is_2d) {
                float2 tangent = (float2)(-ng.z, ng.y);
                cur_p.xy += tangent * 0.35f;
            } else {
                float3 tangent = cross(ng.yzw, ng.zxy);
                cur_p.xyz += tangent * 0.35f;
            }
            sig = n * 0.5f + 0.5f;
            d_sig = 0.5f * ng.yzw;
        } else { // Fallback / Generic
            sig = n * 0.5f + 0.5f;
            d_sig = 0.5f * ng.yzw;
        }

        if (is_2d) d_sig.z = 0.0f;

        sum += sig * cur_amp;
        total_grad += d_sig * cur_amp * freq_scale;
        max_amp += cur_amp;

        cur_p.xyz = cur_p.xyz * lacunarity + sub_offset;
        cur_p.w *= sqrt(max(lacunarity, 0.0001f));
        amp *= gain;
        freq_scale *= lacunarity;
    }

    float inv_max = 1.0f / max(max_amp, 0.0001f);
    float final_val = (max_amp > 0.0001f) ? (sum * inv_max) : 0.0f;
    float3 final_grad = total_grad * inv_max;

    if (type == 15) { // 15: Dents cubic shaping with chain-rule derivative
        float clamped_v = clamp(final_val, 0.0f, 1.0f);
        final_grad *= (3.0f * clamped_v * clamped_v);
        final_val = clamped_v * clamped_v * clamped_v;
    }

    return (float4)(clamp(final_val, 0.0f, 1.0f), final_grad);
}

// 14-Argument Backward-Compatible Wrapper
static inline __attribute__((overloadable)) float4 evaluate_soulnoise(
    int type,
    float4 p,
    float octaves_f,
    float lacunarity,
    float gain,
    float3 sub_offset,
    int metric,
    float jitter,
    float minkowski_p,
    float self_warp,
    float3 gabor_dir,
    float gabor_aniso,
    int voronoi_mode,
    int is_2d
) {
    return evaluate_soulnoise(
        type, p, octaves_f, lacunarity, gain, sub_offset,
        metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
        voronoi_mode, is_2d, 0u, 0.0f
    );
}

// ----------------------------------------------------------------------------
// 5. PERIODIC 2D WRAPPING & 4D TORUS JACOBIAN EXTENSIONS
// ----------------------------------------------------------------------------

static inline int sn_wrap_mod(int v, int per) {
    int m = v % per;
    return (m < 0) ? (m + per) : m;
}

static float4 sn_perlin4D_grad4(float4 p, uint seed, float* out_dw) {
    int4 pi = convert_int4(floor(p));
    float4 pf = p - convert_float4(pi);
    float4 u  = sn_quintic(pf);
    float4 du = sn_quintic_deriv(pf);

    float val = 0.0f;
    float4 grad = (float4)(0.0f);

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int4 ci = (int4)(i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1);
        uint4 h = sn_pcg4d(as_uint4(pi + ci), seed);
        float4 g = convert_float4(h) * SN_INV_2POW32 * 2.0f - 1.0f;
        float4 d = pf - convert_float4(ci);
        float dot_gd = dot(g, d);

        float wx = ci.x ? u.x : (1.0f - u.x);
        float wy = ci.y ? u.y : (1.0f - u.y);
        float wz = ci.z ? u.z : (1.0f - u.z);
        float ww = ci.w ? u.w : (1.0f - u.w);

        float dwx = ci.x ? du.x : -du.x;
        float dwy = ci.y ? du.y : -du.y;
        float dwz = ci.z ? du.z : -du.z;
        float dww = ci.w ? du.w : -du.w;

        val += dot_gd * wx * wy * wz * ww;

        grad.x += (g.x * wx + dot_gd * dwx) * wy * wz * ww;
        grad.y += (g.y * wy + dot_gd * dwy) * wx * wz * ww;
        grad.z += (g.z * wz + dot_gd * dwz) * wx * wy * ww;
        grad.w += (g.w * ww + dot_gd * dww) * wx * wy * wz;
    }
    float scaled = val * 1.5f;
    float scale_ok = (fabs(scaled) > 1.0f) ? 0.0f : 1.5f;
    *out_dw = grad.w * scale_ok;
    return (float4)(clamp(scaled, -1.0f, 1.0f), grad.xyz * scale_ok);
}

static sn_worley_res sn_worley2D_ex_wrap(float2 p, float time_w, int metric, float jitter, float minkowski_p, uint seed, int2 wrap_per) {
    if (wrap_per.x <= 0 || wrap_per.y <= 0) {
        return sn_worley2D_ex(p, time_w, metric, jitter, minkowski_p, seed);
    }
    int2 pi = convert_int2(floor(p));
    float2 pf = p - convert_float2(pi);

    float f1 = 1e10f, f2 = 1e10f, f3 = 1e10f;
    float best_id = 0.0f;
    float3 g1 = (float3)(0.0f);
    float3 g2 = (float3)(0.0f);

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int2 offset_i = (int2)(x, y);
            int2 cell_i = (int2)(sn_wrap_mod(pi.x + x, wrap_per.x), sn_wrap_mod(pi.y + y, wrap_per.y));

            uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, 0, 0)), seed);
            float4 h0 = convert_float4(hu) * SN_INV_2POW32;

            float2 rnd = 0.5f + 0.45f * sin(h0.xy * SN_TAU + time_w * (0.5f + h0.zw * 0.5f));
            float2 feat = convert_float2(offset_i) + mix((float2)(0.5f), rnd, jitter);

            float2 d = pf - feat;
            float2 ad = fabs(d);
            float2 sgn = (float2)(d.x >= 0.0f ? 1.0f : -1.0f, d.y >= 0.0f ? 1.0f : -1.0f);

            float dist = 0.0f;
            float2 grad2 = (float2)(0.0f);

            if (metric == 0) {
                dist = length(d);
                grad2 = d / max(dist, 1e-5f);
            } else if (metric == 1) {
                dist = dot(d, d);
                grad2 = 2.0f * d;
            } else if (metric == 2) {
                dist = ad.x + ad.y;
                grad2 = sgn;
            } else if (metric == 3) {
                if (ad.x >= ad.y) { dist = ad.x; grad2 = (float2)(sgn.x, 0.0f); }
                else              { dist = ad.y; grad2 = (float2)(0.0f, sgn.y); }
            } else {
                float mp = max(minkowski_p, 0.1f);
                dist = pow(max(pow(max(ad.x, 1e-6f), mp) + pow(max(ad.y, 1e-6f), mp), 1e-6f), 1.0f / mp);
                float inv_d = 1.0f / max(dist, 1e-5f);
                grad2 = (float2)(
                    pow(max(ad.x * inv_d, 1e-5f), mp - 1.0f) * sgn.x,
                    pow(max(ad.y * inv_d, 1e-5f), mp - 1.0f) * sgn.y
                );
            }

            float3 grad3 = (float3)(grad2.x, grad2.y, 0.0f);
            if (dist < f1) { f3 = f2; f2 = f1; g2 = g1; f1 = dist; g1 = grad3; best_id = h0.w; }
            else if (dist < f2) { f3 = f2; f2 = dist; g2 = grad3; }
            else if (dist < f3) { f3 = dist; }
        }
    }

    sn_worley_res res;
    res.f1 = f1; res.f2 = f2; res.f3 = f3; res.id = best_id;
    res.grad_f1 = g1; res.grad_f2 = g2;
    return res;
}

static float4 sn_sparse_conv4D_grad_wrap(float4 p, int is_2d, uint seed, int2 wrap_per) {
    if (!is_2d || wrap_per.x <= 0 || wrap_per.y <= 0) {
        return sn_sparse_conv4D_grad(p, is_2d, seed);
    }
    int2 pi = convert_int2(floor(p.xy));
    float2 pf = p.xy - convert_float2(pi);

    float sum = 0.0f, w_sum = 0.0f;
    float2 grad_sum = (float2)(0.0f), grad_w = (float2)(0.0f);

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int2 offset_i = (int2)(x, y);
            int2 cell_i = (int2)(sn_wrap_mod(pi.x + x, wrap_per.x), sn_wrap_mod(pi.y + y, wrap_per.y));

            uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, 0, 0)), seed);
            float4 h0 = convert_float4(hu) * SN_INV_2POW32;

            float2 pos = convert_float2(offset_i) + (0.5f + 0.45f * sin(h0.xy * SN_TAU + p.w * (0.5f + h0.zw * 0.5f)));
            float amp = h0.w * 2.0f - 1.0f;
            float2 d = pf - pos;
            float r2 = dot(d, d);
            if (r2 < 1.0f) {
                float omr2 = 1.0f - r2;
                float flt = omr2 * omr2 * omr2;
                float2 d_flt = (-6.0f * omr2 * omr2) * d;
                sum += amp * flt; grad_sum += amp * d_flt;
                w_sum += flt; grad_w += d_flt;
            }
        }
    }
    if (w_sum > 0.0001f) {
        float val = (sum / w_sum) * 0.5f + 0.5f;
        float2 grad = 0.5f * (w_sum * grad_sum - sum * grad_w) / (w_sum * w_sum);
        return (float4)(val, grad.x, grad.y, 0.0f);
    }
    return (float4)(0.5f, 0.0f, 0.0f, 0.0f);
}

static float4 sn_gabor_grad_wrap(float3 p, float3 dir, float freq, float aniso, float time_w, int is_2d, uint seed, int2 wrap_per) {
    if (!is_2d || wrap_per.x <= 0 || wrap_per.y <= 0) {
        return sn_gabor_grad(p, dir, freq, aniso, time_w, is_2d, seed);
    }
    int2 pi = convert_int2(floor(p.xy));
    float2 pf = p.xy - convert_float2(pi);

    float sum = 0.0f, total_w = 0.0f;
    float2 grad_sum = (float2)(0.0f), grad_w = (float2)(0.0f);

    float2 udir = dir.xy;
    float dir_len = length(udir);
    udir = (dir_len > 1e-5f) ? (udir / dir_len) : (float2)(1.0f, 0.0f);

    float k_gauss = -SN_PI * aniso;
    float k_wave  = SN_TAU * freq;

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int2 offset_i = (int2)(x, y);
            int2 cell_i = (int2)(sn_wrap_mod(pi.x + x, wrap_per.x), sn_wrap_mod(pi.y + y, wrap_per.y));

            uint4 hu = sn_pcg4d(as_uint4((int4)(cell_i.x, cell_i.y, 0, 0)), seed);
            float4 h = convert_float4(hu) * SN_INV_2POW32;

            float2 d = pf - (convert_float2(offset_i) + h.xy);
            float r2 = dot(d, d);
            if (r2 < 1.0f) {
                float gaussian = exp(k_gauss * r2);
                float theta = k_wave * dot(d, udir) + h.w * SN_TAU + time_w;
                float wave = cos(theta);
                float swave = sin(theta);

                float2 dg = (2.0f * k_gauss * gaussian) * d;
                float2 dw = (-k_wave * swave) * udir;
                sum += gaussian * wave; grad_sum += dg * wave + gaussian * dw;
                total_w += gaussian; grad_w += dg;
            }
        }
    }
    if (total_w > 0.0001f) {
        float val = (sum / total_w) * 0.5f + 0.5f;
        float2 grad = 0.5f * (total_w * grad_sum - sum * grad_w) / (total_w * total_w);
        return (float4)(val, grad.x, grad.y, 0.0f);
    }
    return (float4)(0.5f, 0.0f, 0.0f, 0.0f);
}

static float4 evaluate_soulnoise_ex(
    int type,
    float4 p,
    float2 tile_uv,
    int2 tile_per,
    int use_tile2d,
    float octaves_f,
    float lacunarity,
    float gain,
    float3 sub_offset,
    int metric,
    float jitter,
    float minkowski_p,
    float self_warp,
    float3 gabor_dir,
    float gabor_aniso,
    int voronoi_mode,
    int is_2d,
    uint seed,
    float filter_width,
    float* out_dw,
    int* out_used_uv_space
) {
    *out_dw = 0.0f;
    *out_used_uv_space = 0;

    if (use_tile2d) {
        if (type == 1) {
            *out_used_uv_space = 1;
            float2 p2 = tile_uv * convert_float2(tile_per);
            float2 cell_p2 = (float2)((float)sn_wrap_mod((int)floor(p2.x), tile_per.x), (float)sn_wrap_mod((int)floor(p2.y), tile_per.y));
            float v = sn_hash21_seed(cell_p2, seed);
            float bw = clamp(max(filter_width, 0.02f), 0.005f, 0.25f);
            float3 grad = (float3)(0.0f);
            float2 pf = sn_fract2(p2);
            float dx = min(pf.x, 1.0f - pf.x), dy = min(pf.y, 1.0f - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(bw, 0.0f, edge) * 0.5f;
            float v_out = mix(v, 0.0f, bevel);
            if (edge > 0.0f && edge < bw) {
                float t = (bw - edge) / bw;
                float d_v = -v * (-(6.0f * t * (1.0f - t)) / bw * 0.5f);
                if (dx <= dy) grad.x = d_v * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else          grad.y = d_v * ((pf.y < 0.5f) ? 1.0f : -1.0f);
            }
            grad.xy *= convert_float2(tile_per);
            return (float4)(v_out, grad);
        }
        if (type == 2) {
            *out_used_uv_space = 1;
            float2 p2 = tile_uv * convert_float2(tile_per);
            float2 cell_p2 = (float2)((float)sn_wrap_mod((int)floor(p2.x), tile_per.x), (float)sn_wrap_mod((int)floor(p2.y), tile_per.y));
            float v_base = floor(sn_hash21_seed(cell_p2, seed) * 8.0f) / 8.0f;
            float3 grad = (float3)(0.0f);
            float2 pf = sn_fract2(p2);
            float dx = min(pf.x, 1.0f - pf.x), dy = min(pf.y, 1.0f - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(0.08f, 0.0f, edge) * 0.5f;
            float v = mix(v_base, 0.0f, bevel);
            if (edge > 0.0f && edge < 0.08f) {
                float t = (0.08f - edge) / 0.08f;
                float d_v = -v_base * (-(6.0f * t * (1.0f - t)) / 0.08f * 0.5f);
                if (dx <= dy) grad.x = d_v * ((pf.x < 0.5f) ? 1.0f : -1.0f);
                else          grad.y = d_v * ((pf.y < 0.5f) ? 1.0f : -1.0f);
            }
            grad.xy *= convert_float2(tile_per);
            return (float4)(v, grad);
        }
        if (type == 3) {
            *out_used_uv_space = 1;
            sn_worley_res w = sn_worley2D_ex_wrap(tile_uv * convert_float2(tile_per), p.w, metric, jitter, minkowski_p, seed, tile_per);
            return (float4)(w.id, 0.0f, 0.0f, 0.0f);
        }
        if (type >= 24 && type <= 27) {
            *out_used_uv_space = 1;
            sn_worley_res w = sn_worley2D_ex_wrap(tile_uv * convert_float2(tile_per), p.w, metric, jitter, minkowski_p, seed, tile_per);
            w.grad_f1.xy *= convert_float2(tile_per);
            w.grad_f2.xy *= convert_float2(tile_per);
            float v = 0.0f; float3 grad = (float3)(0.0f);
            if (type == 24) {
                if      (voronoi_mode == 0) { v = w.f1;        grad = w.grad_f1; }
                else if (voronoi_mode == 1) { v = w.f2;        grad = w.grad_f2; }
                else if (voronoi_mode == 2) { v = w.f2 - w.f1; grad = w.grad_f2 - w.grad_f1; }
                else if (voronoi_mode == 3) { v = w.f1 + w.f2; grad = w.grad_f1 + w.grad_f2; }
                else if (voronoi_mode == 4) { v = sn_smin_grad(w.f1, w.f2, 0.2f, w.grad_f1, w.grad_f2, &grad); }
                else if (voronoi_mode == 5) { v = w.id;        grad = (float3)(0.0f); }
                else                        { v = w.f1;        grad = w.grad_f1; }
            } else if (type == 25) { v = w.f2;        grad = w.grad_f2; }
            else if (type == 26)   { v = w.f2 - w.f1; grad = w.grad_f2 - w.grad_f1; }
            else {
                float diff = w.f2 - w.f1;
                v = w.id * smoothstep(0.0f, 0.15f, diff);
                if (diff > 0.0f && diff < 0.15f) {
                    float t = diff / 0.15f;
                    grad = (w.id * ((6.0f * t * (1.0f - t)) / 0.15f)) * (w.grad_f2 - w.grad_f1);
                }
            }
            return (float4)(clamp(v, 0.0f, 1.0f), grad.x, grad.y, 0.0f);
        }
        if (type == 33) {
            *out_used_uv_space = 1;
            int2 gp = max(tile_per * 2, (int2)(1));
            float4 g = sn_gabor_grad_wrap((float3)(tile_uv * convert_float2(gp), 0.0f), gabor_dir, 2.0f, max(gabor_aniso, 0.1f), p.w, 1, seed, gp);
            return (float4)(g.x, g.y * (float)gp.x, g.z * (float)gp.y, 0.0f);
        }
        if (type == 17 || type == 21 || type == 23 || type == 28 || type == 29) {
            *out_used_uv_space = 1;
            int max_oct = clamp((int)ceil(octaves_f), 1, 16);
            float last_w = sn_fract(octaves_f);
            if (last_w < 1e-4f) last_w = 1.0f;
            float sum = 0.0f, amp = 0.5f, max_amp = 0.0f, freq_scale = 1.0f;
            float3 total_grad = (float3)(0.0f);
            float2 cur_uv = tile_uv;
            for (int i = 0; i < 16; i++) {
                if (i >= max_oct) break;
                float aa_w = (filter_width > 0.0f) ? smoothstep(0.5f, 0.125f, filter_width * freq_scale) : 1.0f;
                if (aa_w <= 1e-4f) break;
                float cur_amp = amp * ((i == max_oct - 1) ? last_w : 1.0f) * aa_w;
                int2 oper = max(convert_int2(round(convert_float2(tile_per) * freq_scale)), (int2)(1));
                float sig = 0.0f; float3 d_sig = (float3)(0.0f);
                if (type == 29) {
                    float4 sc = sn_sparse_conv4D_grad_wrap((float4)(cur_uv * convert_float2(oper), 0.0f, p.w), 1, seed + (uint)i * 37u, oper);
                    sig = sc.x;
                    d_sig = (float3)(sc.y * (float)oper.x / freq_scale, sc.z * (float)oper.y / freq_scale, 0.0f);
                } else {
                    float4 ng = sn_perlin4D_grad(p * freq_scale, seed);
                    float2 warp_uv = (type == 17) ? (float2)(0.0f) : (ng.yz * (0.35f / convert_float2(oper)));
                    sn_worley_res w = sn_worley2D_ex_wrap((cur_uv + warp_uv) * convert_float2(oper), p.w, (type == 17) ? 0 : metric, jitter, minkowski_p, seed + (uint)i * 29u, oper);
                    w.grad_f1.xy *= convert_float2(oper) / freq_scale;
                    w.grad_f2.xy *= convert_float2(oper) / freq_scale;
                    if (type == 17) {
                        sig = min(w.f1, fabs(ng.x));
                        d_sig = (float3)(w.grad_f1.x, w.grad_f1.y, 0.0f);
                    } else if (type == 23) {
                        float d = clamp(1.0f - (w.f2 - w.f1), 0.0f, 1.0f);
                        sig = d * d * d * d;
                        d_sig = (-4.0f * d * d * d) * (w.grad_f2 - w.grad_f1);
                    } else {
                        sig = w.f2 - w.f1;
                        d_sig = w.grad_f2 - w.grad_f1;
                    }
                }
                sum += sig * cur_amp;
                total_grad += d_sig * cur_amp * freq_scale;
                max_amp += cur_amp;
                cur_uv = sn_fract2(cur_uv + sub_offset.xy * 0.05f);
                amp *= gain; freq_scale *= lacunarity;
            }
            float inv_max = 1.0f / max(max_amp, 1e-4f);
            return (float4)(clamp((max_amp > 1e-4f) ? (sum * inv_max) : 0.0f, 0.0f, 1.0f), total_grad * inv_max);
        }
    }

    // Track dN/dw for exact 4D torus Jacobian on Perlin-based patterns
    if (use_tile2d && (type == 0 || type == 4)) {
        float dw = 0.0f;
        float4 p_eval = p;
        if (type == 4) {
            float3 d = sn_perlin4D_vec3(p + (float4)(4.2f, 1.3f, 8.7f, 0.0f), seed);
            p_eval = p + (float4)(d, 0.0f);
        }
        float4 ng = sn_perlin4D_grad4(p_eval, seed, &dw);
        *out_dw = dw * 0.5f;
        return (float4)(ng.x * 0.5f + 0.5f, ng.yzw * 0.5f);
    }

    float4 ng = evaluate_soulnoise(
        type, p, octaves_f, lacunarity, gain, sub_offset,
        metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
        voronoi_mode, is_2d, seed, filter_width
    );
    if (use_tile2d) {
        // Central finite difference along 4th torus axis (w = r2 * sin(a2)) for exact dN/dv
        const float eps_w = 0.01f;
        float4 ng_p = evaluate_soulnoise(type, p + (float4)(0.0f, 0.0f, 0.0f, eps_w), octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width);
        float4 ng_m = evaluate_soulnoise(type, p - (float4)(0.0f, 0.0f, 0.0f, eps_w), octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width);
        *out_dw = (ng_p.x - ng_m.x) / (2.0f * eps_w);
    }
    return ng;
}

#endif // __SOULNOISE_CORE_H__
