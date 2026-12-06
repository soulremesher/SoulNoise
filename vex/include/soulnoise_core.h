#ifndef __SOULNOISE_CORE_VEX_H__
#define __SOULNOISE_CORE_VEX_H__

// ============================================================================
// SOULNOISE v1.0 VEX MATH ENGINE (SOP Architecture: Points, Volumes, VDBs)
// ============================================================================
// 100% Bitwise PCG3D/PCG4D Hashing, Chain-Rule Analytical Derivatives,
// Smooth C^inf Orbital Worley 4D, Analytical Gabor & Sparse Convolution,
// Spectral Filter-Width Anti-Aliasing, Dual-Rest Blending, Triplanar Projection,
// and Full 35-Pattern Catalog matching ocl/include/soulnoise_core.h.
// ============================================================================

#define SET4(x, y, z, w) vector4(set(float(x), float(y), float(z), float(w)))
#define smoothstep(a, b, x) smooth(a, b, x)

#define SN_PI  3.14159265358979323846
#define SN_TAU 6.28318530717958647692
#define SN_INV_2POW32 (1.0 / 4294967296.0)

// ----------------------------------------------------------------------------
// 1. BITWISE INTEGER PCG HASH FUNCTIONS (Zero Float Precision Drift)
// ----------------------------------------------------------------------------

float   sn_fract(float x)          { return x - floor(x); }
vector2 sn_fract2(const vector2 x) { return x - floor(x); }
vector  sn_fract3(const vector x)  { return x - floor(x); }
vector4 sn_fract4(const vector4 x) { return x - floor(x); }

// Convert 32-bit signed int bit-pattern to [0.0, 1.0) matching unsigned uint * 2^-32
float sn_u32_to_float(int h) {
    float f = float(h) * SN_INV_2POW32;
    return (h < 0) ? (f + 1.0) : f;
}

// Unsigned logical right-shift by 16 bits without '>>' (VEX has no bitshift operator)
int sn_ushr16(int v) {
    return ((v & 0x7FFF0000) / 65536) | ((v < 0) ? 0x8000 : 0);
}

// 2D Bitwise PCG Hash (returns 2 32-bit bit-patterns)
void sn_pcg2d(int vx_in; int vy_in; int seed; export int out_x; export int out_y) {
    int vx = vx_in + (seed * 747796405 - 1403630843);
    int vy = vy_in + (seed * 1664525   + 1013904223);
    vx = vx * 1664525 + 1013904223;
    vy = vy * 1664525 + 1013904223;
    vx += vy * 1664525;
    vy += vx * 1664525;
    vx ^= sn_ushr16(vx);
    vy ^= sn_ushr16(vy);
    vx += vy * 1664525;
    vy += vx * 1664525;
    vx ^= sn_ushr16(vx);
    vy ^= sn_ushr16(vy);
    out_x = vx;
    out_y = vy;
}

// 3D Bitwise PCG Hash (Jarzynski & Olano)
void sn_pcg3d(int vx_in; int vy_in; int vz_in; int seed;
              export int out_x; export int out_y; export int out_z) {
    int vx = vx_in + (seed * 747796405  - 1403630843);
    int vy = vy_in + (seed * 1664525    + 1013904223);
    int vz = vz_in + (seed * -2048144777 - 1028477379);
    vx = vx * 1664525 + 1013904223;
    vy = vy * 1664525 + 1013904223;
    vz = vz * 1664525 + 1013904223;
    vx += vy * vz;
    vy += vz * vx;
    vz += vx * vy;
    vx ^= sn_ushr16(vx);
    vy ^= sn_ushr16(vy);
    vz ^= sn_ushr16(vz);
    vx += vy * vz;
    vy += vz * vx;
    vz += vx * vy;
    out_x = vx;
    out_y = vy;
    out_z = vz;
}

// 4D Bitwise PCG Hash (Jarzynski & Olano)
void sn_pcg4d(int vx_in; int vy_in; int vz_in; int vw_in; int seed;
              export int out_x; export int out_y; export int out_z; export int out_w) {
    int vx = vx_in + (seed * 747796405  - 1403630843);
    int vy = vy_in + (seed * 1664525    + 1013904223);
    int vz = vz_in + (seed * -2048144777 - 1028477379);
    int vw = vw_in + (seed * 668265263  + 374761393);
    vx = vx * 1664525 + 1013904223;
    vy = vy * 1664525 + 1013904223;
    vz = vz * 1664525 + 1013904223;
    vw = vw * 1664525 + 1013904223;
    vx += vy * vw;
    vy += vz * vx;
    vz += vx * vy;
    vw += vy * vz;
    vx ^= sn_ushr16(vx);
    vy ^= sn_ushr16(vy);
    vz ^= sn_ushr16(vz);
    vw ^= sn_ushr16(vw);
    vx += vy * vw;
    vy += vz * vx;
    vz += vx * vy;
    vw += vy * vz;
    out_x = vx;
    out_y = vy;
    out_z = vz;
    out_w = vw;
}

// Seeded Float Hash Interfaces
vector2 sn_hash22_seed(const vector2 p; int seed) {
    int hx = 0, hy = 0;
    sn_pcg2d(int(floor(p.x)), int(floor(p.y)), seed, hx, hy);
    return set(sn_u32_to_float(hx) * 2.0 - 1.0, sn_u32_to_float(hy) * 2.0 - 1.0);
}

float sn_hash21_seed(const vector2 p; int seed) {
    int hx = 0, hy = 0;
    sn_pcg2d(int(floor(p.x)), int(floor(p.y)), seed, hx, hy);
    return sn_u32_to_float(hx);
}

vector sn_hash33_seed(const vector p; int seed) {
    int hx = 0, hy = 0, hz = 0;
    sn_pcg3d(int(floor(p.x)), int(floor(p.y)), int(floor(p.z)), seed, hx, hy, hz);
    return set(
        sn_u32_to_float(hx) * 2.0 - 1.0,
        sn_u32_to_float(hy) * 2.0 - 1.0,
        sn_u32_to_float(hz) * 2.0 - 1.0
    );
}

float sn_hash31_seed(const vector p; int seed) {
    int hx = 0, hy = 0, hz = 0;
    sn_pcg3d(int(floor(p.x)), int(floor(p.y)), int(floor(p.z)), seed, hx, hy, hz);
    return sn_u32_to_float(hx);
}

vector4 sn_hash44_seed(const vector4 p; int seed) {
    int hx = 0, hy = 0, hz = 0, hw = 0;
    sn_pcg4d(int(floor(p.x)), int(floor(p.y)), int(floor(p.z)), int(floor(p.w)), seed, hx, hy, hz, hw);
    return SET4(
        sn_u32_to_float(hx) * 2.0 - 1.0,
        sn_u32_to_float(hy) * 2.0 - 1.0,
        sn_u32_to_float(hz) * 2.0 - 1.0,
        sn_u32_to_float(hw) * 2.0 - 1.0
    );
}

float sn_hash41_seed(const vector4 p; int seed) {
    int hx = 0, hy = 0, hz = 0, hw = 0;
    sn_pcg4d(int(floor(p.x)), int(floor(p.y)), int(floor(p.z)), int(floor(p.w)), seed, hx, hy, hz, hw);
    return sn_u32_to_float(hx);
}

// Unseeded Compatibility Wrappers
vector2 sn_hash22(const vector2 p) { return sn_hash22_seed(p, 0); }
float   sn_hash21(const vector2 p) { return sn_hash21_seed(p, 0); }
vector  sn_hash33(const vector p)  { return sn_hash33_seed(p, 0); }
float   sn_hash31(const vector p)  { return sn_hash31_seed(p, 0); }
vector4 sn_hash44(const vector4 p) { return sn_hash44_seed(p, 0); }
float   sn_hash41(const vector4 p) { return sn_hash41_seed(p, 0); }

// ----------------------------------------------------------------------------
// 2. MATH HELPERS & INTERPOLATION
// ----------------------------------------------------------------------------

vector2 sn_quintic2(const vector2 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

vector2 sn_quintic2_deriv(const vector2 t) {
    return 30.0 * t * t * (t * (t - 2.0) + 1.0);
}

vector4 sn_quintic(const vector4 t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

vector4 sn_quintic_deriv(const vector4 t) {
    return 30.0 * t * t * (t * (t - 2.0) + 1.0);
}

// Smooth Minimum (polynomial smin)
float sn_smin(float a; float b; float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 0.0001), 0.0, 1.0);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

// Smooth Minimum with Exact Analytical Gradient
float sn_smin_grad(float a; float b; float k; const vector grad_a; const vector grad_b; export vector out_grad) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 0.0001), 0.0, 1.0);
    out_grad = lerp(grad_b, grad_a, h);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

// 3D Euler XYZ Rotation
vector sn_rotate3D(vector p; vector rot_deg) {
    if (dot(rot_deg, rot_deg) < 0.000001) return p;
    vector rad = radians(rot_deg);
    float cx = cos(rad.x), sx = sin(rad.x);
    float cy = cos(rad.y), sy = sin(rad.y);
    float cz = cos(rad.z), sz = sin(rad.z);

    vector r = p;
    r = set(r.x, r.y * cx - r.z * sx, r.y * sx + r.z * cx);
    r = set(r.x * cy + r.z * sy, r.y, -r.x * sy + r.z * cy);
    r = set(r.x * cz - r.y * sz, r.x * sz + r.y * cz, r.z);
    return r;
}

// Spectral Filter-Width Helper for SOP VEX
float sn_filter_width(const vector p; float anti_alias) {
    if (anti_alias <= 0.0) return 0.0;
    return length(filterwidth(p)) * anti_alias;
}

// ----------------------------------------------------------------------------
// 3. CORE BASIS FUNCTIONS (With Analytical Derivatives)
// ----------------------------------------------------------------------------

// 4D Value Noise Basis in [-1.0, 1.0]
float sn_value4D(const vector4 p; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    int piw = int(floor(p.w));
    vector4 pf = p - SET4(pix, piy, piz, piw);
    vector4 u = sn_quintic(pf);

    float res = 0.0;
    for (int i = 0; i < 16; i++) {
        int cx = i & 1;
        int cy = (i / 2) & 1;
        int cz = (i / 4) & 1;
        int cw = (i / 8) & 1;
        int hx = 0, hy = 0, hz = 0, hw = 0;
        sn_pcg4d(pix + cx, piy + cy, piz + cz, piw + cw, seed, hx, hy, hz, hw);
        float v = sn_u32_to_float(hx) * 2.0 - 1.0;

        float wx = (cx == 1) ? u.x : (1.0 - u.x);
        float wy = (cy == 1) ? u.y : (1.0 - u.y);
        float wz = (cz == 1) ? u.z : (1.0 - u.z);
        float ww = (cw == 1) ? u.w : (1.0 - u.w);
        res += v * wx * wy * wz * ww;
    }
    return res;
}

// 4D Perlin Gradient Noise with Analytical Derivatives
// Returns vector4(noise_value, dN/dx, dN/dy, dN/dz)
vector4 sn_perlin4D_grad(const vector4 p; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    int piw = int(floor(p.w));
    vector4 pf = p - SET4(pix, piy, piz, piw);
    vector4 u  = sn_quintic(pf);
    vector4 du = sn_quintic_deriv(pf);

    float val = 0.0;
    vector grad = set(0.0, 0.0, 0.0);

    for (int i = 0; i < 16; i++) {
        int cx = i & 1;
        int cy = (i / 2) & 1;
        int cz = (i / 4) & 1;
        int cw = (i / 8) & 1;
        int hx = 0, hy = 0, hz = 0, hw = 0;
        sn_pcg4d(pix + cx, piy + cy, piz + cz, piw + cw, seed, hx, hy, hz, hw);

        float gx = sn_u32_to_float(hx) * 2.0 - 1.0;
        float gy = sn_u32_to_float(hy) * 2.0 - 1.0;
        float gz = sn_u32_to_float(hz) * 2.0 - 1.0;
        float gw = sn_u32_to_float(hw) * 2.0 - 1.0;

        float dx = pf.x - float(cx);
        float dy = pf.y - float(cy);
        float dz = pf.z - float(cz);
        float dw = pf.w - float(cw);
        float dot_gd = gx * dx + gy * dy + gz * dz + gw * dw;

        float wx = (cx == 1) ? u.x : (1.0 - u.x);
        float wy = (cy == 1) ? u.y : (1.0 - u.y);
        float wz = (cz == 1) ? u.z : (1.0 - u.z);
        float ww = (cw == 1) ? u.w : (1.0 - u.w);

        float dwx = (cx == 1) ? du.x : -du.x;
        float dwy = (cy == 1) ? du.y : -du.y;
        float dwz = (cz == 1) ? du.z : -du.z;

        float yzw_w = wy * wz * ww;
        float xzw_w = wx * wz * ww;
        float xyw_w = wx * wy * ww;

        val += dot_gd * wx * yzw_w;

        grad.x += (gx * wx + dot_gd * dwx) * yzw_w;
        grad.y += (gy * wy + dot_gd * dwy) * xzw_w;
        grad.z += (gz * wz + dot_gd * dwz) * xyw_w;
    }

    float scaled = val * 1.5;
    if (abs(scaled) > 1.0) {
        return SET4(clamp(scaled, -1.0, 1.0), 0.0, 0.0, 0.0);
    }
    return SET4(scaled, grad.x * 1.5, grad.y * 1.5, grad.z * 1.5);
}

// Scalar 4D Perlin Gradient Noise (without analytical derivatives)
float sn_perlin4D_val(const vector4 p; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    int piw = int(floor(p.w));
    vector4 pf = p - SET4(pix, piy, piz, piw);
    vector4 u  = sn_quintic(pf);

    float val = 0.0;
    for (int i = 0; i < 16; i++) {
        int cx = i & 1;
        int cy = (i / 2) & 1;
        int cz = (i / 4) & 1;
        int cw = (i / 8) & 1;
        int hx = 0, hy = 0, hz = 0, hw = 0;
        sn_pcg4d(pix + cx, piy + cy, piz + cz, piw + cw, seed, hx, hy, hz, hw);

        float gx = sn_u32_to_float(hx) * 2.0 - 1.0;
        float gy = sn_u32_to_float(hy) * 2.0 - 1.0;
        float gz = sn_u32_to_float(hz) * 2.0 - 1.0;
        float gw = sn_u32_to_float(hw) * 2.0 - 1.0;

        float dot_gd = gx * (pf.x - float(cx)) + gy * (pf.y - float(cy)) + gz * (pf.z - float(cz)) + gw * (pf.w - float(cw));

        float wx = (cx == 1) ? u.x : (1.0 - u.x);
        float wy = (cy == 1) ? u.y : (1.0 - u.y);
        float wz = (cz == 1) ? u.z : (1.0 - u.z);
        float ww = (cw == 1) ? u.w : (1.0 - u.w);

        val += dot_gd * wx * wy * wz * ww;
    }
    return clamp(val * 1.5, -1.0, 1.0);
}

float sn_perlin4D(const vector4 p; int seed) {
    return sn_perlin4D_val(p, seed);
}

float sn_perlin4D(const vector4 p) {
    return sn_perlin4D_val(p, 0);
}

// 3D Vector Gradient Field (for Domain Warping & Curl)
vector sn_perlin4D_vec3(const vector4 p; int seed) {
    return set(
        sn_perlin4D_val(p, seed),
        sn_perlin4D_val(p + SET4(31.416, 47.853, 12.793, 5.1), seed),
        sn_perlin4D_val(p + SET4(93.152, 15.731, 68.421, 13.7), seed)
    );
}

// Worley Result Structure with Analytical Gradients for F1 and F2
struct sn_worley_res {
    float  f1;
    float  f2;
    float  f3;
    float  id;
    vector grad_f1;
    vector grad_f2;
};

// 2D Cellular / Worley Basis with Smooth C^inf Orbital Time & Analytical Gradients
sn_worley_res sn_worley2D_ex(const vector2 p; float time_w; int metric; float jitter; float minkowski_p; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    vector2 pf = p - set(float(pix), float(piy));

    float f1 = 1e10, f2 = 1e10, f3 = 1e10;
    float best_id = 0.0;
    vector g1 = set(0.0, 0.0, 0.0);
    vector g2 = set(0.0, 0.0, 0.0);

    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            int hx = 0, hy = 0, hz = 0, hw = 0;
            sn_pcg4d(pix + x, piy + y, 0, 0, seed, hx, hy, hz, hw);
            float h0x = sn_u32_to_float(hx);
            float h0y = sn_u32_to_float(hy);
            float h0z = sn_u32_to_float(hz);
            float h0w = sn_u32_to_float(hw);

            // Smooth C^inf harmonic orbital trajectory along time_w
            vector2 rnd = set(
                0.5 + 0.45 * sin(h0x * SN_TAU + time_w * (0.5 + h0z * 0.5)),
                0.5 + 0.45 * sin(h0y * SN_TAU + time_w * (0.5 + h0w * 0.5))
            );
            vector2 feat = set(float(x), float(y)) + lerp(set(0.5, 0.5), rnd, jitter);

            vector2 d = pf - feat;
            vector2 ad = abs(d);
            float sx = (d.x >= 0.0) ? 1.0 : -1.0;
            float sy = (d.y >= 0.0) ? 1.0 : -1.0;

            float dist = 0.0;
            vector2 grad2 = set(0.0, 0.0);

            if (metric == 0) { // Euclidean L2
                dist = length(d);
                grad2 = d / max(dist, 1e-5);
            } else if (metric == 1) { // Euclidean Squared
                dist = dot(d, d);
                grad2 = 2.0 * d;
            } else if (metric == 2) { // Manhattan L1
                dist = ad.x + ad.y;
                grad2 = set(sx, sy);
            } else if (metric == 3) { // Chebyshev
                if (ad.x >= ad.y) {
                    dist = ad.x;
                    grad2 = set(sx, 0.0);
                } else {
                    dist = ad.y;
                    grad2 = set(0.0, sy);
                }
            } else { // Minkowski Lp
                float mp = max(minkowski_p, 0.1);
                dist = pow(max(pow(max(ad.x, 1e-6), mp) + pow(max(ad.y, 1e-6), mp), 1e-6), 1.0 / mp);
                float inv_d = 1.0 / max(dist, 1e-5);
                grad2 = set(
                    pow(max(ad.x * inv_d, 1e-5), mp - 1.0) * sx,
                    pow(max(ad.y * inv_d, 1e-5), mp - 1.0) * sy
                );
            }

            vector grad3 = set(grad2.x, grad2.y, 0.0);

            if (dist < f1) {
                f3 = f2;
                f2 = f1;
                g2 = g1;
                f1 = dist;
                g1 = grad3;
                best_id = h0w;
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
sn_worley_res sn_worley4D_ex(const vector4 p; int metric; float jitter; float minkowski_p; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    vector pf = set(p.x - float(pix), p.y - float(piy), p.z - float(piz));

    float f1 = 1e10, f2 = 1e10, f3 = 1e10;
    float best_id = 0.0;
    vector g1 = set(0.0, 0.0, 0.0);
    vector g2 = set(0.0, 0.0, 0.0);

    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int hx = 0, hy = 0, hz = 0, hw = 0;
                sn_pcg4d(pix + x, piy + y, piz + z, 0, seed, hx, hy, hz, hw);
                float h0x = sn_u32_to_float(hx);
                float h0y = sn_u32_to_float(hy);
                float h0z = sn_u32_to_float(hz);
                float h0w = sn_u32_to_float(hw);

                // Smooth C^inf harmonic orbital trajectory along p.w
                vector rnd = set(
                    0.5 + 0.45 * sin(h0x * SN_TAU + p.w * (0.5 + h0w * 0.5)),
                    0.5 + 0.45 * sin(h0y * SN_TAU + p.w * (0.5 + h0z * 0.5)),
                    0.5 + 0.45 * sin(h0z * SN_TAU + p.w * (0.5 + h0x * 0.5))
                );
                vector feat = set(float(x), float(y), float(z)) + lerp(set(0.5, 0.5, 0.5), rnd, jitter);

                vector d = pf - feat;
                vector ad = abs(d);
                float sx = (d.x >= 0.0) ? 1.0 : -1.0;
                float sy = (d.y >= 0.0) ? 1.0 : -1.0;
                float sz = (d.z >= 0.0) ? 1.0 : -1.0;

                float dist = 0.0;
                vector grad3 = set(0.0, 0.0, 0.0);

                if (metric == 0) { // Euclidean L2
                    dist = length(d);
                    grad3 = d / max(dist, 1e-5);
                } else if (metric == 1) { // Euclidean Squared
                    dist = dot(d, d);
                    grad3 = 2.0 * d;
                } else if (metric == 2) { // Manhattan L1
                    dist = ad.x + ad.y + ad.z;
                    grad3 = set(sx, sy, sz);
                } else if (metric == 3) { // Chebyshev
                    if (ad.x >= ad.y && ad.x >= ad.z) {
                        dist = ad.x;
                        grad3 = set(sx, 0.0, 0.0);
                    } else if (ad.y >= ad.z) {
                        dist = ad.y;
                        grad3 = set(0.0, sy, 0.0);
                    } else {
                        dist = ad.z;
                        grad3 = set(0.0, 0.0, sz);
                    }
                } else { // Minkowski Lp
                    float mp = max(minkowski_p, 0.1);
                    dist = pow(max(pow(max(ad.x, 1e-6), mp) + pow(max(ad.y, 1e-6), mp) + pow(max(ad.z, 1e-6), mp), 1e-6), 1.0 / mp);
                    float inv_d = 1.0 / max(dist, 1e-5);
                    grad3 = set(
                        pow(max(ad.x * inv_d, 1e-5), mp - 1.0) * sx,
                        pow(max(ad.y * inv_d, 1e-5), mp - 1.0) * sy,
                        pow(max(ad.z * inv_d, 1e-5), mp - 1.0) * sz
                    );
                }

                if (dist < f1) {
                    f3 = f2;
                    f2 = f1;
                    g2 = g1;
                    f1 = dist;
                    g1 = grad3;
                    best_id = h0w;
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

// Compatibility vector4 wrappers for Worley
vector4 sn_worley2D(const vector2 p; float time_w; int metric; float jitter; float minkowski_p) {
    sn_worley_res r = sn_worley2D_ex(p, time_w, metric, jitter, minkowski_p, 0);
    return SET4(r.f1, r.f2, r.f3, r.id);
}

vector4 sn_worley4D(const vector4 p; int metric; float jitter; float minkowski_p) {
    sn_worley_res r = sn_worley4D_ex(p, metric, jitter, minkowski_p, 0);
    return SET4(r.f1, r.f2, r.f3, r.id);
}

// Sparse Convolution Basis with Analytical Gradient
vector4 sn_sparse_conv4D_grad(const vector4 p; int is_2d; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    vector pf = set(p.x - float(pix), p.y - float(piy), p.z - float(piz));

    float sum = 0.0;
    float w_sum = 0.0;
    vector grad_sum = set(0.0, 0.0, 0.0);
    vector grad_w = set(0.0, 0.0, 0.0);

    int z_min = is_2d ? 0 : -1;
    int z_max = is_2d ? 0 : 1;

    for (int z = z_min; z <= z_max; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int hx = 0, hy = 0, hz = 0, hw = 0;
                sn_pcg4d(pix + x, piy + y, piz + z, 0, seed, hx, hy, hz, hw);
                float h0x = sn_u32_to_float(hx);
                float h0y = sn_u32_to_float(hy);
                float h0z = sn_u32_to_float(hz);
                float h0w = sn_u32_to_float(hw);

                vector pos = set(
                    float(x) + (0.5 + 0.45 * sin(h0x * SN_TAU + p.w * (0.5 + h0w * 0.5))),
                    float(y) + (0.5 + 0.45 * sin(h0y * SN_TAU + p.w * (0.5 + h0z * 0.5))),
                    float(z) + (0.5 + 0.45 * sin(h0z * SN_TAU + p.w * (0.5 + h0x * 0.5)))
                );
                if (is_2d) pos.z = 0.0;

                float amp = h0w * 2.0 - 1.0;
                vector d = pf - pos;
                if (is_2d) d.z = 0.0;

                float r2 = dot(d, d);
                if (r2 < 1.0) {
                    float one_minus_r2 = 1.0 - r2;
                    float filter = one_minus_r2 * one_minus_r2 * one_minus_r2;
                    vector d_filter = (-6.0 * one_minus_r2 * one_minus_r2) * d;

                    sum += amp * filter;
                    grad_sum += amp * d_filter;
                    w_sum += filter;
                    grad_w += d_filter;
                }
            }
        }
    }

    if (w_sum > 0.0001) {
        float val = (sum / w_sum) * 0.5 + 0.5;
        vector grad = 0.5 * (w_sum * grad_sum - sum * grad_w) / (w_sum * w_sum);
        return SET4(val, grad.x, grad.y, grad.z);
    }
    return SET4(0.5, 0.0, 0.0, 0.0);
}

// Procedural Gabor / Phasor Kernel with Independent 4D Hash Phase & Analytical Gradient
vector4 sn_gabor_grad(const vector p; const vector dir; float freq; float aniso; float time_w; int is_2d; int seed) {
    int pix = int(floor(p.x));
    int piy = int(floor(p.y));
    int piz = int(floor(p.z));
    vector pf = p - set(float(pix), float(piy), float(piz));

    float sum = 0.0;
    float total_w = 0.0;
    vector grad_sum = set(0.0, 0.0, 0.0);
    vector grad_w = set(0.0, 0.0, 0.0);

    vector udir = dir;
    if (is_2d) udir.z = 0.0;
    float dir_len = length(udir);
    udir = (dir_len > 1e-5) ? (udir / dir_len) : set(1.0, 0.0, 0.0);

    int z_min = is_2d ? 0 : -1;
    int z_max = is_2d ? 0 : 1;

    float k_gauss = -SN_PI * aniso;
    float k_wave  = SN_TAU * freq;

    for (int z = z_min; z <= z_max; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                int hx = 0, hy = 0, hz = 0, hw = 0;
                sn_pcg4d(pix + x, piy + y, piz + z, 0, seed, hx, hy, hz, hw);
                vector h_xyz = set(sn_u32_to_float(hx), sn_u32_to_float(hy), sn_u32_to_float(hz));
                float h_phase = sn_u32_to_float(hw);

                vector d = pf - (set(float(x), float(y), float(z)) + h_xyz);
                if (is_2d) d.z = 0.0;

                float r2 = dot(d, d);
                if (r2 < 1.0) {
                    float gaussian = exp(k_gauss * r2);
                    float theta = k_wave * dot(d, udir) + h_phase * SN_TAU + time_w;
                    float wave = cos(theta);
                    float swave = sin(theta);

                    vector dg = (2.0 * k_gauss * gaussian) * d;
                    vector dw = (-k_wave * swave) * udir;

                    sum += gaussian * wave;
                    grad_sum += dg * wave + gaussian * dw;
                    total_w += gaussian;
                    grad_w += dg;
                }
            }
        }
    }

    if (total_w > 0.0001) {
        float val = (sum / total_w) * 0.5 + 0.5;
        vector grad = 0.5 * (total_w * grad_sum - sum * grad_w) / (total_w * total_w);
        return SET4(val, grad.x, grad.y, grad.z);
    }
    return SET4(0.5, 0.0, 0.0, 0.0);
}

// Divergence-Free Curl Noise from 3D Potential Vector Field
vector4 sn_curl_noise3D(const vector4 p; int seed) {
    vector4 px = sn_perlin4D_grad(p, seed);
    vector4 py = sn_perlin4D_grad(p + SET4(31.41, 47.85, 12.79, 0.0), seed);
    vector4 pz = sn_perlin4D_grad(p + SET4(93.15, 15.73, 68.42, 0.0), seed);

    vector curl = set(
        pz.z - py.w,
        px.w - pz.y,
        py.y - px.z
    );
    float mag = length(curl);
    return SET4(clamp(mag * 0.5, 0.0, 1.0), curl.x, curl.y, curl.z);
}

// Divergence-Free Curl Noise from 2D Potential Scalar Field
vector4 sn_curl_noise2D(const vector4 p; int seed) {
    vector4 px = sn_perlin4D_grad(p, seed);
    vector curl = set(px.z, -px.y, 0.0);
    float mag = length(set(curl.x, curl.y));
    return SET4(clamp(mag * 0.7071, 0.0, 1.0), curl.x, curl.y, 0.0);
}

// ----------------------------------------------------------------------------
// 4. MASTER NOISE EVALUATOR (All 35 Distinct Algorithms + Analytical Gradients)
// ----------------------------------------------------------------------------

vector4 evaluate_soulnoise_id(
    int type;
    vector4 p_in;
    float octaves_f;
    float lacunarity;
    float gain;
    vector sub_offset;
    int metric;
    float jitter;
    float minkowski_p;
    float self_warp;
    vector gabor_dir;
    float gabor_aniso;
    int voronoi_mode;
    int is_2d;
    int seed;
    float filter_width;
    export float out_cell_id
) {
    out_cell_id = 0.0;
    vector4 p = p_in;

    // Pre-Domain Self-Warp
    if (self_warp > 0.0001) {
        vector wv = sn_perlin4D_vec3(p * 0.5, seed);
        if (is_2d) {
            p.x += wv.x * self_warp;
            p.y += wv.y * self_warp;
        } else {
            p.x += wv.x * self_warp;
            p.y += wv.y * self_warp;
            p.z += wv.z * self_warp;
        }
    }

    int max_oct = clamp(int(ceil(octaves_f)), 1, 16);
    float last_oct_weight = sn_fract(octaves_f);
    if (last_oct_weight < 0.0001) last_oct_weight = 1.0;

    // --- CATEGORY A: LATTICE & VALUE NOISES (Single-Octave) ---
    if (type == 0) { // 00: Standard Perlin
        vector4 ng = sn_perlin4D_grad(p, seed);
        if (is_2d) ng.w = 0.0;
        return SET4(ng.x * 0.5 + 0.5, ng.y * 0.5, ng.z * 0.5, ng.w * 0.5);
    }
    if (type == 1) { // 01: Box Noise (With Smooth Micro-Bevel Edge Gradient)
        float v = is_2d ? sn_hash21_seed(set(p.x, p.y), seed) : sn_hash41_seed(p, seed);
        out_cell_id = v;
        float bw = clamp(max(filter_width, 0.02), 0.005, 0.25);
        vector grad = set(0.0, 0.0, 0.0);
        if (is_2d) {
            vector2 pf = sn_fract2(set(p.x, p.y));
            float dx = min(pf.x, 1.0 - pf.x);
            float dy = min(pf.y, 1.0 - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(bw, 0.0, edge) * 0.5;
            float v_out = lerp(v, 0.0, bevel);
            if (edge > 0.0 && edge < bw) {
                float t = (bw - edge) / bw;
                float d_bevel = -(6.0 * t * (1.0 - t)) / bw * 0.5;
                float d_v = -v * d_bevel;
                if (dx <= dy) grad.x = d_v * ((pf.x < 0.5) ? 1.0 : -1.0);
                else          grad.y = d_v * ((pf.y < 0.5) ? 1.0 : -1.0);
            }
            return SET4(v_out, grad.x, grad.y, grad.z);
        } else {
            vector pf = sn_fract3(set(p.x, p.y, p.z));
            float dx = min(pf.x, 1.0 - pf.x);
            float dy = min(pf.y, 1.0 - pf.y);
            float dz = min(pf.z, 1.0 - pf.z);
            float edge = min(dx, min(dy, dz));
            float bevel = smoothstep(bw, 0.0, edge) * 0.5;
            float v_out = lerp(v, 0.0, bevel);
            if (edge > 0.0 && edge < bw) {
                float t = (bw - edge) / bw;
                float d_bevel = -(6.0 * t * (1.0 - t)) / bw * 0.5;
                float d_v = -v * d_bevel;
                if (dx <= dy && dx <= dz) grad.x = d_v * ((pf.x < 0.5) ? 1.0 : -1.0);
                else if (dy <= dz)        grad.y = d_v * ((pf.y < 0.5) ? 1.0 : -1.0);
                else                      grad.z = d_v * ((pf.z < 0.5) ? 1.0 : -1.0);
            }
            return SET4(v_out, grad.x, grad.y, grad.z);
        }
    }
    if (type == 2) { // 02: Mod Noise (Quantized with Beveled Cell Edges in 2D & 3D)
        float raw = is_2d ? sn_hash21_seed(set(p.x, p.y), seed) : sn_hash41_seed(p, seed);
        out_cell_id = raw;
        float v_base = floor(raw * 8.0) / 8.0;
        vector grad = set(0.0, 0.0, 0.0);
        if (is_2d) {
            vector2 pf = sn_fract2(set(p.x, p.y));
            float dx = min(pf.x, 1.0 - pf.x);
            float dy = min(pf.y, 1.0 - pf.y);
            float edge = min(dx, dy);
            float bevel = smoothstep(0.08, 0.0, edge) * 0.5;
            float v = lerp(v_base, 0.0, bevel);
            if (edge > 0.0 && edge < 0.08) {
                float t = (0.08 - edge) / 0.08;
                float d_bevel = -(6.0 * t * (1.0 - t)) / 0.08 * 0.5;
                float d_v = -v_base * d_bevel;
                if (dx <= dy) grad.x = d_v * ((pf.x < 0.5) ? 1.0 : -1.0);
                else          grad.y = d_v * ((pf.y < 0.5) ? 1.0 : -1.0);
            }
            return SET4(v, grad.x, grad.y, grad.z);
        } else {
            vector pf = sn_fract3(set(p.x, p.y, p.z));
            float dx = min(pf.x, 1.0 - pf.x);
            float dy = min(pf.y, 1.0 - pf.y);
            float dz = min(pf.z, 1.0 - pf.z);
            float edge = min(dx, min(dy, dz));
            float bevel = smoothstep(0.08, 0.0, edge) * 0.5;
            float v = lerp(v_base, 0.0, bevel);
            if (edge > 0.0 && edge < 0.08) {
                float t = (0.08 - edge) / 0.08;
                float d_bevel = -(6.0 * t * (1.0 - t)) / 0.08 * 0.5;
                float d_v = -v_base * d_bevel;
                if (dx <= dy && dx <= dz) grad.x = d_v * ((pf.x < 0.5) ? 1.0 : -1.0);
                else if (dy <= dz)        grad.y = d_v * ((pf.y < 0.5) ? 1.0 : -1.0);
                else                      grad.z = d_v * ((pf.z < 0.5) ? 1.0 : -1.0);
            }
            return SET4(v, grad.x, grad.y, grad.z);
        }
    }
    if (type == 3) { // 03: Cell Noise (Flat Cellular ID)
        sn_worley_res w = is_2d ? sn_worley2D_ex(set(p.x, p.y), p.w, metric, jitter, minkowski_p, seed)
                                : sn_worley4D_ex(p, metric, jitter, minkowski_p, seed);
        out_cell_id = w.id;
        return SET4(w.id, 0.0, 0.0, 0.0);
    }
    if (type == 4) { // 04: VL Noise (Variable Lacunarity)
        vector d = sn_perlin4D_vec3(p + SET4(4.2, 1.3, 8.7, 0.0), seed);
        vector4 off_p = p + SET4(d.x, d.y, is_2d ? 0.0 : d.z, 0.0);
        vector4 ng = sn_perlin4D_grad(off_p, seed);
        if (is_2d) ng.w = 0.0;
        return SET4(ng.x * 0.5 + 0.5, ng.y * 0.5, ng.z * 0.5, ng.w * 0.5);
    }

    // --- CATEGORY D: VORONOI & CELLULAR SUITE (Single Octave 24-27) ---
    if (type >= 24 && type <= 27) {
        sn_worley_res w = is_2d ? sn_worley2D_ex(set(p.x, p.y), p.w, metric, jitter, minkowski_p, seed)
                                : sn_worley4D_ex(p, metric, jitter, minkowski_p, seed);
        out_cell_id = w.id;
        float v = 0.0;
        vector grad = set(0.0, 0.0, 0.0);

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
                v = sn_smin_grad(w.f1, w.f2, 0.2, w.grad_f1, w.grad_f2, grad);
            } else if (voronoi_mode == 5) {
                v = w.id;
                grad = set(0.0, 0.0, 0.0);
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
            float edge = smoothstep(0.0, 0.15, diff);
            v = w.id * edge;
            if (diff > 0.0 && diff < 0.15) {
                float t = diff / 0.15;
                float d_edge = (6.0 * t * (1.0 - t)) / 0.15;
                grad = (w.id * d_edge) * (w.grad_f2 - w.grad_f1);
            }
        }
        if (is_2d) grad.z = 0.0;
        return SET4(clamp(v, 0.0, 1.0), grad.x, grad.y, grad.z);
    }

    // --- CATEGORY F: TECH-ART EXTENSIONS (33, 34) ---
    if (type == 33) { // 33: Gabor / Phasor Anisotropic
        vector4 g = sn_gabor_grad(set(p.x, p.y, p.z) * 2.0, gabor_dir, 2.0, max(gabor_aniso, 0.1), p.w, is_2d, seed);
        if (is_2d) g.w = 0.0;
        return SET4(g.x, g.y * 2.0, g.z * 2.0, g.w * 2.0);
    }
    if (type == 34) { // 34: Divergence-Free Curl Noise
        return is_2d ? sn_curl_noise2D(p, seed) : sn_curl_noise3D(p, seed);
    }

    // --- MULTI-OCTAVE CASCADES (Types 5..23, 28..32) ---
    float sum = 0.0;
    float amp = 0.5;
    float max_amp = 0.0;
    vector total_grad = set(0.0, 0.0, 0.0);
    vector4 cur_p = p;
    float weight = 1.0;
    float freq_scale = 1.0;

    for (int i = 0; i < 16; i++) {
        if (i >= max_oct) break;

        // Spectral Filter-Width Anti-Aliasing
        float aa_weight = 1.0;
        if (filter_width > 0.0) {
            aa_weight = smoothstep(0.5, 0.125, filter_width * freq_scale);
            if (aa_weight <= 0.0001) break;
        }

        float oct_mult = (i == max_oct - 1) ? last_oct_weight : 1.0;
        float cur_amp = amp * oct_mult * aa_weight;

        // Pattern-specific inter-octave coordinate modulation
        if (type == 22 && i > 0) { // 22: Zada (Isotropic 2D/3D Coordinate swirl)
            float angle = sum * SN_PI;
            float ca = cos(angle), sa = sin(angle);
            float zx = cur_p.x * ca - cur_p.y * sa;
            float zy = cur_p.x * sa + cur_p.y * ca;
            cur_p.x = zx;
            cur_p.y = zy;
            if (!is_2d) {
                float ca2 = cos(angle * 0.75), sa2 = sin(angle * 0.75);
                float z2y = cur_p.y * ca2 - cur_p.z * sa2;
                float z2z = cur_p.y * sa2 + cur_p.z * ca2;
                cur_p.y = z2y;
                cur_p.z = z2z;
            }
        }
        if (type == 13 || type == 9) { // 13: Luka / 09: Displaced Turbulence
            vector lw = sn_perlin4D_vec3(cur_p * 0.65 + SET4(13.1, 13.1, 13.1, 13.1), seed);
            cur_p.x += lw.x * 0.45;
            cur_p.y += lw.y * 0.45;
            if (!is_2d) cur_p.z += lw.z * 0.45;
        }
        if (type == 7) { // 07: Wavy Turbulence (simultaneous swizzle)
            if (is_2d) {
                float wx_t = sin(cur_p.y * SN_PI) * 0.25;
                float wy_t = sin(cur_p.x * SN_PI) * 0.25;
                cur_p.x += wx_t;
                cur_p.y += wy_t;
            } else {
                float wx_t = sin(cur_p.y * SN_PI) * 0.25;
                float wy_t = sin(cur_p.z * SN_PI) * 0.25;
                float wz_t = sin(cur_p.x * SN_PI) * 0.25;
                cur_p.x += wx_t;
                cur_p.y += wy_t;
                cur_p.z += wz_t;
            }
        }

        vector4 eval_p = cur_p;
        if (type == 30) { // 30: Fire (Upward advection & pinch without compounding cur_p.y)
            eval_p.y -= cur_p.w * 1.5;
            eval_p.x += sin(eval_p.y * 2.0) * 0.15;
            if (!is_2d) eval_p.z += cos(eval_p.y * 2.0) * 0.15;
        }

        vector4 ng = sn_perlin4D_grad(eval_p, seed);
        if (is_2d) ng.w = 0.0;

        vector ng_grad = set(ng.y, ng.z, ng.w);
        float n = ng.x;
        float sig = 0.0;
        vector d_sig = set(0.0, 0.0, 0.0);

        if (type == 5) { // 05: FBM
            sig = n * 0.5 + 0.5;
            d_sig = 0.5 * ng_grad;
        } else if (type == 6 || type == 7 || type == 9 || type == 15 || type == 30) { // 06,07,09,15,30: Turbulence / Dents / Fire
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            sig = abs(n);
            d_sig = sgn * ng_grad;
        } else if (type == 8) { // 08: Blistered Turbulence
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            float b = 1.0 - abs(n);
            float inner = b * b - 0.75;
            float sgn_inner = (inner >= 0.0) ? 1.0 : -1.0;
            sig = abs(inner);
            d_sig = (-2.0 * b * sgn * sgn_inner) * ng_grad;
        } else if (type == 10) { // 10: Ridged Multi Fractal
            float s = 1.0 - abs(n);
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            sig = s * s * weight;
            d_sig = (-2.0 * s * sgn * weight) * ng_grad;
            weight = clamp(sig * 2.0, 0.0, 1.0);
        } else if (type == 11) { // 11: Ober (Hybrid Multifractal)
            sig = (n + 0.7) * weight;
            d_sig = weight * ng_grad;
            weight = clamp(sig, 0.0, 1.0);
        } else if (type == 12) { // 12: Buya (Multiplicative Inverted Ridge)
            float s = 1.0 - abs(n);
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            sig = s * weight;
            d_sig = (-sgn * weight) * ng_grad;
            weight = clamp(weight * (1.0 - sig * 0.5), 0.0, 1.0);
        } else if (type == 13) { // 13: Luka
            float s = 1.0 - abs(n);
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            sig = s * s * weight;
            d_sig = (-2.0 * s * sgn * weight) * ng_grad;
            weight = clamp(sig * 2.0, 0.0, 1.0);
        } else if (type == 14) { // 14: StuPl (Stucco / Plastic)
            float s = 1.0 - abs(n);
            float sgn = (n >= 0.0) ? 1.0 : -1.0;
            sig = s * s * s;
            d_sig = (-3.0 * s * s * sgn) * ng_grad;
            cur_p.x += ng.y * 0.15;
            cur_p.y += ng.z * 0.15;
            if (!is_2d) cur_p.z += ng.w * 0.15;
        } else if (type == 16) { // 16: Hama (Terraced contours)
            float f_val = sn_fract(n * 2.5) * 2.0 - 1.0;
            float sgn_f = (f_val >= 0.0) ? 1.0 : -1.0;
            sig = abs(f_val);
            d_sig = (5.0 * sgn_f) * ng_grad;
        } else if (type == 17) { // 17: Naki (Organic cellular blob)
            sn_worley_res w = is_2d ? sn_worley2D_ex(set(cur_p.x, cur_p.y), cur_p.w, 0, jitter, 2.0, seed)
                                    : sn_worley4D_ex(cur_p, 0, jitter, 2.0, seed);
            if (i == 0) out_cell_id = w.id;
            float abs_n = abs(n);
            float sgn_n = (n >= 0.0) ? 1.0 : -1.0;
            vector grad_abs_n = sgn_n * ng_grad;
            sig = sn_smin_grad(w.f1, abs_n, 0.25, w.grad_f1, grad_abs_n, d_sig);
        } else if (type == 18) { // 18: Nutous (Brain coral convolutions)
            float z_coeff = is_2d ? 0.0 : 1.75;
            float phase_arg = cur_p.x * 2.0 + 3.5 * n + cur_p.y * 1.5 + cur_p.z * z_coeff;
            sig = 0.5 + 0.5 * sin(phase_arg);
            d_sig = (0.5 * cos(phase_arg)) * (3.5 * ng_grad + set(2.0, 1.5, z_coeff));
        } else if (type == 19) { // 19: Pezo (Sedimentary mesas)
            if ((i & 1) != 0) {
                sig = max(0.0, n);
                d_sig = (n > 0.0) ? ng_grad : set(0.0, 0.0, 0.0);
            } else {
                sig = n * 0.5 + 0.5;
                d_sig = 0.5 * ng_grad;
            }
        } else if (type == 20) { // 20: Poxo (Volcanic pumice)
            if (i == 0) {
                sig = n * 0.5 + 0.5;
                d_sig = 0.5 * ng_grad;
            } else {
                sig = -n * n * 0.6;
                d_sig = (-1.2 * n) * ng_grad;
            }
        } else if (type == 21 || type == 23 || type == 28) { // 21: Sema / 23: Cranal / 28: Displaced Voronoi
            sn_worley_res w = is_2d
                ? sn_worley2D_ex(set(cur_p.x + ng.y * 0.35, cur_p.y + ng.z * 0.35), cur_p.w, metric, jitter, minkowski_p, seed)
                : sn_worley4D_ex(cur_p + SET4(ng.y * 0.35, ng.z * 0.35, ng.w * 0.35, 0.0), metric, jitter, minkowski_p, seed);
            if (i == 0) out_cell_id = w.id;
            vector grad_diff = w.grad_f2 - w.grad_f1;
            if (type == 23) { // 23: Cranal
                float d = clamp(1.0 - (w.f2 - w.f1), 0.0, 1.0);
                sig = d * d * d * d;
                d_sig = (-4.0 * d * d * d) * grad_diff;
            } else { // 21: Sema / 28: Displaced Voronoi
                sig = w.f2 - w.f1;
                d_sig = grad_diff;
            }
        } else if (type == 22) { // 22: Zada
            sig = n * 0.5 + 0.5;
            d_sig = 0.5 * ng_grad;
        } else if (type == 29) { // 29: Sparse Convolution
            vector4 sc = sn_sparse_conv4D_grad(cur_p, is_2d, seed);
            sig = sc.x;
            d_sig = set(sc.y, sc.z, sc.w);
        } else if (type == 31) { // 31: Electric (Plasma filament)
            vector4 ng2 = sn_perlin4D_grad(cur_p + SET4(7.31, 2.95, 5.12, -cur_p.w * 2.0), seed);
            if (is_2d) ng2.w = 0.0;
            float diff = n - ng2.x;
            float sgn_d = (diff >= 0.0) ? 1.0 : -1.0;
            float denom = 1.0 + 40.0 * abs(diff);
            sig = 1.0 / denom;
            vector ng2_grad = set(ng2.y, ng2.z, ng2.w);
            d_sig = (-40.0 * sgn_d / (denom * denom)) * (ng_grad - ng2_grad);
        } else if (type == 32) { // 32: Gaseous (Isotropic 3D Curl-Advected Smoke)
            if (is_2d) {
                cur_p.x += -ng.z * 0.35;
                cur_p.y += ng.y * 0.35;
            } else {
                vector tangent = cross(ng_grad, set(ng.z, ng.w, ng.y));
                cur_p.x += tangent.x * 0.35;
                cur_p.y += tangent.y * 0.35;
                cur_p.z += tangent.z * 0.35;
            }
            sig = n * 0.5 + 0.5;
            d_sig = 0.5 * ng_grad;
        } else { // Fallback / Generic
            sig = n * 0.5 + 0.5;
            d_sig = 0.5 * ng_grad;
        }

        if (is_2d) d_sig.z = 0.0;

        sum += sig * cur_amp;
        total_grad += d_sig * cur_amp * freq_scale;
        max_amp += cur_amp;

        cur_p.x = cur_p.x * lacunarity + sub_offset.x;
        cur_p.y = cur_p.y * lacunarity + sub_offset.y;
        cur_p.z = cur_p.z * lacunarity + sub_offset.z;
        cur_p.w *= sqrt(max(lacunarity, 0.0001));
        amp *= gain;
        freq_scale *= lacunarity;
    }

    float inv_max = 1.0 / max(max_amp, 0.0001);
    float final_val = (max_amp > 0.0001) ? (sum * inv_max) : 0.0;
    vector final_grad = total_grad * inv_max;

    if (type == 15) { // 15: Dents cubic shaping with chain-rule derivative
        float clamped_v = clamp(final_val, 0.0, 1.0);
        final_grad *= (3.0 * clamped_v * clamped_v);
        final_val = clamped_v * clamped_v * clamped_v;
    }

    return SET4(clamp(final_val, 0.0, 1.0), final_grad.x, final_grad.y, final_grad.z);
}

// 16-Argument Overload (forwards to evaluate_soulnoise_id)
vector4 evaluate_soulnoise(
    int type;
    vector4 p_in;
    float octaves_f;
    float lacunarity;
    float gain;
    vector sub_offset;
    int metric;
    float jitter;
    float minkowski_p;
    float self_warp;
    vector gabor_dir;
    float gabor_aniso;
    int voronoi_mode;
    int is_2d;
    int seed;
    float filter_width
) {
    float dummy_id = 0.0;
    return evaluate_soulnoise_id(
        type, p_in, octaves_f, lacunarity, gain, sub_offset,
        metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
        voronoi_mode, is_2d, seed, filter_width, dummy_id
    );
}

// 14-Argument Backward-Compatible Overload Wrapper
vector4 evaluate_soulnoise(
    int type;
    vector4 p_in;
    float octaves_f;
    float lacunarity;
    float gain;
    vector sub_offset;
    int metric;
    float jitter;
    float minkowski_p;
    float self_warp;
    vector gabor_dir;
    float gabor_aniso;
    int voronoi_mode;
    int is_2d
) {
    return evaluate_soulnoise(
        type, p_in, octaves_f, lacunarity, gain, sub_offset,
        metric, jitter, minkowski_p, self_warp, gabor_dir, gabor_aniso,
        voronoi_mode, is_2d, 0, 0.0
    );
}

// ----------------------------------------------------------------------------
// 5. SOP PRODUCTION HELPERS (Dual-Rest Blending & Triplanar Projection)
// ----------------------------------------------------------------------------

// Dual-Rest Blending Helper (for deforming FLIP / Pyro / Cloth simulations)
vector4 sn_eval_dual_rest(
    int type;
    const vector rest1;
    const vector rest2;
    float rest_ratio;
    float time_w;
    float octaves_f;
    float lacunarity;
    float gain;
    vector sub_offset;
    int metric;
    float jitter;
    float minkowski_p;
    float self_warp;
    vector gabor_dir;
    float gabor_aniso;
    int voronoi_mode;
    int is_2d;
    int seed;
    float filter_width
) {
    float r = clamp(rest_ratio, 0.0, 1.0);
    if (r <= 0.0001) {
        return evaluate_soulnoise(
            type, SET4(rest1.x, rest1.y, rest1.z, time_w),
            octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
            self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width
        );
    }
    if (r >= 0.9999) {
        return evaluate_soulnoise(
            type, SET4(rest2.x, rest2.y, rest2.z, time_w),
            octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
            self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width
        );
    }
    vector4 ng0 = evaluate_soulnoise(
        type, SET4(rest1.x, rest1.y, rest1.z, time_w),
        octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
        self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width
    );
    vector4 ng1 = evaluate_soulnoise(
        type, SET4(rest2.x, rest2.y, rest2.z, time_w),
        octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
        self_warp, gabor_dir, gabor_aniso, voronoi_mode, is_2d, seed, filter_width
    );
    return lerp(ng0, ng1, r);
}

// Triplanar Projection Helper (UV-less 3D surface evaluation with analytical gradients)
vector4 sn_eval_triplanar(
    int type;
    const vector pos;
    const vector normal;
    float blend_sharpness;
    float time_w;
    float octaves_f;
    float lacunarity;
    float gain;
    vector sub_offset;
    int metric;
    float jitter;
    float minkowski_p;
    float self_warp;
    vector gabor_dir;
    float gabor_aniso;
    int voronoi_mode;
    int seed;
    float filter_width
) {
    vector n_abs = abs(normalize(normal));
    float sharp = max(blend_sharpness, 0.1);
    vector w = set(pow(n_abs.x, sharp), pow(n_abs.y, sharp), pow(n_abs.z, sharp));
    float w_sum = max(w.x + w.y + w.z, 1e-5);
    w /= w_sum;

    vector4 ng_x = SET4(0.0, 0.0, 0.0, 0.0);
    vector4 ng_y = SET4(0.0, 0.0, 0.0, 0.0);
    vector4 ng_z = SET4(0.0, 0.0, 0.0, 0.0);

    if (w.x > 0.001) {
        ng_x = evaluate_soulnoise(
            type, SET4(pos.y, pos.z, 0.0, time_w),
            octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
            self_warp, gabor_dir, gabor_aniso, voronoi_mode, 1, seed, filter_width
        );
    }
    if (w.y > 0.001) {
        ng_y = evaluate_soulnoise(
            type, SET4(pos.x, pos.z, 0.0, time_w),
            octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
            self_warp, gabor_dir, gabor_aniso, voronoi_mode, 1, seed, filter_width
        );
    }
    if (w.z > 0.001) {
        ng_z = evaluate_soulnoise(
            type, SET4(pos.x, pos.y, 0.0, time_w),
            octaves_f, lacunarity, gain, sub_offset, metric, jitter, minkowski_p,
            self_warp, gabor_dir, gabor_aniso, voronoi_mode, 1, seed, filter_width
        );
    }

    float val = ng_x.x * w.x + ng_y.x * w.y + ng_z.x * w.z;
    // Map 2D plane gradients (ng.y, ng.z) back to 3D axes
    vector grad = set(
        ng_y.y * w.y + ng_z.y * w.z,
        ng_x.y * w.x + ng_z.z * w.z,
        ng_x.z * w.x + ng_y.z * w.y
    );

    return SET4(val, grad.x, grad.y, grad.z);
}

// ----------------------------------------------------------------------------
// 6. SYNCHRONIZED PBR CHANNEL HELPERS (Color, Roughness, Metallic, Height)
// ----------------------------------------------------------------------------

int sn_wrap_mod(int v; int per) {
    int m = v % per;
    return (m < 0) ? (m + per) : m;
}

void sn_eval_pbr_maps(
    float val;
    const vector color1;
    const vector color2;
    float color_saturation;
    float color_brightness;
    float roughness_min;
    float roughness_max;
    int roughness_invert;
    float metallic_min;
    float metallic_max;
    int metallic_invert;
    float height_scale;
    float height_bias;
    int height_invert;
    export vector out_color;
    export float out_roughness;
    export float out_metallic;
    export float out_height
) {
    float t01 = clamp(val, 0.0, 1.0);
    vector c = lerp(color1, color2, t01);
    float luma = dot(c, set(0.2126, 0.7152, 0.0722));
    out_color = max(lerp(set(luma, luma, luma), c, max(color_saturation, 0.0)) * max(color_brightness, 0.0), set(0.0, 0.0, 0.0));

    float r01 = (roughness_invert != 0) ? (1.0 - t01) : t01;
    out_roughness = clamp(lerp(roughness_min, roughness_max, r01), 0.0, 1.0);

    float m01 = (metallic_invert != 0) ? (1.0 - t01) : t01;
    out_metallic = clamp(lerp(metallic_min, metallic_max, m01), 0.0, 1.0);

    float h0 = (height_invert != 0) ? (1.0 - val) : val;
    out_height = h0 * height_scale + height_bias;
}

#endif // __SOULNOISE_CORE_VEX_H__
