#include <metal_stdlib>
using namespace metal;

// Must match TWParams layout in temporal_warp.mm and temporal_denoise.py (all 4-byte aligned).
struct TWParams {
    int width;
    int height;
    int dt;                 // signed frame offset from center (e.g. -2, -1, +1, +2)
    int step_index;         // 1-based chain step (1 for |dt|==1, 2 for |dt|==2, ...)
    int direction;          // -1 = backward (to prev), +1 = forward (to next)
    int vector_convention;  // 0 = blender top-down EXR (+vx,-vy / -vz,+vw), 1 = raw (+vx,+vy / +vz,+vw)
    int interp_mode;        // 0 = catmull-rom (2x2 clamped), 1 = bilinear
    int tonemap_mode;       // 0 = none, 1 = reinhard, 2 = log, 3 = karis
    int demodulate;         // 0/1
    int variance_reject;    // 0/1 soft weight penalty outside gamma*sigma
    int has_vector;         // 0/1
    int has_bwd_motion;     // 0/1 (Cycles Denoising Backward Motion XYZ)
    int has_depth;          // 0/1
    int has_albedo;         // 0/1
    int has_normal;         // 0/1
    int has_obj_id;         // 0/1
    int use_obj_id;         // 0/1
    int total_neighbors;    // number of neighbor frames in active window
    int has_roughness;      // 0/1 (Cycles Denoising Roughness)
    int has_spec_luma;      // 0/1 (scalar luminance of Cycles Denoising Specular Albedo)
    int energy_preserve;    // 0/1 unbiased pre-oidn accumulation + firefly-only clamping
    int is_pre_oidn;        // 0/1 (1 = pre-oidn noisy MC mode, 0 = hybrid)
    int gloss_protect;      // 0/1 protect low-roughness specular/puddle reflections
    int smooth_sss_protect; // 0/1 noise-decorrelating nearest resampling on smooth curved SSS/matte surfaces

    float vector_scale;
    float demod_eps;
    float temporal_sigma;
    float fb_abs_thresh;
    float fb_rel_thresh;
    float normal_power;
    float depth_thresh;
    float albedo_thresh;
    float gamma;
    float sky_gamma;
    float tonemap_knee;
    float stat_knee;
    float sky_weight;
    float volume_weight;
    float reject_eps;
    float firefly_gamma;       // extreme outlier clamp multiplier when energy_preserve=1 in pre-oidn
    float gloss_rough_thresh;  // roughness threshold for specular reflection protection (e.g. 0.25)
    float gloss_gamma;         // tightened variance clamp on low-roughness specular surfaces
    float gloss_weight_cut;    // baseline parallax weight cut on moving low-roughness specular surfaces
    float streak_speed_thresh; // px/frame threshold for fast thin bright/dark streak rejection
    float streak_contrast;     // luminance contrast multiplier for fast thin streak rejection
    float sss_smooth_weight;   // gentle temporal weight cap on smooth curved SSS/matte surfaces
    float rough_thresh;        // roughness consistency sigma across puddle/material boundaries
    float _pad0;
};
static_assert(sizeof(TWParams) == 192, "TWParams size must stay aligned with temporal_warp.mm and Python ctypes (192 B)");

struct CenterStats {
    float4 mu_var_y;     // xyz = YCoCg mean (in log-compressed space), w = local depth slope slack
    float4 sigma_flags;  // xyz = YCoCg std (in log-compressed space),  w = pixel class (0=surface, 1=volume, 2=sky)
    float4 accum_rgba;   // rgb = weighted sum in accum space, a = weighted alpha
    float4 accum_meta;   // x = sum_w (accum space), y = sum_w_sq (geom/eff), z = sum_geom_w, w = rejected_count
    float4 aux_flags;    // x = gloss_t [0..1], y = smooth_surf [0..1], z = center demod luma, w = 3x3 mean demod luma
};
static_assert(sizeof(CenterStats) == 80, "CenterStats size must stay 5 x float4 (80 B)");

inline float calc_luma(float3 c) {
    return max(0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z, 0.0f);
}

inline float smoothstep01(float t) {
    float u = clamp(t, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

inline float3 safe_rgb(float3 c) {
    return float3(
        isfinite(c.x) ? c.x : 0.0f,
        isfinite(c.y) ? c.y : 0.0f,
        isfinite(c.z) ? c.z : 0.0f
    );
}

inline float3 rgb_to_ycocg(float3 c) {
    float co = c.x - c.z;
    float t  = c.z + 0.5f * co;
    float cg = c.y - t;
    float y  = t + 0.5f * cg;
    return float3(y, co, cg);
}

inline float3 ycocg_to_rgb(float3 ycc) {
    float t = ycc.x - 0.5f * ycc.z;
    float g = ycc.z + t;
    float b = t - 0.5f * ycc.y;
    float r = b + ycc.y;
    return float3(r, g, b);
}

inline float3 log_compress(float3 c, float knee) {
    float inv_k = 1.0f / max(knee, 1e-4f);
    return float3(
        copysign(log(1.0f + fabs(c.x) * inv_k), c.x),
        copysign(log(1.0f + fabs(c.y) * inv_k), c.y),
        copysign(log(1.0f + fabs(c.z) * inv_k), c.z)
    );
}

inline float3 log_decompress(float3 c, float knee) {
    float k = max(knee, 1e-4f);
    return float3(
        copysign(k * (exp(min(fabs(c.x), 16.0f)) - 1.0f), c.x),
        copysign(k * (exp(min(fabs(c.y), 16.0f)) - 1.0f), c.y),
        copysign(k * (exp(min(fabs(c.z), 16.0f)) - 1.0f), c.z)
    );
}

inline float3 tonemap_fwd(float3 c, int mode, float knee) {
    float k = max(knee, 1e-4f);
    if (mode == 1) { // reinhard
        float l = calc_luma(c);
        return c / (1.0f + l / k);
    } else if (mode == 2) { // log
        return log_compress(c, k);
    }
    return c; // none or karis (linear)
}

inline float3 tonemap_inv(float3 c, int mode, float knee) {
    float k = max(knee, 1e-4f);
    if (mode == 1) { // reinhard
        float l = calc_luma(c);
        return c / max(1.0f - l / k, 1e-5f);
    } else if (mode == 2) { // log
        return log_decompress(c, k);
    }
    return c;
}

inline float karis_weight(float3 c, float knee) {
    float l = calc_luma(c);
    return 1.0f / (1.0f + l / max(knee, 1e-4f));
}

// Unbiased extreme-firefly Huber damper for energy-preserving pre-oidn mode:
// strictly 1.0 for normal MC radiance variance (no Jensen downward bias), smoothly
// rolls off only extreme stochastic super-fireflies far above both knee and local mean.
inline float firefly_huber_weight(float3 c, float l_mu, float knee) {
    float l = calc_luma(c);
    float thresh = max(max(knee, 1e-4f) * 8.0f, 12.0f * max(l_mu, 0.25f));
    if (l <= thresh) {
        return 1.0f;
    }
    return 1.0f / (1.0f + (l - thresh) / max(thresh, 1.0f));
}

inline bool is_sky_depth(float z) {
    return (!isfinite(z)) || (z <= 0.0f) || (z >= 1e9f);
}

inline float4 fetch_rgba(device const float *buf, int x, int y, int w, int h) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    int off = (cy * w + cx) * 4;
    return float4(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
}

inline float3 fetch_rgb(device const float *buf, int x, int y, int w, int h) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    int off = (cy * w + cx) * 3;
    return float3(buf[off], buf[off + 1], buf[off + 2]);
}

inline float fetch_f1(device const float *buf, int x, int y, int w, int h) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    return buf[cy * w + cx];
}

inline float sample_f1_bilinear(device const float *buf, float u, float v, int w, int h) {
    int ix = int(floor(u));
    int iy = int(floor(v));
    float fx = u - float(ix);
    float fy = v - float(iy);
    float v00 = fetch_f1(buf, ix,     iy,     w, h);
    float v10 = fetch_f1(buf, ix + 1, iy,     w, h);
    float v01 = fetch_f1(buf, ix,     iy + 1, w, h);
    float v11 = fetch_f1(buf, ix + 1, iy + 1, w, h);
    v00 = isfinite(v00) ? v00 : 0.0f;
    v10 = isfinite(v10) ? v10 : 0.0f;
    v01 = isfinite(v01) ? v01 : 0.0f;
    v11 = isfinite(v11) ? v11 : 0.0f;
    return v00 * ((1.0f - fx) * (1.0f - fy))
         + v10 * (fx * (1.0f - fy))
         + v01 * ((1.0f - fx) * fy)
         + v11 * (fx * fy);
}

inline float3 demod_color(float3 c, float3 alb, int do_demod, int has_alb, float eps) {
    if (do_demod == 0 || has_alb == 0) {
        return c;
    }
    float3 denom = max(safe_rgb(alb), float3(0.0f)) + float3(eps);
    return c / denom;
}

inline float3 remod_color(float3 c, float3 alb, int do_demod, int has_alb, float eps) {
    if (do_demod == 0 || has_alb == 0) {
        return c;
    }
    float3 denom = max(safe_rgb(alb), float3(0.0f)) + float3(eps);
    return c * denom;
}

inline float fetch_demod_luma(device const float *color_buf,
                              device const float *albedo_buf,
                              int x, int y,
                              constant TWParams &p) {
    float3 c = safe_rgb(fetch_rgba(color_buf, x, y, p.width, p.height).xyz);
    if (p.demodulate != 0 && p.has_albedo != 0) {
        c = demod_color(c, fetch_rgb(albedo_buf, x, y, p.width, p.height), 1, 1, p.demod_eps);
    }
    return calc_luma(c);
}

// Detects an oriented 1-px bright line/streak through (x, y) (vertical, horizontal, or diagonal):
// true when one opposing neighbor pair is >= 0.65*l0 while its perpendicular pair is <= 0.35*l0.
// Rejects untracked falling rain streaks/sparks without triggering on heavy CV~1 MC haze noise.
inline bool is_oriented_bright_streak(device const float *color_buf,
                                      device const float *albedo_buf,
                                      int x, int y, float l0,
                                      constant TWParams &p) {
    float hi = 0.65f * l0;
    float lo = 0.35f * l0;
    float lu = fetch_demod_luma(color_buf, albedo_buf, x, y - 1, p);
    float ld = fetch_demod_luma(color_buf, albedo_buf, x, y + 1, p);
    float ll = fetch_demod_luma(color_buf, albedo_buf, x - 1, y, p);
    float lr = fetch_demod_luma(color_buf, albedo_buf, x + 1, y, p);
    if ((min(lu, ld) >= hi && max(ll, lr) <= lo) ||
        (min(ll, lr) >= hi && max(lu, ld) <= lo)) {
        return true;
    }
    float lul = fetch_demod_luma(color_buf, albedo_buf, x - 1, y - 1, p);
    float ldr = fetch_demod_luma(color_buf, albedo_buf, x + 1, y + 1, p);
    float lur = fetch_demod_luma(color_buf, albedo_buf, x + 1, y - 1, p);
    float ldl = fetch_demod_luma(color_buf, albedo_buf, x - 1, y + 1, p);
    return (min(lul, ldr) >= hi && max(lur, ldl) <= lo) ||
           (min(lur, ldl) >= hi && max(lul, ldr) <= lo);
}

inline float4 sample_demod_nearest(device const float *color_buf,
                                   device const float *albedo_buf,
                                   float u, float v,
                                   constant TWParams &p) {
    int nx = clamp(int(rint(u)), 0, p.width - 1);
    int ny = clamp(int(rint(v)), 0, p.height - 1);
    float4 c = fetch_rgba(color_buf, nx, ny, p.width, p.height);
    float3 r = safe_rgb(c.xyz);
    if (p.demodulate != 0 && p.has_albedo != 0) {
        r = demod_color(r, fetch_rgb(albedo_buf, nx, ny, p.width, p.height), 1, 1, p.demod_eps);
    }
    return float4(r, isfinite(c.w) ? c.w : 1.0f);
}

inline float4 sample_demod_bilinear(device const float *color_buf,
                                    device const float *albedo_buf,
                                    float u, float v,
                                    constant TWParams &p) {
    int ix = int(floor(u));
    int iy = int(floor(v));
    float fx = u - float(ix);
    float fy = v - float(iy);

    float4 c00 = fetch_rgba(color_buf, ix,     iy,     p.width, p.height);
    float4 c10 = fetch_rgba(color_buf, ix + 1, iy,     p.width, p.height);
    float4 c01 = fetch_rgba(color_buf, ix,     iy + 1, p.width, p.height);
    float4 c11 = fetch_rgba(color_buf, ix + 1, iy + 1, p.width, p.height);

    float3 r00 = safe_rgb(c00.xyz);
    float3 r10 = safe_rgb(c10.xyz);
    float3 r01 = safe_rgb(c01.xyz);
    float3 r11 = safe_rgb(c11.xyz);

    if (p.demodulate != 0 && p.has_albedo != 0) {
        r00 = demod_color(r00, fetch_rgb(albedo_buf, ix,     iy,     p.width, p.height), 1, 1, p.demod_eps);
        r10 = demod_color(r10, fetch_rgb(albedo_buf, ix + 1, iy,     p.width, p.height), 1, 1, p.demod_eps);
        r01 = demod_color(r01, fetch_rgb(albedo_buf, ix,     iy + 1, p.width, p.height), 1, 1, p.demod_eps);
        r11 = demod_color(r11, fetch_rgb(albedo_buf, ix + 1, iy + 1, p.width, p.height), 1, 1, p.demod_eps);
    }

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    float3 rgb = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
    float a = c00.w * w00 + c10.w * w10 + c01.w * w01 + c11.w * w11;
    return float4(rgb, isfinite(a) ? a : 1.0f);
}

inline void catmull_rom_weights(float t, thread float w[4]) {
    float t2 = t * t;
    float t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] =  1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] =  0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

inline float4 sample_demod_catmull_rom(device const float *color_buf,
                                       device const float *albedo_buf,
                                       float u, float v,
                                       constant TWParams &p) {
    int ix = int(floor(u));
    int iy = int(floor(v));
    float fx = u - float(ix);
    float fy = v - float(iy);

    // Fast path for exact integer pixel alignment.
    if (fabs(fx) < 1e-4f && fabs(fy) < 1e-4f) {
        float4 c = fetch_rgba(color_buf, ix, iy, p.width, p.height);
        float3 r = safe_rgb(c.xyz);
        if (p.demodulate != 0 && p.has_albedo != 0) {
            r = demod_color(r, fetch_rgb(albedo_buf, ix, iy, p.width, p.height), 1, 1, p.demod_eps);
        }
        return float4(r, isfinite(c.w) ? c.w : 1.0f);
    }

    float wx[4], wy[4];
    catmull_rom_weights(fx, wx);
    catmull_rom_weights(fy, wy);

    float3 sum_rgb = float3(0.0f);
    float sum_a = 0.0f;
    float3 min2 = float3( 1e30f);
    float3 max2 = float3(-1e30f);
    float mina =  1e30f;
    float maxa = -1e30f;

    for (int j = 0; j < 4; ++j) {
        int sy = iy + j - 1;
        float3 row_rgb = float3(0.0f);
        float row_a = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int sx = ix + i - 1;
            float4 c = fetch_rgba(color_buf, sx, sy, p.width, p.height);
            float3 r = safe_rgb(c.xyz);
            float a = isfinite(c.w) ? c.w : 1.0f;
            if (p.demodulate != 0 && p.has_albedo != 0) {
                r = demod_color(r, fetch_rgb(albedo_buf, sx, sy, p.width, p.height), 1, 1, p.demod_eps);
            }
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                min2 = min(min2, r);
                max2 = max(max2, r);
                mina = min(mina, a);
                maxa = max(maxa, a);
            }
            row_rgb += r * wx[i];
            row_a   += a * wx[i];
        }
        sum_rgb += row_rgb * wy[j];
        sum_a   += row_a   * wy[j];
    }

    // Strict anti-ringing 2x2 footprint clamp: guarantees no negative undershoot or firefly halo.
    return float4(clamp(sum_rgb, min2, max2), clamp(sum_a, mina, maxa));
}

inline float3 sample_rgb_bilinear(device const float *buf, float u, float v, int w, int h) {
    int ix = int(floor(u));
    int iy = int(floor(v));
    float fx = u - float(ix);
    float fy = v - float(iy);
    float3 c00 = safe_rgb(fetch_rgb(buf, ix,     iy,     w, h));
    float3 c10 = safe_rgb(fetch_rgb(buf, ix + 1, iy,     w, h));
    float3 c01 = safe_rgb(fetch_rgb(buf, ix,     iy + 1, w, h));
    float3 c11 = safe_rgb(fetch_rgb(buf, ix + 1, iy + 1, w, h));
    return c00 * ((1.0f - fx) * (1.0f - fy))
         + c10 * (fx * (1.0f - fy))
         + c01 * ((1.0f - fx) * fy)
         + c11 * (fx * fy);
}

// Converts raw 4-channel vector pass sample into OIIO top-down pixel displacement.
// dir < 0 => to_prev (frame s -> s-1); dir > 0 => to_next (frame s -> s+1).
// Verified against Cycles camera.h:659-662 + openexr_api.cpp:1279-1280:
//   Vector.xy = motion_pre - motion_center  (Cycles bottom-up) => top-down to_prev = (+vx, -vy)
//   Vector.zw = motion_center - motion_post (Cycles bottom-up) => top-down to_next = (-vz, +vw)
inline float2 decode_motion(float4 v, int dir, int conv, float scale) {
    float2 d;
    if (conv == 0) {
        d = (dir < 0) ? float2(v.x, -v.y) : float2(-v.z, v.w);
    } else {
        d = (dir < 0) ? float2(v.x, v.y) : float2(v.z, v.w);
    }
    if (!isfinite(d.x) || !isfinite(d.y)) {
        return float2(0.0f);
    }
    return d * scale;
}

inline float2 sample_motion_bilinear(device const float *vec_buf,
                                     float u, float v,
                                     int w, int h,
                                     int dir, int conv, float scale) {
    int ix = int(floor(u));
    int iy = int(floor(v));
    float fx = u - float(ix);
    float fy = v - float(iy);
    float2 m00 = decode_motion(fetch_rgba(vec_buf, ix,     iy,     w, h), dir, conv, scale);
    float2 m10 = decode_motion(fetch_rgba(vec_buf, ix + 1, iy,     w, h), dir, conv, scale);
    float2 m01 = decode_motion(fetch_rgba(vec_buf, ix,     iy + 1, w, h), dir, conv, scale);
    float2 m11 = decode_motion(fetch_rgba(vec_buf, ix + 1, iy + 1, w, h), dir, conv, scale);
    return m00 * ((1.0f - fx) * (1.0f - fy))
         + m10 * (fx * (1.0f - fy))
         + m01 * ((1.0f - fx) * fy)
         + m11 * (fx * fy);
}

kernel void init_center_accum(
    device const float *color_t      [[buffer(0)]],
    device const float *albedo_t     [[buffer(1)]],
    device const float *normal_t     [[buffer(2)]],
    device const float *depth_t      [[buffer(3)]],
    device const float *roughness_t  [[buffer(4)]],
    device const float *spec_luma_t  [[buffer(5)]],
    device CenterStats *stats_out    [[buffer(6)]],
    constant TWParams  &p            [[buffer(7)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) return;

    int idx = y * p.width + x;

    // 3x3 spatial mean and std in log-compressed YCoCg (of demodulated radiance if enabled),
    // plus 3x3 mean linear demodulated luminance for firefly & streak guards.
    float3 m1 = float3(0.0f);
    float3 m2 = float3(0.0f);
    float l_sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 c = safe_rgb(fetch_rgba(color_t, x + dx, y + dy, p.width, p.height).xyz);
            if (p.demodulate != 0 && p.has_albedo != 0) {
                float3 a = fetch_rgb(albedo_t, x + dx, y + dy, p.width, p.height);
                c = demod_color(c, a, 1, 1, p.demod_eps);
            }
            l_sum += calc_luma(c);
            float3 ycc = rgb_to_ycocg(log_compress(c, p.stat_knee));
            m1 += ycc;
            m2 += ycc * ycc;
        }
    }
    float3 mu = m1 / 9.0f;
    float3 var = max(m2 / 9.0f - mu * mu, float3(0.0f));
    float3 sig = max(sqrt(var), float3(1e-4f));
    float l_mu = l_sum / 9.0f;

    // Pixel classification: 0=surface, 1=volume/no-normal, 2=sky.
    float pclass = 0.0f;
    float slope_slack = 0.0f;
    float zc = 0.0f;
    if (p.has_depth != 0) {
        zc = fetch_f1(depth_t, x, y, p.width, p.height);
        if (is_sky_depth(zc)) {
            pclass = 2.0f;
        } else {
            float zl = fetch_f1(depth_t, x - 1, y, p.width, p.height);
            float zr = fetch_f1(depth_t, x + 1, y, p.width, p.height);
            float zu = fetch_f1(depth_t, x, y - 1, p.width, p.height);
            float zd = fetch_f1(depth_t, x, y + 1, p.width, p.height);
            float dl = is_sky_depth(zl) ? 1e30f : fabs(zc - zl);
            float dr = is_sky_depth(zr) ? 1e30f : fabs(zr - zc);
            float du = is_sky_depth(zu) ? 1e30f : fabs(zc - zu);
            float dd = is_sky_depth(zd) ? 1e30f : fabs(zd - zc);
            float dzx = min(dl, dr);
            float dzy = min(du, dd);
            if (dzx > 1e20f) dzx = 0.0f;
            if (dzy > 1e20f) dzy = 0.0f;
            slope_slack = min(sqrt(dzx * dzx + dzy * dzy) * 1.5f, 0.15f * zc);
        }
    }
    if (pclass < 1.5f && p.has_normal != 0) {
        float3 nt = safe_rgb(fetch_rgb(normal_t, x, y, p.width, p.height));
        if (length(nt) < 1e-3f) {
            pclass = (p.has_depth != 0) ? 1.0f : 2.0f;
        }
    }

    // Low-roughness specular reflection factor (wet puddles, mirrors, glass, dew drops).
    // Requires significant specular albedo when available so roughness==0 empty/smoke pixels stay 0.
    float gloss_t = 0.0f;
    if (p.gloss_protect != 0 && p.has_roughness != 0 && pclass < 0.5f) {
        float rt = fetch_f1(roughness_t, x, y, p.width, p.height);
        rt = isfinite(rt) ? clamp(rt, 0.0f, 1.0f) : 1.0f;
        float r_fac = smoothstep01((p.gloss_rough_thresh - rt) / max(p.gloss_rough_thresh, 1e-3f));
        float s_fac = 1.0f;
        if (p.has_spec_luma != 0) {
            float sl = fetch_f1(spec_luma_t, x, y, p.width, p.height);
            sl = isfinite(sl) ? max(sl, 0.0f) : 0.0f;
            s_fac = clamp((sl - 0.015f) / 0.085f, 0.0f, 1.0f);
        }
        gloss_t = r_fac * s_fac;
    }

    // Smooth low-texture curved/matte surface factor (e.g. SSS mushroom caps/stems, bokeh):
    // avoids subpixel Catmull-Rom/bilinear noise correlation that causes OIDN worm/brush-stroke texture.
    float smooth_surf = 0.0f;
    if (p.smooth_sss_protect != 0 && p.is_pre_oidn != 0 && pclass < 0.5f && (p.has_albedo != 0 || p.has_normal != 0)) {
        float r_smooth = 1.0f;
        if (p.has_roughness != 0) {
            float rt = fetch_f1(roughness_t, x, y, p.width, p.height);
            rt = isfinite(rt) ? clamp(rt, 0.0f, 1.0f) : 1.0f;
            r_smooth = clamp((rt - 0.30f) / 0.20f, 0.0f, 1.0f);
        }
        const int ox[4] = {-1, 1, 0, 0};
        const int oy[4] = {0, 0, -1, 1};
        float f_alb = 1.0f;
        if (p.has_albedo != 0) {
            float3 ac = max(safe_rgb(fetch_rgb(albedo_t, x, y, p.width, p.height)), float3(0.0f));
            float alc = calc_luma(ac) + 0.15f;
            float ag = 0.0f;
            for (int k = 0; k < 4; ++k) {
                float3 an = max(safe_rgb(fetch_rgb(albedo_t, x + ox[k], y + oy[k], p.width, p.height)), float3(0.0f));
                ag = max(ag, length(an - ac) / alc);
            }
            f_alb = clamp((0.10f - ag) / 0.06f, 0.0f, 1.0f);
        }
        float f_nrm = 1.0f;
        if (p.has_normal != 0) {
            float3 nc = safe_rgb(fetch_rgb(normal_t, x, y, p.width, p.height));
            float lnc = length(nc);
            if (lnc > 1e-3f) {
                float3 ncu = nc / lnc;
                float nd = 1.0f;
                for (int k = 0; k < 4; ++k) {
                    float3 nn = safe_rgb(fetch_rgb(normal_t, x + ox[k], y + oy[k], p.width, p.height));
                    float lnn = length(nn);
                    float d = (lnn > 1e-3f) ? dot(nn / lnn, ncu) : 0.0f;
                    nd = min(nd, d);
                }
                f_nrm = clamp((nd - 0.85f) / 0.10f, 0.0f, 1.0f);
            } else {
                f_nrm = 0.0f;
            }
        }
        float f_z = 1.0f;
        if (p.has_depth != 0) {
            float zg = 0.0f;
            float zdenom = max(zc, 1e-3f);
            for (int k = 0; k < 4; ++k) {
                float zn = fetch_f1(depth_t, x + ox[k], y + oy[k], p.width, p.height);
                float dz = is_sky_depth(zn) ? 1.0f : fabs(zn - zc) / zdenom;
                zg = max(zg, dz);
            }
            f_z = clamp((0.05f - zg) / 0.03f, 0.0f, 1.0f);
        }
        smooth_surf = r_smooth * f_alb * f_nrm * f_z;
    }

    float4 c0 = fetch_rgba(color_t, x, y, p.width, p.height);
    float3 r0 = safe_rgb(c0.xyz);
    float a0 = isfinite(c0.w) ? c0.w : 1.0f;
    if (p.demodulate != 0 && p.has_albedo != 0) {
        r0 = demod_color(r0, fetch_rgb(albedo_t, x, y, p.width, p.height), 1, 1, p.demod_eps);
    }
    float l0 = calc_luma(r0);

    float w0 = 1.0f;
    float3 acc_rgb;
    if (p.tonemap_mode == 3) { // karis (debiased Huber firefly guard when energy_preserve in pre-oidn)
        w0 = (p.energy_preserve != 0 && p.is_pre_oidn != 0)
            ? firefly_huber_weight(r0, l_mu, p.tonemap_knee)
            : karis_weight(r0, p.tonemap_knee);
        acc_rgb = r0 * w0;
    } else {
        acc_rgb = tonemap_fwd(r0, p.tonemap_mode, p.tonemap_knee);
    }

    CenterStats st;
    st.mu_var_y    = float4(mu, slope_slack);
    st.sigma_flags = float4(sig, pclass);
    st.accum_rgba  = float4(acc_rgb, a0 * w0);
    st.accum_meta  = float4(w0, 1.0f, 1.0f, 0.0f);
    st.aux_flags   = float4(gloss_t, smooth_surf, l0, l_mu);
    stats_out[idx] = st;
}

// Chained coord representation: float4(u, v, max_fb_err_norm, valid_flag_0_or_1)
kernel void chain_motion_step(
    device const float4      *coord_in     [[buffer(0)]],
    device const float       *vec_src      [[buffer(1)]],
    device const float       *vec_dst      [[buffer(2)]],
    device const float       *bwd_src      [[buffer(3)]],
    device const CenterStats *stats        [[buffer(4)]],
    device float4            *coord_out    [[buffer(5)]],
    constant TWParams        &p            [[buffer(6)]],
    uint2 gid                              [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) return;

    int idx = y * p.width + x;
    float u, v, prev_err;
    if (p.step_index == 1) {
        u = float(x);
        v = float(y);
        prev_err = 0.0f;
    } else {
        float4 prev = coord_in[idx];
        if (prev.w < 0.5f) {
            coord_out[idx] = float4(-1.0f, -1.0f, 1e9f, 0.0f);
            return;
        }
        u = prev.x;
        v = prev.y;
        prev_err = prev.z;
    }

    float pclass = stats[idx].sigma_flags.w;
    float2 mv = float2(0.0f);
    float step_err_norm = 0.0f;

    if (p.has_vector != 0) {
        if (pclass > 1.5f && p.direction < 0 && p.has_bwd_motion != 0) {
            // Sky pixel: Cycles PASS_MOTION is (0,0,0,0) on sky; use Denoising Backward Motion if present.
            float3 bm = (p.step_index == 1)
                ? safe_rgb(fetch_rgb(bwd_src, x, y, p.width, p.height))
                : sample_rgb_bilinear(bwd_src, u, v, p.width, p.height);
            mv = (p.vector_convention == 0) ? float2(bm.x, -bm.y) : float2(bm.x, bm.y);
            mv *= p.vector_scale;
        } else {
            mv = (p.step_index == 1)
                ? decode_motion(fetch_rgba(vec_src, x, y, p.width, p.height),
                                p.direction, p.vector_convention, p.vector_scale)
                : sample_motion_bilinear(vec_src, u, v, p.width, p.height,
                                         p.direction, p.vector_convention, p.vector_scale);
        }

        float nu = u + mv.x;
        float nv = v + mv.y;

        if (!isfinite(nu) || !isfinite(nv) ||
            nu < -0.5f || nv < -0.5f ||
            nu > float(p.width) - 0.5f || nv > float(p.height) - 0.5f) {
            coord_out[idx] = float4(nu, nv, 1e9f, 0.0f);
            return;
        }

        nu = clamp(nu, 0.0f, float(p.width - 1));
        nv = clamp(nv, 0.0f, float(p.height - 1));

        // Forward-backward consistency on surface/volume pixels (skip for sky using bwd-only pass).
        if (pclass < 1.5f) {
            float2 mv_ret = sample_motion_bilinear(vec_dst, nu, nv, p.width, p.height,
                                                   -p.direction, p.vector_convention, p.vector_scale);
            float fb_err = length(mv + mv_ret);
            float speed = max(length(mv), length(mv_ret));
            float sigma_fb = max(p.fb_abs_thresh + p.fb_rel_thresh * speed, 1e-3f);
            step_err_norm = fb_err / sigma_fb;
            if (step_err_norm > 3.5f) {
                coord_out[idx] = float4(nu, nv, step_err_norm, 0.0f);
                return;
            }
        }

        coord_out[idx] = float4(nu, nv, max(prev_err, step_err_norm), 1.0f);
    } else if (p.direction < 0 && p.has_bwd_motion != 0) {
        // Fallback when only Denoising Backward Motion exists (one-sided backward reprojection).
        float3 bm = (p.step_index == 1)
            ? safe_rgb(fetch_rgb(bwd_src, x, y, p.width, p.height))
            : sample_rgb_bilinear(bwd_src, u, v, p.width, p.height);
        mv = (p.vector_convention == 0) ? float2(bm.x, -bm.y) : float2(bm.x, bm.y);
        mv *= p.vector_scale;
        float nu = u + mv.x;
        float nv = v + mv.y;
        if (!isfinite(nu) || !isfinite(nv) ||
            nu < -0.5f || nv < -0.5f ||
            nu > float(p.width) - 0.5f || nv > float(p.height) - 0.5f) {
            coord_out[idx] = float4(nu, nv, 1e9f, 0.0f);
            return;
        }
        coord_out[idx] = float4(clamp(nu, 0.0f, float(p.width - 1)),
                                clamp(nv, 0.0f, float(p.height - 1)),
                                prev_err, 1.0f);
    } else if (p.has_bwd_motion != 0) {
        // Only backward denoising motion is available: skip forward neighbors rather than assuming static.
        coord_out[idx] = float4(-1.0f, -1.0f, 1e9f, 0.0f);
    } else {
        // Zero motion fallback (strictly protected by all other gates).
        coord_out[idx] = float4(u, v, prev_err, 1.0f);
    }
}

kernel void accumulate_neighbor(
    device const float4 *coord_n      [[buffer(0)]],
    device const float  *color_n      [[buffer(1)]],
    device const float  *albedo_n     [[buffer(2)]],
    device const float  *normal_n     [[buffer(3)]],
    device const float  *depth_n      [[buffer(4)]],
    device const float  *obj_id_n     [[buffer(5)]],
    device const float  *roughness_n  [[buffer(6)]],
    device const float  *color_t      [[buffer(7)]],
    device const float  *albedo_t     [[buffer(8)]],
    device const float  *normal_t     [[buffer(9)]],
    device const float  *depth_t      [[buffer(10)]],
    device const float  *obj_id_t     [[buffer(11)]],
    device const float  *roughness_t  [[buffer(12)]],
    device const float  *bwd_t        [[buffer(13)]],
    device CenterStats  *stats        [[buffer(14)]],
    constant TWParams   &p            [[buffer(15)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.width || y >= p.height) return;

    int idx = y * p.width + x;
    CenterStats st = stats[idx];

    float4 crd = coord_n[idx];
    if (crd.w < 0.5f) {
        st.accum_meta.w += 1.0f;
        stats[idx] = st;
        return;
    }

    float u = crd.x;
    float v = crd.y;
    float fb_norm = crd.z;
    float pclass = st.sigma_flags.w;
    bool is_sky_t = (pclass > 1.5f);
    bool is_vol_t = (pclass > 0.5f && pclass < 1.5f);

    // 1. Temporal distance weight + FB consistency weight.
    float adt = fabs(float(p.dt));
    float w_dt = exp(-0.5f * (adt / max(p.temporal_sigma, 1e-3f)) * (adt / max(p.temporal_sigma, 1e-3f)));
    float w_fb = exp(-0.5f * fb_norm * fb_norm);

    // 2. Object ID exact match (sample-0 un-antialiased pass -> nearest texel).
    if (p.use_obj_id != 0 && p.has_obj_id != 0 && !is_sky_t) {
        int nx = clamp(int(rint(u)), 0, p.width - 1);
        int ny = clamp(int(rint(v)), 0, p.height - 1);
        float id_t = fetch_f1(obj_id_t, x, y, p.width, p.height);
        float id_n = fetch_f1(obj_id_n, nx, ny, p.width, p.height);
        if (fabs(rint(id_t) - rint(id_n)) > 0.25f) {
            st.accum_meta.w += 1.0f;
            stats[idx] = st;
            return;
        }
    }

    // 3. Depth disocclusion & sky/surface boundary check (safe against 1e10 sentinel).
    float w_depth = 1.0f;
    if (p.has_depth != 0) {
        int ix = int(floor(u));
        int iy = int(floor(v));
        float fx = u - float(ix);
        float fy = v - float(iy);
        float cw[4] = {
            (1.0f - fx) * (1.0f - fy),
            fx * (1.0f - fy),
            (1.0f - fx) * fy,
            fx * fy
        };
        float cz[4] = {
            fetch_f1(depth_n, ix,     iy,     p.width, p.height),
            fetch_f1(depth_n, ix + 1, iy,     p.width, p.height),
            fetch_f1(depth_n, ix,     iy + 1, p.width, p.height),
            fetch_f1(depth_n, ix + 1, iy + 1, p.width, p.height)
        };
        float sky_frac = 0.0f;
        float z_sum = 0.0f;
        float z_w = 0.0f;
        for (int k = 0; k < 4; ++k) {
            if (is_sky_depth(cz[k])) {
                sky_frac += cw[k];
            } else {
                z_sum += cz[k] * cw[k];
                z_w   += cw[k];
            }
        }
        if (is_sky_t) {
            if (sky_frac < 0.99f) {
                st.accum_meta.w += 1.0f;
                stats[idx] = st;
                return;
            }
        } else {
            if (sky_frac > 0.5f || z_w < 1e-4f) {
                st.accum_meta.w += 1.0f;
                stats[idx] = st;
                return;
            }
            float z_src = z_sum / z_w;
            float z_t = fetch_f1(depth_t, x, y, p.width, p.height);
            float z_exp = z_t;
            bool used_delta = false;
            if (p.dt == -1 && p.has_bwd_motion != 0) {
                float dz_pre = fetch_rgb(bwd_t, x, y, p.width, p.height).z;
                if (isfinite(dz_pre)) {
                    z_exp = z_t + dz_pre;
                    used_delta = true;
                }
            }
            float dt_scale = used_delta ? 1.0f : sqrt(adt);
            float slope_slack = st.mu_var_y.w;
            float z_tol = max(p.depth_thresh * dt_scale * max(min(fabs(z_exp), z_src), 1e-3f) + slope_slack, 1e-4f);
            float dz = fabs(z_src - z_exp);
            if (dz > 3.0f * z_tol) {
                st.accum_meta.w += 1.0f;
                stats[idx] = st;
                return;
            }
            float zratio = min(dz / z_tol, 10.0f);
            w_depth = exp(-0.5f * zratio * zratio);
        }
    }

    // 4. Normal agreement (surface pixels only; hard reject surface <-> non-surface mismatch).
    float w_norm = 1.0f;
    if (p.has_normal != 0 && !is_sky_t) {
        float3 nt = safe_rgb(fetch_rgb(normal_t, x, y, p.width, p.height));
        float3 nn = sample_rgb_bilinear(normal_n, u, v, p.width, p.height);
        float lt = length(nt);
        float ln = length(nn);
        if (lt > 1e-3f && ln > 1e-3f) {
            float d = clamp(dot(nt / lt, nn / ln), 0.0f, 1.0f);
            if (d < 0.1f) {
                st.accum_meta.w += 1.0f;
                stats[idx] = st;
                return;
            }
            w_norm = pow(max(d, 1e-6f), p.normal_power);
        } else if ((lt > 1e-3f) != (ln > 1e-3f)) {
            st.accum_meta.w += 1.0f;
            stats[idx] = st;
            return;
        }
    }

    // 5. Albedo consistency.
    float w_alb = 1.0f;
    if (p.has_albedo != 0 && !is_sky_t && !is_vol_t) {
        float3 at = max(safe_rgb(fetch_rgb(albedo_t, x, y, p.width, p.height)), float3(0.0f));
        float3 an = max(sample_rgb_bilinear(albedo_n, u, v, p.width, p.height), float3(0.0f));
        float denom = max(calc_luma(at), calc_luma(an)) + 0.05f;
        float diff = length(at - an) / denom;
        float r = diff / max(p.albedo_thresh, 1e-3f);
        if (r > 3.5f) {
            st.accum_meta.w += 1.0f;
            stats[idx] = st;
            return;
        }
        float rc = min(r, 10.0f);
        w_alb = exp(-0.5f * rc * rc);
    }

    // 5b. Roughness boundary consistency (prevents bleeding across wet puddle / dry asphalt edges).
    float w_rough = 1.0f;
    if (p.gloss_protect != 0 && p.has_roughness != 0 && !is_sky_t && !is_vol_t) {
        float rt = fetch_f1(roughness_t, x, y, p.width, p.height);
        float rn = sample_f1_bilinear(roughness_n, u, v, p.width, p.height);
        rt = isfinite(rt) ? clamp(rt, 0.0f, 1.0f) : 1.0f;
        rn = isfinite(rn) ? clamp(rn, 0.0f, 1.0f) : 1.0f;
        float dr = min(fabs(rt - rn) / max(p.rough_thresh, 1e-3f), 10.0f);
        w_rough = exp(-0.5f * dr * dr);
    }

    float gloss_t     = st.aux_flags.x;
    float smooth_surf = st.aux_flags.y;
    float l0          = st.aux_flags.z;
    float l_mu        = st.aux_flags.w;

    // Sample neighbor demodulated linear color:
    // On smooth low-texture curved SSS/matte surfaces in pre-oidn mode, snap to nearest texel to
    // keep spatial noise uncorrelated (prevents OIDN worm/brush-stroke texture).
    bool use_nearest = (p.smooth_sss_protect != 0 && p.is_pre_oidn != 0 && smooth_surf > 0.5f);
    float4 samp;
    if (use_nearest) {
        samp = sample_demod_nearest(color_n, albedo_n, u, v, p);
    } else if (p.interp_mode == 0) {
        samp = sample_demod_catmull_rom(color_n, albedo_n, u, v, p);
    } else {
        samp = sample_demod_bilinear(color_n, albedo_n, u, v, p);
    }
    float3 c_raw = samp.xyz;
    float3 c_lin = c_raw;
    float a_src = samp.w;
    float l_n_raw = calc_luma(c_raw);

    // 6. Variance-guided neighborhood ray-clipping in log-compressed YCoCg space.
    // Under energy_preserve in pre-oidn mode, avoid asymmetric tight clipping of valid skewed MC noise
    // on diffuse/volumetric pixels (clamp only extreme >firefly_gamma outliers, default 6 sigma),
    // while keeping tight clipping on low-roughness specular reflections and sky.
    float g_base = is_sky_t ? p.sky_gamma : p.gamma;
    float g_eff = (gloss_t > 0.0f && !is_sky_t)
        ? mix(g_base, min(g_base, p.gloss_gamma), gloss_t)
        : g_base;
    float3 mu = st.mu_var_y.xyz;
    float3 sig = st.sigma_flags.xyz;
    float3 ycc_n = rgb_to_ycocg(log_compress(c_raw, p.stat_knee));
    float3 delta = ycc_n - mu;
    float3 rel_sig = fabs(delta) / max(sig, float3(1e-5f));
    float raw_sigma = max(rel_sig.x, max(rel_sig.y, rel_sig.z));

    bool unbias_clip = (p.energy_preserve != 0 && p.is_pre_oidn != 0);
    float g_clip = unbias_clip
        ? (is_sky_t ? p.sky_gamma : mix(max(p.firefly_gamma, g_base), min(g_base, p.gloss_gamma), gloss_t))
        : g_eff;
    float max_rel_clip = raw_sigma / max(g_clip, 1e-4f);
    if (max_rel_clip > 1.0f) {
        float3 ycc_clipped = mu + delta / max_rel_clip;
        c_lin = log_decompress(ycocg_to_rgb(ycc_clipped), p.stat_knee);
    }

    float w_var = 1.0f;
    if (p.variance_reject != 0) {
        float g_var = unbias_clip
            ? (is_sky_t ? p.sky_gamma : mix(max(g_base * 1.4f, 3.5f), min(g_base, p.gloss_gamma), gloss_t))
            : g_eff;
        float max_rel_var = raw_sigma / max(g_var, 1e-4f);
        if (max_rel_var > 1.0f) {
            float excess = (max_rel_var - 1.0f) * g_var;
            float soft = max(g_var * 0.75f, 0.5f);
            float t = min(excess / soft, 10.0f);
            w_var = exp(-0.5f * t * t);
        }
    }

    // 6b. Glossy/puddle specular reflection guard (surface MV tracks surface, not virtual reflected image).
    float disp = length(float2(u - float(x), v - float(y)));
    float step_speed = disp / max(adt, 1.0f);
    float w_gloss = 1.0f;
    if (gloss_t > 1e-4f && !is_sky_t && !is_vol_t) {
        float3 c0_dem = safe_rgb(fetch_rgba(color_t, x, y, p.width, p.height).xyz);
        if (p.demodulate != 0 && p.has_albedo != 0) {
            c0_dem = demod_color(c0_dem, fetch_rgb(albedo_t, x, y, p.width, p.height), 1, 1, p.demod_eps);
        }
        float l_max = max(l0, l_n_raw);
        float rgb_rel = length(c_raw - c0_dem) / (l_max + 0.08f);
        float spec_sig_ex = max(raw_sigma - 0.6f, 0.0f) / 0.55f;
        float spec_rgb_ex = max(rgb_rel - 0.35f, 0.0f) / 0.22f;
        float spec_ex = min(max(spec_sig_ex, spec_rgb_ex) * gloss_t, 10.0f);
        float w_spec_col = exp(-0.5f * spec_ex * spec_ex);
        float mot_fac = clamp(disp / 2.0f, 0.0f, 1.0f);
        float w_spec_mot = max(1.0f - gloss_t * p.gloss_weight_cut * mot_fac, 0.0f);
        w_gloss = w_spec_mot * w_spec_col;
    }

    // 6c. Thin fast bright/dark streak rejection (rain streaks & sparks).
    float w_streak = 1.0f;
    if (p.streak_speed_thresh > 0.0f && p.streak_contrast > 1.0f) {
        float sc = p.streak_contrast;
        float ref_hi = max(l0, l_mu);
        if (step_speed > p.streak_speed_thresh) {
            float spd_fac = clamp((step_speed - p.streak_speed_thresh) / max(p.streak_speed_thresh, 1.0f), 0.0f, 1.0f);
            bool n_spike = (l_n_raw > sc * ref_hi + 0.08f) && (raw_sigma > 1.8f);
            bool c_spike = (l0 > 1.8f * l_mu + 0.08f) && (l_n_raw * sc < l0);
            if (n_spike) {
                float ratio = l_n_raw / max(ref_hi + 0.04f, 1e-4f);
                float ex = min(max(ratio - sc * 0.75f, 0.0f) * spd_fac * 2.0f, 10.0f);
                w_streak = min(w_streak, exp(-0.5f * ex * ex));
            }
            if (c_spike) {
                float ratio = l0 / max(l_n_raw + 0.04f, 1e-4f);
                float ex = min(max(ratio - sc * 0.75f, 0.0f) * spd_fac * 2.0f, 10.0f);
                w_streak = min(w_streak, exp(-0.5f * ex * ex));
            }
        }
        // Oriented thin bright streak in center frame missed by motion vectors (e.g. semi-transparent rain over static bg).
        if (!is_sky_t && l0 > sc * l_n_raw + 0.08f) {
            if (is_oriented_bright_streak(color_t, albedo_t, x, y, l0, p)) {
                float ratio = l0 / max(l_n_raw + 0.04f, 1e-4f);
                float ex = min(max(ratio - sc * 0.65f, 0.0f) * 2.0f, 10.0f);
                w_streak = min(w_streak, exp(-0.5f * ex * ex));
            }
        }
        // Transient thin streak passing across a low-variance background (even when background MV is small).
        if (raw_sigma > 2.2f && !is_sky_t) {
            float rel_diff = fabs(l_n_raw - l_mu) / (l_mu + 0.06f);
            float bg_cv = sig.x / max(fabs(mu.x) + 0.08f, 0.08f);
            if (rel_diff > 0.28f && bg_cv < 0.22f) {
                float ex = min((raw_sigma - 2.2f) / 0.6f, 10.0f);
                w_streak = min(w_streak, exp(-0.5f * ex * ex));
            }
        }
    }

    // 7. Conservative sky / volume / smooth-SSS attenuation.
    float w_class = 1.0f;
    if (is_sky_t) {
        // When camera-tracked backward motion exists for sky at dt == -1, trust slightly more.
        bool tracked_sky = (p.direction < 0 && p.has_bwd_motion != 0);
        w_class = tracked_sky ? min(max(p.sky_weight * 2.0f, p.sky_weight), 0.75f) : p.sky_weight;
    } else if (is_vol_t) {
        w_class = p.volume_weight;
    }

    float w_smooth = (p.smooth_sss_protect != 0 && p.is_pre_oidn != 0)
        ? mix(1.0f, p.sss_smooth_weight, smooth_surf)
        : 1.0f;

    float w_geom = w_dt * w_fb * w_depth * w_norm * w_alb * w_rough * w_var * w_gloss * w_streak * w_class * w_smooth;
    if (!isfinite(w_geom) || w_geom < p.reject_eps) {
        st.accum_meta.w += 1.0f;
        stats[idx] = st;
        return;
    }

    float w_acc = w_geom;
    float3 c_acc;
    if (p.tonemap_mode == 3) { // karis (debiased Huber firefly guard when energy_preserve in pre-oidn)
        float wk = (p.energy_preserve != 0 && p.is_pre_oidn != 0)
            ? firefly_huber_weight(c_lin, l_mu, p.tonemap_knee)
            : karis_weight(c_lin, p.tonemap_knee);
        w_acc = w_geom * wk;
        c_acc = c_lin * w_acc;
    } else {
        c_acc = tonemap_fwd(c_lin, p.tonemap_mode, p.tonemap_knee) * w_acc;
    }

    st.accum_rgba.xyz += c_acc;
    st.accum_rgba.w   += a_src * w_acc;
    st.accum_meta.x   += w_acc;
    st.accum_meta.y   += w_geom * w_geom;
    st.accum_meta.z   += w_geom;
    stats[idx] = st;
}

kernel void finalize_frame(
    device const CenterStats *stats      [[buffer(0)]],
    device const float       *color_t    [[buffer(1)]],
    device const float       *albedo_t   [[buffer(2)]],
    device float             *out_rgba   [[buffer(3)]],
    device float             *out_ess    [[buffer(4)]],
    device float             *out_meanw  [[buffer(5)]],
    device float             *out_rej    [[buffer(6)]],
    constant TWParams        &p          [[buffer(7)]],
    device atomic_uint       *out_counts [[buffer(8)]],
    uint2 gid                            [[thread_position_in_grid]],
    uint2 lid                            [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint tg_counts[4];
    bool is_leader = (lid.x == 0u && lid.y == 0u);
    if (is_leader) {
        atomic_store_explicit(&tg_counts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_counts[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_counts[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_counts[3], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int x = int(gid.x);
    int y = int(gid.y);
    uint is_sky = 0u, is_vol = 0u, is_gloss = 0u, is_sss = 0u;
    if (x < p.width && y < p.height) {
        int idx = y * p.width + x;
        CenterStats st = stats[idx];

        float4 orig = fetch_rgba(color_t, x, y, p.width, p.height);
        float sum_w = st.accum_meta.x;
        float3 rgb;
        float alpha;
        if (sum_w > 1e-8f && isfinite(sum_w)) {
            float3 avg = st.accum_rgba.xyz / sum_w;
            if (p.tonemap_mode != 3) {
                avg = tonemap_inv(avg, p.tonemap_mode, p.tonemap_knee);
            }
            if (p.demodulate != 0 && p.has_albedo != 0) {
                float3 alb = fetch_rgb(albedo_t, x, y, p.width, p.height);
                avg = remod_color(avg, alb, 1, 1, p.demod_eps);
            }
            rgb = float3(
                isfinite(avg.x) ? avg.x : orig.x,
                isfinite(avg.y) ? avg.y : orig.y,
                isfinite(avg.z) ? avg.z : orig.z
            );
            float a_avg = st.accum_rgba.w / sum_w;
            alpha = isfinite(a_avg) ? a_avg : orig.w;
        } else {
            rgb = orig.xyz;
            alpha = orig.w;
        }

        int off = idx * 4;
        out_rgba[off]     = rgb.x;
        out_rgba[off + 1] = rgb.y;
        out_rgba[off + 2] = rgb.z;
        out_rgba[off + 3] = alpha;

        // Kish effective sample size: (sum w)^2 / sum(w^2) using geometric weights (center=1.0).
        float gw = st.accum_meta.z;
        float gw2 = max(st.accum_meta.y, 1e-8f);
        out_ess[idx] = (gw * gw) / gw2;

        float tn = max(float(p.total_neighbors), 1.0f);
        out_meanw[idx] = (p.total_neighbors > 0) ? ((gw - 1.0f) / tn) : 0.0f;
        out_rej[idx]   = (p.total_neighbors > 0) ? (st.accum_meta.w / tn) : 0.0f;

        int pc = int(rint(st.sigma_flags.w));
        is_sky   = (pc == 2) ? 1u : 0u;
        is_vol   = (pc == 1) ? 1u : 0u;
        is_gloss = (st.aux_flags.x > 0.1f) ? 1u : 0u;
        is_sss   = (st.aux_flags.y > 0.5f) ? 1u : 0u;
    }

    uint s_sky   = simd_sum(is_sky);
    uint s_vol   = simd_sum(is_vol);
    uint s_gloss = simd_sum(is_gloss);
    uint s_sss   = simd_sum(is_sss);
    if (simd_is_first()) {
        if (s_sky)   atomic_fetch_add_explicit(&tg_counts[0], s_sky,   memory_order_relaxed);
        if (s_vol)   atomic_fetch_add_explicit(&tg_counts[1], s_vol,   memory_order_relaxed);
        if (s_gloss) atomic_fetch_add_explicit(&tg_counts[2], s_gloss, memory_order_relaxed);
        if (s_sss)   atomic_fetch_add_explicit(&tg_counts[3], s_sss,   memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_leader) {
        uint c0 = atomic_load_explicit(&tg_counts[0], memory_order_relaxed);
        uint c1 = atomic_load_explicit(&tg_counts[1], memory_order_relaxed);
        uint c2 = atomic_load_explicit(&tg_counts[2], memory_order_relaxed);
        uint c3 = atomic_load_explicit(&tg_counts[3], memory_order_relaxed);
        if (c0) atomic_fetch_add_explicit(&out_counts[0], c0, memory_order_relaxed);
        if (c1) atomic_fetch_add_explicit(&out_counts[1], c1, memory_order_relaxed);
        if (c2) atomic_fetch_add_explicit(&out_counts[2], c2, memory_order_relaxed);
        if (c3) atomic_fetch_add_explicit(&out_counts[3], c3, memory_order_relaxed);
    }
}
