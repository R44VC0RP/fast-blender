#pragma clang fp contract(off)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <limits>

extern "C" {

typedef struct TWParams {
    int32_t width;
    int32_t height;
    int32_t dt;
    int32_t step_index;
    int32_t direction;
    int32_t vector_convention;
    int32_t interp_mode;
    int32_t tonemap_mode;
    int32_t demodulate;
    int32_t variance_reject;
    int32_t has_vector;
    int32_t has_bwd_motion;
    int32_t has_depth;
    int32_t has_albedo;
    int32_t has_normal;
    int32_t has_obj_id;
    int32_t use_obj_id;
    int32_t total_neighbors;
    int32_t has_roughness;
    int32_t has_spec_luma;
    int32_t energy_preserve;
    int32_t is_pre_oidn;
    int32_t gloss_protect;
    int32_t smooth_sss_protect;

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
    float firefly_gamma;
    float gloss_rough_thresh;
    float gloss_gamma;
    float gloss_weight_cut;
    float streak_speed_thresh;
    float streak_contrast;
    float sss_smooth_weight;
    float rough_thresh;
    float _pad0;
} TWParams;
static_assert(sizeof(TWParams) == 192, "TWParams size must stay aligned with Metal and Python ctypes (192 B)");

typedef struct TWFramePtrs {
    const float *color;           // H*W*4 (required)
    const float *vector;          // H*W*4 (nullable)
    const float *bwd_motion;      // H*W*3 (nullable)
    const float *depth;           // H*W   (nullable)
    const float *albedo;          // H*W*3 (nullable)
    const float *normal;          // H*W*3 (nullable)
    const float *obj_id;          // H*W   (nullable)
    const float *roughness;       // H*W   (nullable)
    const float *spec_luma;       // H*W   (nullable; ignored if specular_albedo is set)
    const float *specular_albedo; // H*W*3 (nullable; converted to spec_luma in C++ when center)
    uint64_t     frame_uid;       // nonzero unique ID for GPU buffer caching (0 = always upload)
} TWFramePtrs;
static_assert(sizeof(TWFramePtrs) == 88, "TWFramePtrs size must match Python ctypes (88 B)");

typedef struct TWFrameSet {
    int32_t num_frames;       // length of frames array (contiguous window)
    int32_t center_index;     // index of frame t inside frames[]
    const TWFramePtrs *frames;
} TWFrameSet;

typedef struct TWFrameOut {
    float *out_rgba;            // H*W*4 (required)
    float *out_ess;             // H*W   (required)
    float *out_meanw;           // H*W   (required)
    float *out_rej;             // H*W   (required)
    double gpu_ms;              // filled on return
    double wall_ms;             // filled on return
    double upload_ms;           // filled on return
    uint32_t sky_count;         // filled on return
    uint32_t vol_count;         // filled on return
    uint32_t gloss_count;       // filled on return
    uint32_t smooth_sss_count;  // filled on return
} TWFrameOut;
static_assert(sizeof(TWFrameOut) == 72, "TWFrameOut size must match Python ctypes (72 B)");

typedef struct TWEnergyStats {
    double ratio_mean;
    double ratio_min;
    double ratio_max;
    double wall_ms;
    int32_t applied;
    int32_t _pad;
} TWEnergyStats;
static_assert(sizeof(TWEnergyStats) == 40, "TWEnergyStats size must match Python ctypes (40 B)");

typedef struct TWReportStats {
    double ess_mean;
    double ess_p10;
    double ess_p50;
    double ess_p90;
    double meanw_mean;
    double rej_mean;
    int64_t nan_inf_count;
} TWReportStats;
static_assert(sizeof(TWReportStats) == 56, "TWReportStats size must match Python ctypes (56 B)");

enum TWPassBit : uint32_t {
    TW_BIT_COLOR      = 1u << 0,
    TW_BIT_VECTOR     = 1u << 1,
    TW_BIT_BWD_MOTION = 1u << 2,
    TW_BIT_DEPTH      = 1u << 3,
    TW_BIT_ALBEDO     = 1u << 4,
    TW_BIT_NORMAL     = 1u << 5,
    TW_BIT_OBJ_ID     = 1u << 6,
    TW_BIT_ROUGHNESS  = 1u << 7,
    TW_BIT_SPEC_LUMA  = 1u << 8,
};

struct TWSlotBuffers {
    uint64_t uid = 0;
    uint64_t last_used_seq = 0;
    int32_t w = 0;
    int32_t h = 0;
    uint32_t uploaded_mask = 0;
    id<MTLBuffer> color = nil;
    id<MTLBuffer> vector = nil;
    id<MTLBuffer> bwd_motion = nil;
    id<MTLBuffer> depth = nil;
    id<MTLBuffer> albedo = nil;
    id<MTLBuffer> normal = nil;
    id<MTLBuffer> obj_id = nil;
    id<MTLBuffer> roughness = nil;
    id<MTLBuffer> spec_luma = nil;
};

struct TWContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_init = nil;
    id<MTLComputePipelineState> pso_chain = nil;
    id<MTLComputePipelineState> pso_accum = nil;
    id<MTLComputePipelineState> pso_final = nil;
    id<MTLBuffer> dummy = nil;
    id<MTLBuffer> counts_buf = nil;

    // Cached working buffers resized only when (width, height, num_frames) grows.
    uint64_t use_seq = 0;
    id<MTLBuffer> stats_buf = nil;
    id<MTLBuffer> coord_a = nil;
    id<MTLBuffer> coord_b = nil;
    id<MTLBuffer> out_rgba = nil;
    id<MTLBuffer> out_ess = nil;
    id<MTLBuffer> out_meanw = nil;
    id<MTLBuffer> out_rej = nil;
    std::vector<TWSlotBuffers> slots;

    // Reusable float64 scratch planes for tw_energy_preserve.
    std::vector<double> ep_a_ref;
    std::vector<double> ep_a_out;
    std::vector<double> ep_a_w;
    std::vector<double> ep_b_ref;
    std::vector<double> ep_b_out;
    std::vector<double> ep_b_w;
    std::vector<float>  ep_lout_f32;
    std::vector<uint8_t> ep_valid;
};

static void set_err(char *buf, int len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, (size_t)len, "%s", msg ? msg : "unknown error");
    }
}

static id<MTLBuffer> ensure_buf(id<MTLDevice> dev, id<MTLBuffer> cur, size_t bytes) {
    if (bytes == 0) bytes = 16;
    if (cur && cur.length >= bytes) return cur;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline int reflect_idx(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * (n - 1) - i;
    return i;
}

// Exact ring-buffer prefix-sum vertical box blur (bit-identical to NumPy cumsum + reflect pad + /k).
static void box_blur_v_multi_f64(double *const *srcs, double *const *dsts, int nplanes,
                                 int w, int h, int ry, dispatch_queue_t q) {
    if (ry <= 0) {
        for (int p = 0; p < nplanes; ++p) {
            if (srcs[p] != dsts[p]) {
                memcpy(dsts[p], srcs[p], (size_t)w * (size_t)h * sizeof(double));
            }
        }
        return;
    }
    const int ky = 2 * ry + 1;
    const double kd = (double)ky;
    const int total_p = h + 2 * ry;
    constexpr int TILE_W = 32;
    const size_t tiles_per_plane = (size_t)((w + TILE_W - 1) / TILE_W);
    const size_t total_tasks = tiles_per_plane * (size_t)nplanes;

    dispatch_apply(total_tasks, q, ^(size_t task) {
        const int pl = (int)(task / tiles_per_plane);
        const size_t t = task % tiles_per_plane;
        const double *src = srcs[pl];
        double *dst = dsts[pl];
        const int x0 = (int)(t * (size_t)TILE_W);
        const int tw = std::min(TILE_W, w - x0);

        double acc[TILE_W];
        for (int tx = 0; tx < tw; ++tx) acc[tx] = 0.0;

        constexpr int STACK_MAX_KY = 129;
        double stack_ring[STACK_MAX_KY * TILE_W];
        std::vector<double> heap_ring;
        double *ring = stack_ring;
        if (ky > STACK_MAX_KY) {
            heap_ring.resize((size_t)ky * (size_t)TILE_W);
            ring = heap_ring.data();
        }
        for (int tx = 0; tx < tw; ++tx) ring[tx] = 0.0; // cs[0] = 0

        int slot = 1;
        if (slot == ky) slot = 0;
        for (int p = 1; p <= total_p; ++p) {
            const int sy = reflect_idx(p - 1 - ry, h);
            const double *srow = src + (size_t)sy * (size_t)w + (size_t)x0;
            for (int tx = 0; tx < tw; ++tx) {
                acc[tx] += srow[tx];
            }
            double *rslot = ring + (size_t)slot * (size_t)TILE_W;
            if (p >= ky) {
                const int y = p - ky;
                double *drow = dst + (size_t)y * (size_t)w + (size_t)x0;
                for (int tx = 0; tx < tw; ++tx) {
                    drow[tx] = (acc[tx] - rslot[tx]) / kd;
                }
            }
            for (int tx = 0; tx < tw; ++tx) {
                rslot[tx] = acc[tx];
            }
            ++slot;
            if (slot == ky) slot = 0;
        }
    });
}

// Exact per-row prefix-sum horizontal box blur (bit-identical to NumPy cumsum + reflect pad + /k).
static void box_blur_h_multi_f64(double *const *srcs, double *const *dsts, int nplanes,
                                 int w, int h, int rx, dispatch_queue_t q) {
    if (rx <= 0) {
        for (int p = 0; p < nplanes; ++p) {
            if (srcs[p] != dsts[p]) {
                memcpy(dsts[p], srcs[p], (size_t)w * (size_t)h * sizeof(double));
            }
        }
        return;
    }
    const int kx = 2 * rx + 1;
    const double kd = (double)kx;
    const size_t cs_len = (size_t)(w + 2 * rx + 1);
    const size_t chunks_per_plane = (size_t)std::min(h, 16);
    const size_t total_tasks = chunks_per_plane * (size_t)nplanes;

    dispatch_apply(total_tasks, q, ^(size_t task) {
        const int pl = (int)(task / chunks_per_plane);
        const size_t c = task % chunks_per_plane;
        const double *src = srcs[pl];
        double *dst = dsts[pl];
        const int y0 = (int)((c * (size_t)h) / chunks_per_plane);
        const int y1 = (int)(((c + 1) * (size_t)h) / chunks_per_plane);

        constexpr size_t STACK_CS = 2560;
        double stack_cs[STACK_CS];
        std::vector<double> heap_cs;
        double *cs = stack_cs;
        if (cs_len > STACK_CS) {
            heap_cs.resize(cs_len);
            cs = heap_cs.data();
        }
        cs[0] = 0.0;

        for (int y = y0; y < y1; ++y) {
            const double *srow = src + (size_t)y * (size_t)w;
            double *drow = dst + (size_t)y * (size_t)w;
            double acc = 0.0;
            size_t wp = 1;
            for (int i = 0; i < rx; ++i) {
                acc += srow[rx - i];
                cs[wp++] = acc;
            }
            for (int x = 0; x < w; ++x) {
                acc += srow[x];
                cs[wp++] = acc;
            }
            for (int i = 0; i < rx; ++i) {
                acc += srow[w - 2 - i];
                cs[wp++] = acc;
            }
            for (int x = 0; x < w; ++x) {
                drow[x] = (cs[x + kx] - cs[x]) / kd;
            }
        }
    });
}

static void box_blur_2pass_multi_f64(double **a_planes, double **b_planes, int nplanes,
                                     int w, int h, int rx, int ry, dispatch_queue_t q) {
    box_blur_v_multi_f64(a_planes, b_planes, nplanes, w, h, ry, q);
    box_blur_h_multi_f64(b_planes, a_planes, nplanes, w, h, rx, q);
    box_blur_v_multi_f64(a_planes, b_planes, nplanes, w, h, ry, q);
    box_blur_h_multi_f64(b_planes, a_planes, nplanes, w, h, rx, q);
}

static void compute_spec_luma_parallel(const float *spec_rgb, float *dst, size_t npix, dispatch_queue_t q) {
    const size_t num_chunks = std::min<size_t>(npix, 24);
    dispatch_apply(num_chunks, q, ^(size_t c) {
        const size_t i0 = (c * npix) / num_chunks;
        const size_t i1 = ((c + 1) * npix) / num_chunks;
        for (size_t i = i0; i < i1; ++i) {
            const float r0 = spec_rgb[i * 3 + 0];
            const float g0 = spec_rgb[i * 3 + 1];
            const float b0 = spec_rgb[i * 3 + 2];
            const float r = isfinite(r0) ? fmaxf(r0, 0.0f) : 0.0f;
            const float g = isfinite(g0) ? fmaxf(g0, 0.0f) : 0.0f;
            const float b = isfinite(b0) ? fmaxf(b0, 0.0f) : 0.0f;
            const float t0 = 0.2126f * r;
            const float t1 = 0.7152f * g;
            const float t2 = 0.0722f * b;
            dst[i] = fmaxf((t0 + t1) + t2, 0.0f);
        }
    });
}

void tw_sanitize_rgb(const float *src, int32_t src_stride,
                     float *dst, int64_t npix,
                     int32_t do_clamp, float lo, float hi) {
    if (!src || !dst || npix <= 0) return;
    const size_t n = (size_t)npix;
    const size_t stride = (size_t)src_stride;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t num_chunks = std::min<size_t>(n, 24);
    dispatch_apply(num_chunks, q, ^(size_t c) {
        const size_t i0 = (c * n) / num_chunks;
        const size_t i1 = ((c + 1) * n) / num_chunks;
        if (do_clamp) {
            for (size_t i = i0; i < i1; ++i) {
                const float *sp = src + i * stride;
                float *dp = dst + i * 3;
                float v0 = isfinite(sp[0]) ? sp[0] : 0.0f;
                float v1 = isfinite(sp[1]) ? sp[1] : 0.0f;
                float v2 = isfinite(sp[2]) ? sp[2] : 0.0f;
                dp[0] = fminf(fmaxf(v0, lo), hi);
                dp[1] = fminf(fmaxf(v1, lo), hi);
                dp[2] = fminf(fmaxf(v2, lo), hi);
            }
        } else {
            for (size_t i = i0; i < i1; ++i) {
                const float *sp = src + i * stride;
                float *dp = dst + i * 3;
                dp[0] = isfinite(sp[0]) ? sp[0] : 0.0f;
                dp[1] = isfinite(sp[1]) ? sp[1] : 0.0f;
                dp[2] = isfinite(sp[2]) ? sp[2] : 0.0f;
            }
        }
    });
}

void tw_frame_stats(const float *out_rgba,
                    const float *ess,
                    const float *meanw,
                    const float *rej,
                    int64_t npix,
                    TWReportStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!out_rgba || !ess || !meanw || !rej || npix <= 0) return;

    const size_t n = (size_t)npix;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t num_chunks = std::min<size_t>(n, 24);

    // IEEE-754 upper-16-bit bucket histogram covering positive finite ess in [0.5, 64.0].
    constexpr uint32_t ESS_LO_B = 0x3f00u; // 0.5f
    constexpr uint32_t ESS_HI_B = 0x4280u; // 64.0f
    constexpr uint32_t ESS_NBINS = ESS_HI_B - ESS_LO_B + 1u; // 897 bins

    struct ChunkAcc {
        double sum_ess;
        double sum_mw;
        double sum_rej;
        int64_t nan_rgba;
        size_t out_of_range;
    };
    std::vector<ChunkAcc> accs(num_chunks);
    std::vector<uint32_t> hists(num_chunks * ESS_NBINS, 0u);
    ChunkAcc *p_accs = accs.data();
    uint32_t *p_hists = hists.data();

    dispatch_apply(num_chunks, q, ^(size_t c) {
        const size_t i0 = (c * n) / num_chunks;
        const size_t i1 = ((c + 1) * n) / num_chunks;
        double se = 0.0, sm = 0.0, sr = 0.0;
        int64_t nn = 0;
        size_t oor = 0;
        uint32_t *hb = p_hists + c * ESS_NBINS;
        for (size_t i = i0; i < i1; ++i) {
            const float ev = ess[i];
            se += (double)ev;
            sm += (double)meanw[i];
            sr += (double)rej[i];
            const float *rp = out_rgba + i * 4;
            nn += (!isfinite(rp[0])) + (!isfinite(rp[1])) + (!isfinite(rp[2])) + (!isfinite(rp[3]));
            if (isfinite(ev) && ev >= 0.5f && ev <= 64.0f) {
                uint32_t b = (f32_bits(ev) >> 16) - ESS_LO_B;
                hb[b]++;
            } else {
                oor++;
            }
        }
        p_accs[c] = {se, sm, sr, nn, oor};
    });

    double tot_e = 0.0, tot_m = 0.0, tot_r = 0.0;
    int64_t tot_nan = 0;
    size_t tot_oor = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
        tot_e += accs[c].sum_ess;
        tot_m += accs[c].sum_mw;
        tot_r += accs[c].sum_rej;
        tot_nan += accs[c].nan_rgba;
        tot_oor += accs[c].out_of_range;
    }
    out->ess_mean = tot_e / (double)n;
    out->meanw_mean = tot_m / (double)n;
    out->rej_mean = tot_r / (double)n;
    out->nan_inf_count = tot_nan;

    if (tot_oor == 0) {
        std::vector<uint32_t> ghist(ESS_NBINS, 0u);
        for (size_t c = 0; c < num_chunks; ++c) {
            const uint32_t *hb = p_hists + c * ESS_NBINS;
            for (uint32_t b = 0; b < ESS_NBINS; ++b) {
                ghist[b] += hb[b];
            }
        }
        auto kth_from_hist = [&](size_t k) -> double {
            size_t cum = 0;
            uint32_t target_b = 0;
            for (uint32_t b = 0; b < ESS_NBINS; ++b) {
                if (cum + ghist[b] > k) {
                    target_b = b;
                    break;
                }
                cum += ghist[b];
            }
            const size_t local_k = k - cum;
            const size_t bcount = ghist[target_b];
            std::vector<size_t> offs(num_chunks);
            size_t o = 0;
            for (size_t c = 0; c < num_chunks; ++c) {
                offs[c] = o;
                o += p_hists[c * ESS_NBINS + target_b];
            }
            std::vector<float> vals(bcount);
            float *p_vals = vals.data();
            const size_t *p_offs = offs.data();
            const uint32_t key = target_b + ESS_LO_B;
            dispatch_apply(num_chunks, q, ^(size_t c) {
                if (p_hists[c * ESS_NBINS + target_b] == 0) return;
                const size_t i0 = (c * n) / num_chunks;
                const size_t i1 = ((c + 1) * n) / num_chunks;
                size_t wp = p_offs[c];
                for (size_t i = i0; i < i1; ++i) {
                    const float ev = ess[i];
                    if ((f32_bits(ev) >> 16) == key) {
                        p_vals[wp++] = ev;
                    }
                }
            });
            std::nth_element(vals.begin(), vals.begin() + (ptrdiff_t)local_k, vals.end());
            return (double)vals[local_k];
        };
        auto pct = [&](double qpct) -> double {
            double pos = (qpct / 100.0) * (double)(n - 1);
            size_t lo = (size_t)floor(pos);
            size_t hi = (size_t)ceil(pos);
            double v0 = kth_from_hist(lo);
            if (hi == lo) return v0;
            double v1 = kth_from_hist(hi);
            return v0 + (pos - (double)lo) * (v1 - v0);
        };
        out->ess_p10 = pct(10.0);
        out->ess_p50 = pct(50.0);
        out->ess_p90 = pct(90.0);
    } else {
        std::vector<float> tmp(ess, ess + n);
        auto pct_full = [&](double qpct) -> double {
            double pos = (qpct / 100.0) * (double)(n - 1);
            size_t lo = (size_t)floor(pos);
            size_t hi = (size_t)ceil(pos);
            std::nth_element(tmp.begin(), tmp.begin() + (ptrdiff_t)lo, tmp.end());
            double v0 = (double)tmp[lo];
            if (hi == lo) return v0;
            std::nth_element(tmp.begin() + (ptrdiff_t)lo + 1, tmp.begin() + (ptrdiff_t)hi, tmp.end());
            double v1 = (double)tmp[hi];
            return v0 + (pos - (double)lo) * (v1 - v0);
        };
        out->ess_p10 = pct_full(10.0);
        out->ess_p50 = pct_full(50.0);
        out->ess_p90 = pct_full(90.0);
    }
}

int32_t tw_energy_preserve(void *raw_ctx,
                           float *out_rgb,
                           int32_t out_stride,
                           const float *ref_rgb,
                           int32_t ref_stride,
                           int32_t width,
                           int32_t height,
                           int32_t blur_radius,
                           float ratio_min,
                           float ratio_max,
                           TWEnergyStats *stats) {
    auto t0 = std::chrono::steady_clock::now();
    if (stats) {
        stats->ratio_mean = 1.0;
        stats->ratio_min = 1.0;
        stats->ratio_max = 1.0;
        stats->wall_ms = 0.0;
        stats->applied = 0;
        stats->_pad = 0;
    }
    if (!out_rgb || !ref_rgb || width <= 0 || height <= 0 || blur_radius <= 0) {
        return 0;
    }
    if (out_stride < 3 || ref_stride < 3) {
        return -1;
    }

    const size_t npix = (size_t)width * (size_t)height;
    const int ry = std::min(blur_radius, std::max(height - 1, 0));
    const int rx = std::min(blur_radius, std::max(width - 1, 0));

    std::vector<double> tmp_ar, tmp_ao, tmp_aw, tmp_br, tmp_bo, tmp_bw;
    std::vector<float> tmp_lout;
    std::vector<uint8_t> tmp_val;

    TWContext *ctx = (TWContext *)raw_ctx;
    std::vector<double> &a_ref = ctx ? ctx->ep_a_ref : tmp_ar;
    std::vector<double> &a_out = ctx ? ctx->ep_a_out : tmp_ao;
    std::vector<double> &a_w   = ctx ? ctx->ep_a_w   : tmp_aw;
    std::vector<double> &b_ref = ctx ? ctx->ep_b_ref : tmp_br;
    std::vector<double> &b_out = ctx ? ctx->ep_b_out : tmp_bo;
    std::vector<double> &b_w   = ctx ? ctx->ep_b_w   : tmp_bw;
    std::vector<float>  &lout_f = ctx ? ctx->ep_lout_f32 : tmp_lout;
    std::vector<uint8_t> &valid_u8 = ctx ? ctx->ep_valid : tmp_val;

    if (a_ref.size() < npix) a_ref.resize(npix);
    if (a_out.size() < npix) a_out.resize(npix);
    if (b_ref.size() < npix) b_ref.resize(npix);
    if (b_out.size() < npix) b_out.resize(npix);
    if (lout_f.size() < npix) lout_f.resize(npix);
    if (valid_u8.size() < npix) valid_u8.resize(npix);

    double *p_ar = a_ref.data();
    double *p_ao = a_out.data();
    float  *p_lo = lout_f.data();
    uint8_t *p_vu = valid_u8.data();

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t num_chunks = std::min<size_t>(npix, 24);
    const size_t os = (size_t)out_stride;
    const size_t rs = (size_t)ref_stride;

    // IEEE-754 upper-16-bit logarithmic histogram for [0.002f, 0.4f]
    // (0.002f -> 0x3b03126f, 0.4f -> 0x3ecccccd => 970 bins).
    constexpr float LO_THR = 0.002f;
    constexpr float HI_THR = 0.4f;
    constexpr uint32_t MID_LO_B = 0x3b03u;
    constexpr uint32_t MID_HI_B = 0x3eccu;
    constexpr uint32_t MID_NBINS = MID_HI_B - MID_LO_B + 1u;

    struct ChunkHist {
        size_t cnt_valid;
        size_t cnt_pos;
        size_t cnt_lo;
        size_t cnt_mid;
        float max_lo;
        float min_hi;
    };
    std::vector<ChunkHist> hists(num_chunks);
    std::vector<uint32_t> mbins(num_chunks * MID_NBINS, 0u);
    ChunkHist *p_hists = hists.data();
    uint32_t *p_mbins = mbins.data();

    dispatch_apply(num_chunks, q, ^(size_t c) {
        const size_t i0 = (c * npix) / num_chunks;
        const size_t i1 = ((c + 1) * npix) / num_chunks;
        size_t cv = 0, cp = 0, cl = 0, cm = 0;
        float mx_lo = -1.0f;
        float mn_hi = std::numeric_limits<float>::infinity();
        uint32_t *hb = p_mbins + c * MID_NBINS;
        for (size_t i = i0; i < i1; ++i) {
            const float *rp = ref_rgb + i * rs;
            const float *op = out_rgb + i * os;
            const float rr = rp[0], rg = rp[1], rb = rp[2];
            const float or_ = op[0], og = op[1], ob = op[2];
            const bool fin = isfinite(rr) && isfinite(rg) && isfinite(rb) &&
                             isfinite(or_) && isfinite(og) && isfinite(ob);
            const float sr0 = isfinite(rr) ? fmaxf(rr, 0.0f) : 0.0f;
            const float sr1 = isfinite(rg) ? fmaxf(rg, 0.0f) : 0.0f;
            const float sr2 = isfinite(rb) ? fmaxf(rb, 0.0f) : 0.0f;
            const float so0 = isfinite(or_) ? fmaxf(or_, 0.0f) : 0.0f;
            const float so1 = isfinite(og) ? fmaxf(og, 0.0f) : 0.0f;
            const float so2 = isfinite(ob) ? fmaxf(ob, 0.0f) : 0.0f;
            const float lr = fmaxf(((0.2126f * sr0) + (0.7152f * sr1)) + (0.0722f * sr2), 0.0f);
            const float lo = fmaxf(((0.2126f * so0) + (0.7152f * so1)) + (0.0722f * so2), 0.0f);
            const bool is_ff = (lr > 1e4f) || ((lr > 32.0f) && (lr > 12.0f * fmaxf(lo, 0.1f)));
            const bool v = fin && !is_ff;
            p_vu[i] = v ? 1u : 0u;
            p_lo[i] = lo;
            if (v) {
                ++cv;
                p_ar[i] = (double)lr;
                p_ao[i] = (double)lo;
                if (lo > 1e-4f) {
                    ++cp;
                    if (lo < LO_THR) {
                        ++cl;
                        if (lo > mx_lo) mx_lo = lo;
                    } else if (lo <= HI_THR) {
                        ++cm;
                        uint32_t b = (f32_bits(lo) >> 16) - MID_LO_B;
                        hb[b]++;
                    } else {
                        if (lo < mn_hi) mn_hi = lo;
                    }
                }
            } else {
                p_ar[i] = 0.0;
                p_ao[i] = 0.0;
            }
        }
        p_hists[c] = {cv, cp, cl, cm, mx_lo, mn_hi};
    });

    size_t total_valid = 0, total_pos = 0, total_lo = 0, total_mid = 0;
    float max_lo = -1.0f;
    float min_hi = std::numeric_limits<float>::infinity();
    for (size_t c = 0; c < num_chunks; ++c) {
        total_valid += hists[c].cnt_valid;
        total_pos   += hists[c].cnt_pos;
        total_lo    += hists[c].cnt_lo;
        total_mid   += hists[c].cnt_mid;
        if (hists[c].max_lo > max_lo) max_lo = hists[c].max_lo;
        if (hists[c].min_hi < min_hi) min_hi = hists[c].min_hi;
    }

    if (total_valid == 0 || total_pos == 0) {
        if (stats) {
            auto t1 = std::chrono::steady_clock::now();
            stats->wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return 0;
    }

    const size_t i_lo = (total_pos - 1) / 2;
    const size_t i_hi = total_pos / 2;
    double eps = 1e-5;
    if (i_hi < total_lo) {
        eps = 1e-5;
    } else if (i_lo >= total_lo + total_mid) {
        eps = 2e-3;
    } else {
        std::vector<uint32_t> ghist(MID_NBINS, 0u);
        for (size_t c = 0; c < num_chunks; ++c) {
            const uint32_t *hb = p_mbins + c * MID_NBINS;
            for (uint32_t b = 0; b < MID_NBINS; ++b) {
                ghist[b] += hb[b];
            }
        }
        auto get_kth = [&](size_t k) -> float {
            if (k < total_lo) return max_lo;
            if (k >= total_lo + total_mid) return min_hi;
            const size_t mk = k - total_lo;
            size_t cum = 0;
            uint32_t tb = 0;
            for (uint32_t b = 0; b < MID_NBINS; ++b) {
                if (cum + ghist[b] > mk) {
                    tb = b;
                    break;
                }
                cum += ghist[b];
            }
            const size_t local_k = mk - cum;
            const size_t bcount = ghist[tb];
            std::vector<size_t> offs(num_chunks);
            size_t o = 0;
            for (size_t c = 0; c < num_chunks; ++c) {
                offs[c] = o;
                o += p_mbins[c * MID_NBINS + tb];
            }
            std::vector<float> vals(bcount);
            float *p_vals = vals.data();
            const size_t *p_offs = offs.data();
            const uint32_t key = tb + MID_LO_B;
            dispatch_apply(num_chunks, q, ^(size_t c) {
                if (p_mbins[c * MID_NBINS + tb] == 0) return;
                const size_t i0 = (c * npix) / num_chunks;
                const size_t i1 = ((c + 1) * npix) / num_chunks;
                size_t wp = p_offs[c];
                for (size_t i = i0; i < i1; ++i) {
                    if (p_vu[i]) {
                        const float lo = p_lo[i];
                        if (lo >= LO_THR && lo <= HI_THR && (f32_bits(lo) >> 16) == key) {
                            p_vals[wp++] = lo;
                        }
                    }
                }
            });
            std::nth_element(vals.begin(), vals.begin() + (ptrdiff_t)local_k, vals.end());
            return vals[local_k];
        };
        float v_lo = get_kth(i_lo);
        double scale = (double)v_lo;
        if (i_hi != i_lo) {
            float v_hi = get_kth(i_hi);
            scale = (double)((v_lo + v_hi) / 2.0f);
        }
        eps = std::max(1e-5, std::min(2e-3, 0.005 * scale));
    }

    const bool all_valid = (total_valid == npix);
    double *p_aw = nullptr;
    if (all_valid) {
        double *ap[2] = {p_ar, p_ao};
        double *bp[2] = {b_ref.data(), b_out.data()};
        box_blur_2pass_multi_f64(ap, bp, 2, width, height, rx, ry, q);
    } else {
        if (a_w.size() < npix) a_w.resize(npix);
        if (b_w.size() < npix) b_w.resize(npix);
        p_aw = a_w.data();
        dispatch_apply(num_chunks, q, ^(size_t c) {
            const size_t i0 = (c * npix) / num_chunks;
            const size_t i1 = ((c + 1) * npix) / num_chunks;
            for (size_t i = i0; i < i1; ++i) {
                p_aw[i] = p_vu[i] ? 1.0 : 0.0;
            }
        });
        double *ap[3] = {p_ar, p_ao, p_aw};
        double *bp[3] = {b_ref.data(), b_out.data(), b_w.data()};
        box_blur_2pass_multi_f64(ap, bp, 3, width, height, rx, ry, q);
    }

    const double rmin_d = (double)ratio_min;
    const double rmax_d = (double)ratio_max;
    const double eps_d = eps;

    struct ChunkRatio {
        double sum;
        float mn;
        float mx;
    };
    std::vector<ChunkRatio> rstats(num_chunks);
    ChunkRatio *p_rs = rstats.data();

    dispatch_apply(num_chunks, q, ^(size_t c) {
        const size_t i0 = (c * npix) / num_chunks;
        const size_t i1 = ((c + 1) * npix) / num_chunks;
        double sum_r = 0.0;
        float mn_r = std::numeric_limits<float>::infinity();
        float mx_r = -std::numeric_limits<float>::infinity();
        if (all_valid) {
            for (size_t i = i0; i < i1; ++i) {
                const double mu_ref = (p_ar[i] > 0.0) ? p_ar[i] : 0.0;
                const double mu_out = (p_ao[i] > 0.0) ? p_ao[i] : 0.0;
                const double r_raw = (mu_ref + eps_d) / (mu_out + eps_d);
                const double r_cl = (r_raw < rmin_d) ? rmin_d : ((r_raw > rmax_d) ? rmax_d : r_raw);
                const double conf = mu_out / (mu_out + eps_d);
                const float ratio = (float)(1.0 + conf * (r_cl - 1.0));
                sum_r += (double)ratio;
                if (ratio < mn_r) mn_r = ratio;
                if (ratio > mx_r) mx_r = ratio;
                float *op = out_rgb + i * os;
                if (isfinite(op[0])) op[0] *= ratio;
                if (isfinite(op[1])) op[1] *= ratio;
                if (isfinite(op[2])) op[2] *= ratio;
            }
        } else {
            for (size_t i = i0; i < i1; ++i) {
                const double wv = p_aw[i];
                const double inv_w = 1.0 / ((wv > 1e-6) ? wv : 1e-6);
                const double er = p_ar[i] * inv_w;
                const double eo = p_ao[i] * inv_w;
                const double mu_ref = (er > 0.0) ? er : 0.0;
                const double mu_out = (eo > 0.0) ? eo : 0.0;
                const double r_raw = (mu_ref + eps_d) / (mu_out + eps_d);
                const double r_cl = (r_raw < rmin_d) ? rmin_d : ((r_raw > rmax_d) ? rmax_d : r_raw);
                const double w_cl = (wv < 0.0) ? 0.0 : ((wv > 1.0) ? 1.0 : wv);
                const double conf = w_cl * (mu_out / (mu_out + eps_d));
                const float ratio = (float)(1.0 + conf * (r_cl - 1.0));
                sum_r += (double)ratio;
                if (ratio < mn_r) mn_r = ratio;
                if (ratio > mx_r) mx_r = ratio;
                float *op = out_rgb + i * os;
                if (isfinite(op[0])) op[0] *= ratio;
                if (isfinite(op[1])) op[1] *= ratio;
                if (isfinite(op[2])) op[2] *= ratio;
            }
        }
        p_rs[c] = {sum_r, mn_r, mx_r};
    });

    if (stats) {
        double sum_all = 0.0;
        float mn_all = std::numeric_limits<float>::infinity();
        float mx_all = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < num_chunks; ++c) {
            sum_all += rstats[c].sum;
            if (rstats[c].mn < mn_all) mn_all = rstats[c].mn;
            if (rstats[c].mx > mx_all) mx_all = rstats[c].mx;
        }
        auto t1 = std::chrono::steady_clock::now();
        stats->ratio_mean = sum_all / (double)npix;
        stats->ratio_min = (double)mn_all;
        stats->ratio_max = (double)mx_all;
        stats->wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->applied = 1;
    }
    return 0;
}

int tw_is_available(char *device_name_buf, int buf_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(device_name_buf, buf_len, "");
            return 0;
        }
        if (device_name_buf && buf_len > 0) {
            snprintf(device_name_buf, (size_t)buf_len, "%s", dev.name.UTF8String);
        }
        return 1;
    }
}

void *tw_create(const char *metallib_path, const char *metal_src_path, char *err_buf, int err_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(err_buf, err_len, "MTLCreateSystemDefaultDevice() returned nil");
            return nullptr;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = nil;

        if (metallib_path && metallib_path[0] != '\0') {
            NSString *p = [NSString stringWithUTF8String:metallib_path];
            if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
                NSURL *url = [NSURL fileURLWithPath:p];
                lib = [dev newLibraryWithURL:url error:&err];
            }
        }
        if (!lib && metal_src_path && metal_src_path[0] != '\0') {
            NSString *p = [NSString stringWithUTF8String:metal_src_path];
            NSString *src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&err];
            if (!src) {
                set_err(err_buf, err_len, err ? err.localizedDescription.UTF8String : "Failed to read .metal source");
                return nullptr;
            }
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) {
            set_err(err_buf, err_len, err ? err.localizedDescription.UTF8String : "Failed to load Metal library");
            return nullptr;
        }

        auto make_pso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                char msg[256];
                snprintf(msg, sizeof(msg), "Missing Metal function: %s", name.UTF8String);
                set_err(err_buf, err_len, msg);
                return nil;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                set_err(err_buf, err_len, perr ? perr.localizedDescription.UTF8String : "Failed to create PSO");
                return nil;
            }
            return pso;
        };

        TWContext *ctx = new TWContext();
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->library = lib;
        ctx->pso_init  = make_pso(@"init_center_accum");
        ctx->pso_chain = make_pso(@"chain_motion_step");
        ctx->pso_accum = make_pso(@"accumulate_neighbor");
        ctx->pso_final = make_pso(@"finalize_frame");
        ctx->dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset(ctx->dummy.contents, 0, 64);
        ctx->counts_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        memset(ctx->counts_buf.contents, 0, 16);

        if (!ctx->queue || !ctx->pso_init || !ctx->pso_chain || !ctx->pso_accum || !ctx->pso_final) {
            delete ctx;
            return nullptr;
        }
        return (void *)ctx;
    }
}

void tw_destroy(void *raw_ctx) {
    if (!raw_ctx) return;
    @autoreleasepool {
        TWContext *ctx = (TWContext *)raw_ctx;
        delete ctx;
    }
}

int tw_denoise_frame(void *raw_ctx,
                     const TWFrameSet *fs,
                     const TWParams *in_params,
                     TWFrameOut *out,
                     char *err_buf,
                     int err_len) {
    if (!raw_ctx || !fs || !in_params || !out || !fs->frames || fs->num_frames <= 0) {
        set_err(err_buf, err_len, "Invalid null argument to tw_denoise_frame");
        return -1;
    }
    if (fs->center_index < 0 || fs->center_index >= fs->num_frames) {
        set_err(err_buf, err_len, "center_index out of range");
        return -2;
    }

    auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        TWContext *ctx = (TWContext *)raw_ctx;
        const int32_t w = in_params->width;
        const int32_t h = in_params->height;
        if (w <= 0 || h <= 0) {
            set_err(err_buf, err_len, "width and height must be positive");
            return -3;
        }
        const size_t npix = (size_t)w * (size_t)h;
        const size_t b_f1 = npix * sizeof(float);
        const size_t b_f3 = npix * 3 * sizeof(float);
        const size_t b_f4 = npix * 4 * sizeof(float);
        const size_t b_stats = npix * 20 * sizeof(float); // 5 x float4 CenterStats (80 B)

        ctx->stats_buf = ensure_buf(ctx->device, ctx->stats_buf, b_stats);
        ctx->coord_a   = ensure_buf(ctx->device, ctx->coord_a, b_f4);
        ctx->coord_b   = ensure_buf(ctx->device, ctx->coord_b, b_f4);
        ctx->out_rgba  = ensure_buf(ctx->device, ctx->out_rgba, b_f4);
        ctx->out_ess   = ensure_buf(ctx->device, ctx->out_ess, b_f1);
        ctx->out_meanw = ensure_buf(ctx->device, ctx->out_meanw, b_f1);
        ctx->out_rej   = ensure_buf(ctx->device, ctx->out_rej, b_f1);

        const size_t min_slots = std::max<size_t>((size_t)fs->num_frames, 8);
        if (ctx->slots.size() < min_slots) {
            ctx->slots.resize(min_slots);
        }

        // Map each window frame to a cached GPU slot (LRU by frame_uid).
        auto tu0 = std::chrono::steady_clock::now();
        const uint64_t seq = ++ctx->use_seq;
        std::vector<size_t> win_slot((size_t)fs->num_frames, SIZE_MAX);

        // Pass 1: claim hits so we never evict a frame needed in this window.
        for (int32_t i = 0; i < fs->num_frames; ++i) {
            const uint64_t uid = fs->frames[i].frame_uid;
            if (uid == 0) continue;
            for (size_t s = 0; s < ctx->slots.size(); ++s) {
                TWSlotBuffers &sb = ctx->slots[s];
                if (sb.uid == uid && sb.w == w && sb.h == h) {
                    sb.last_used_seq = seq;
                    win_slot[(size_t)i] = s;
                    break;
                }
            }
        }

        // Pass 2: assign LRU slots to misses and upload only missing passes.
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        for (int32_t i = 0; i < fs->num_frames; ++i) {
            const TWFramePtrs &fp = fs->frames[i];
            if (!fp.color) {
                set_err(err_buf, err_len, "Frame color pointer is null");
                return -4;
            }
            size_t sidx = win_slot[(size_t)i];
            if (sidx == SIZE_MAX) {
                size_t best = 0;
                uint64_t best_seq = UINT64_MAX;
                for (size_t s = 0; s < ctx->slots.size(); ++s) {
                    if (ctx->slots[s].last_used_seq < best_seq) {
                        best_seq = ctx->slots[s].last_used_seq;
                        best = s;
                    }
                }
                sidx = best;
                win_slot[(size_t)i] = sidx;
                TWSlotBuffers &sb = ctx->slots[sidx];
                sb.uid = fp.frame_uid;
                sb.w = w;
                sb.h = h;
                sb.uploaded_mask = 0;
                sb.last_used_seq = seq;
            }

            TWSlotBuffers &sb = ctx->slots[sidx];
            const bool force = (fp.frame_uid == 0);

            if (force || !(sb.uploaded_mask & TW_BIT_COLOR)) {
                sb.color = ensure_buf(ctx->device, sb.color, b_f4);
                memcpy(sb.color.contents, fp.color, b_f4);
                sb.uploaded_mask |= TW_BIT_COLOR;
            }
            if (fp.vector && in_params->has_vector && (force || !(sb.uploaded_mask & TW_BIT_VECTOR))) {
                sb.vector = ensure_buf(ctx->device, sb.vector, b_f4);
                memcpy(sb.vector.contents, fp.vector, b_f4);
                sb.uploaded_mask |= TW_BIT_VECTOR;
            }
            if (fp.bwd_motion && in_params->has_bwd_motion && (force || !(sb.uploaded_mask & TW_BIT_BWD_MOTION))) {
                sb.bwd_motion = ensure_buf(ctx->device, sb.bwd_motion, b_f3);
                memcpy(sb.bwd_motion.contents, fp.bwd_motion, b_f3);
                sb.uploaded_mask |= TW_BIT_BWD_MOTION;
            }
            if (fp.depth && in_params->has_depth && (force || !(sb.uploaded_mask & TW_BIT_DEPTH))) {
                sb.depth = ensure_buf(ctx->device, sb.depth, b_f1);
                memcpy(sb.depth.contents, fp.depth, b_f1);
                sb.uploaded_mask |= TW_BIT_DEPTH;
            }
            if (fp.albedo && in_params->has_albedo && (force || !(sb.uploaded_mask & TW_BIT_ALBEDO))) {
                sb.albedo = ensure_buf(ctx->device, sb.albedo, b_f3);
                memcpy(sb.albedo.contents, fp.albedo, b_f3);
                sb.uploaded_mask |= TW_BIT_ALBEDO;
            }
            if (fp.normal && in_params->has_normal && (force || !(sb.uploaded_mask & TW_BIT_NORMAL))) {
                sb.normal = ensure_buf(ctx->device, sb.normal, b_f3);
                memcpy(sb.normal.contents, fp.normal, b_f3);
                sb.uploaded_mask |= TW_BIT_NORMAL;
            }
            if (fp.obj_id && in_params->has_obj_id && (force || !(sb.uploaded_mask & TW_BIT_OBJ_ID))) {
                sb.obj_id = ensure_buf(ctx->device, sb.obj_id, b_f1);
                memcpy(sb.obj_id.contents, fp.obj_id, b_f1);
                sb.uploaded_mask |= TW_BIT_OBJ_ID;
            }
            if (fp.roughness && in_params->has_roughness && (force || !(sb.uploaded_mask & TW_BIT_ROUGHNESS))) {
                sb.roughness = ensure_buf(ctx->device, sb.roughness, b_f1);
                memcpy(sb.roughness.contents, fp.roughness, b_f1);
                sb.uploaded_mask |= TW_BIT_ROUGHNESS;
            }
            if (i == fs->center_index && in_params->has_spec_luma && (force || !(sb.uploaded_mask & TW_BIT_SPEC_LUMA))) {
                if (fp.specular_albedo) {
                    sb.spec_luma = ensure_buf(ctx->device, sb.spec_luma, b_f1);
                    compute_spec_luma_parallel(fp.specular_albedo, (float *)sb.spec_luma.contents, npix, q);
                    sb.uploaded_mask |= TW_BIT_SPEC_LUMA;
                } else if (fp.spec_luma) {
                    sb.spec_luma = ensure_buf(ctx->device, sb.spec_luma, b_f1);
                    memcpy(sb.spec_luma.contents, fp.spec_luma, b_f1);
                    sb.uploaded_mask |= TW_BIT_SPEC_LUMA;
                }
            }
        }
        auto tu1 = std::chrono::steady_clock::now();
        out->upload_ms = std::chrono::duration<double, std::milli>(tu1 - tu0).count();

        auto safe_buf = [&](id<MTLBuffer> b) -> id<MTLBuffer> {
            return b ? b : ctx->dummy;
        };

        const TWSlotBuffers &sc = ctx->slots[win_slot[(size_t)fs->center_index]];
        TWParams params = *in_params;
        params.total_neighbors = fs->num_frames - 1;

        memset(ctx->counts_buf.contents, 0, 16);

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        MTLSize grid = MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1);
        MTLSize tg   = MTLSizeMake(16, 16, 1);

        // 1. Initialize center accumulators + 3x3 log-YCoCg stats + gloss/smooth-SSS flags.
        [enc setComputePipelineState:ctx->pso_init];
        [enc setBuffer:sc.color offset:0 atIndex:0];
        [enc setBuffer:safe_buf(sc.albedo) offset:0 atIndex:1];
        [enc setBuffer:safe_buf(sc.normal) offset:0 atIndex:2];
        [enc setBuffer:safe_buf(sc.depth)  offset:0 atIndex:3];
        [enc setBuffer:safe_buf(sc.roughness) offset:0 atIndex:4];
        [enc setBuffer:safe_buf(sc.spec_luma) offset:0 atIndex:5];
        [enc setBuffer:ctx->stats_buf offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(TWParams) atIndex:7];
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];

        // 2. Chain & accumulate backward (center-1, center-2, ...) and forward (center+1, center+2, ...).
        for (int dir : {-1, +1}) {
            id<MTLBuffer> cur_in  = ctx->coord_a;
            id<MTLBuffer> cur_out = ctx->coord_b;
            int step = 1;
            for (int idx = fs->center_index + dir;
                 idx >= 0 && idx < fs->num_frames;
                 idx += dir, ++step)
            {
                const int prev_idx = idx - dir;
                const TWSlotBuffers &s_src = ctx->slots[win_slot[(size_t)prev_idx]];
                const TWSlotBuffers &s_dst = ctx->slots[win_slot[(size_t)idx]];

                TWParams sp = params;
                sp.dt = idx - fs->center_index;
                sp.step_index = step;
                sp.direction = dir;

                [enc setComputePipelineState:ctx->pso_chain];
                [enc setBuffer:cur_in offset:0 atIndex:0];
                [enc setBuffer:safe_buf(s_src.vector) offset:0 atIndex:1];
                [enc setBuffer:safe_buf(s_dst.vector) offset:0 atIndex:2];
                [enc setBuffer:safe_buf(s_src.bwd_motion) offset:0 atIndex:3];
                [enc setBuffer:ctx->stats_buf offset:0 atIndex:4];
                [enc setBuffer:cur_out offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(TWParams) atIndex:6];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];

                [enc setComputePipelineState:ctx->pso_accum];
                [enc setBuffer:cur_out offset:0 atIndex:0];
                [enc setBuffer:s_dst.color offset:0 atIndex:1];
                [enc setBuffer:safe_buf(s_dst.albedo) offset:0 atIndex:2];
                [enc setBuffer:safe_buf(s_dst.normal) offset:0 atIndex:3];
                [enc setBuffer:safe_buf(s_dst.depth)  offset:0 atIndex:4];
                [enc setBuffer:safe_buf(s_dst.obj_id) offset:0 atIndex:5];
                [enc setBuffer:safe_buf(s_dst.roughness) offset:0 atIndex:6];
                [enc setBuffer:sc.color offset:0 atIndex:7];
                [enc setBuffer:safe_buf(sc.albedo) offset:0 atIndex:8];
                [enc setBuffer:safe_buf(sc.normal) offset:0 atIndex:9];
                [enc setBuffer:safe_buf(sc.depth)  offset:0 atIndex:10];
                [enc setBuffer:safe_buf(sc.obj_id) offset:0 atIndex:11];
                [enc setBuffer:safe_buf(sc.roughness) offset:0 atIndex:12];
                [enc setBuffer:safe_buf(sc.bwd_motion) offset:0 atIndex:13];
                [enc setBuffer:ctx->stats_buf offset:0 atIndex:14];
                [enc setBytes:&sp length:sizeof(TWParams) atIndex:15];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];

                std::swap(cur_in, cur_out);
            }
        }

        // 3. Finalize (normalize, inverse tonemap, remodulate, compute Kish ESS, reduce aux counts).
        [enc setComputePipelineState:ctx->pso_final];
        [enc setBuffer:ctx->stats_buf offset:0 atIndex:0];
        [enc setBuffer:sc.color offset:0 atIndex:1];
        [enc setBuffer:safe_buf(sc.albedo) offset:0 atIndex:2];
        [enc setBuffer:ctx->out_rgba  offset:0 atIndex:3];
        [enc setBuffer:ctx->out_ess   offset:0 atIndex:4];
        [enc setBuffer:ctx->out_meanw offset:0 atIndex:5];
        [enc setBuffer:ctx->out_rej   offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(TWParams) atIndex:7];
        [enc setBuffer:ctx->counts_buf offset:0 atIndex:8];
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLCommandBufferStatusCompleted) {
            set_err(err_buf, err_len,
                    cmd.error ? cmd.error.localizedDescription.UTF8String : "Metal command buffer failed");
            return -5;
        }

        memcpy(out->out_rgba,  ctx->out_rgba.contents,  b_f4);
        memcpy(out->out_ess,   ctx->out_ess.contents,   b_f1);
        memcpy(out->out_meanw, ctx->out_meanw.contents, b_f1);
        memcpy(out->out_rej,   ctx->out_rej.contents,   b_f1);

        const uint32_t *cnts = (const uint32_t *)ctx->counts_buf.contents;
        out->sky_count        = cnts[0];
        out->vol_count        = cnts[1];
        out->gloss_count      = cnts[2];
        out->smooth_sss_count = cnts[3];

        double gpu_s = (cmd.GPUEndTime > cmd.GPUStartTime) ? (cmd.GPUEndTime - cmd.GPUStartTime) : 0.0;
        out->gpu_ms = gpu_s * 1000.0;
    }

    auto t1 = std::chrono::steady_clock::now();
    out->wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

} // extern "C"