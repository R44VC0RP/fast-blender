// Standalone Objective-C++ wrapper around Apple MTLFXTemporalDenoisedScaler
// (Xcode 27.2 SDK, macOS 26.0+).
//
// Exports a flat C ABI (metalfx_denoise.h) callable from Python via ctypes or C/C++.
// When compiled with -DMFX_BUILD_CLI, also builds the standalone `metalfx_denoise`
// inspection/probe CLI tool (with zero GPU dispatches on --help/--version/--probe).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>

#include "metalfx_denoise.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr float kFp16Max = 65504.0f;
constexpr size_t kRowAlignment = 256;

inline size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

inline void write_error(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0) return;
    if (!msg) {
        buf[0] = '\0';
        return;
    }
    snprintf(buf, cap, "%s", msg);
}

inline void copy_cstr(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, cap, "%s", src);
}

inline uint16_t float_to_fp16_bits(float v) {
    if (!std::isfinite(v)) v = 0.0f;
    v = std::clamp(v, -kFp16Max, kFp16Max);
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

#if !defined(__aarch64__)
inline float fp16_bits_to_float(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}
#endif

inline uint8_t float_to_unorm8(float v) {
    if (!std::isfinite(v)) return 0;
    v = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

inline simd_float4x4 row_major_to_simd(const float m[16]) {
    simd_float4x4 out;
    out.columns[0] = simd_make_float4(m[0], m[4], m[8],  m[12]);
    out.columns[1] = simd_make_float4(m[1], m[5], m[9],  m[13]);
    out.columns[2] = simd_make_float4(m[2], m[6], m[10], m[14]);
    out.columns[3] = simd_make_float4(m[3], m[7], m[11], m[15]);
    return out;
}

inline simd_float4x4 make_default_projection(uint32_t w, uint32_t h, bool depth_reversed) {
    // Right-handed view (+X right, +Y up, -Z forward) -> Metal NDC (z in [0, 1]).
    const float aspect = (h > 0) ? (static_cast<float>(w) / static_cast<float>(h)) : 1.0f;
    const float fov_y = 39.597752f * static_cast<float>(M_PI) / 180.0f; // 50mm lens on 36x24mm full-frame
    const float f_y = 1.0f / std::tan(0.5f * fov_y);
    const float f_x = f_y / aspect;
    const float n = 0.1f;
    const float f = 1000.0f;
    const float inv_fn = 1.0f / (f - n);

    float m[16] = {};
    m[0] = f_x;
    m[5] = f_y;
    if (depth_reversed) {
        // z_ndc = n * (f - d) / (d * (f - n)), near -> 1, far -> 0
        m[10] = n * inv_fn;
        m[11] = (f * n) * inv_fn;
    } else {
        // z_ndc = f * (d - n) / (d * (f - n)), near -> 0, far -> 1
        m[10] = -f * inv_fn;
        m[11] = -(f * n) * inv_fn;
    }
    m[14] = -1.0f;
    return row_major_to_simd(m);
}

inline size_t bytes_per_pixel(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Unorm:      return 1;
        case MTLPixelFormatR16Float:     return 2;
        case MTLPixelFormatRG16Float:    return 4;
        case MTLPixelFormatR32Float:     return 4;
        case MTLPixelFormatDepth32Float: return 4;
        case MTLPixelFormatRGBA8Unorm:   return 4;
        case MTLPixelFormatRGBA16Float:  return 8;
        case MTLPixelFormatRG32Float:    return 8;
        case MTLPixelFormatRGBA32Float:  return 16;
        default:                         return 0;
    }
}

struct StagingTex {
    id<MTLTexture> tex = nil;
    id<MTLBuffer> buf = nil;
    MTLPixelFormat format = MTLPixelFormatInvalid;
    MTLTextureUsage usage = MTLTextureUsageUnknown;
    uint32_t width = 0;
    uint32_t height = 0;
    size_t row_bytes = 0;
    size_t total_bytes = 0;
    bool is_depth = false;

    bool allocate(id<MTLDevice> dev, uint32_t w, uint32_t h,
                  MTLPixelFormat fmt, MTLTextureUsage min_usage,
                  const char *label, char *err_buf, size_t err_cap) {
        const size_t bpp = bytes_per_pixel(fmt);
        if (bpp == 0 || w == 0 || h == 0) {
            char tmp[256];
            snprintf(tmp, sizeof(tmp), "Unsupported pixel format %u or size %ux%u for %s",
                     static_cast<unsigned>(fmt), w, h, label);
            write_error(err_buf, err_cap, tmp);
            return false;
        }
        format = fmt;
        usage = min_usage;
        width = w;
        height = h;
        row_bytes = align_up(static_cast<size_t>(w) * bpp, kRowAlignment);
        total_bytes = row_bytes * static_cast<size_t>(h);
        is_depth = (fmt == MTLPixelFormatDepth32Float);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = min_usage;
        tex = [dev newTextureWithDescriptor:td];
        if (!tex) {
            char tmp[256];
            snprintf(tmp, sizeof(tmp), "Failed to allocate private MTLTexture '%s' (%ux%u, fmt=%s, usage=0x%x)",
                     label, w, h, mfx_pixel_format_name(static_cast<uint32_t>(fmt)),
                     static_cast<unsigned>(min_usage));
            write_error(err_buf, err_cap, tmp);
            return false;
        }
        tex.label = [NSString stringWithUTF8String:label];

        buf = [dev newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            char tmp[256];
            snprintf(tmp, sizeof(tmp), "Failed to allocate shared staging MTLBuffer '%s' (%zu bytes)",
                     label, total_bytes);
            write_error(err_buf, err_cap, tmp);
            return false;
        }
        buf.label = [NSString stringWithFormat:@"%s_staging", label];
        return true;
    }

    void encode_upload(id<MTLBlitCommandEncoder> blit) const {
        if (!tex || !buf) return;
        const MTLBlitOption opt = is_depth ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
        [blit copyFromBuffer:buf
                sourceOffset:0
           sourceBytesPerRow:row_bytes
         sourceBytesPerImage:total_bytes
                  sourceSize:MTLSizeMake(width, height, 1)
                   toTexture:tex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)
                     options:opt];
    }

    void encode_readback(id<MTLBlitCommandEncoder> blit) const {
        if (!tex || !buf) return;
        const MTLBlitOption opt = is_depth ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
        [blit copyFromTexture:tex
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(width, height, 1)
                     toBuffer:buf
            destinationOffset:0
       destinationBytesPerRow:row_bytes
     destinationBytesPerImage:total_bytes
                      options:opt];
    }
};

// Pack RGBA float32 -> RGBA16Float or RGBA32Float with RGB scaling, NaN/Inf sanitization, and stats.
void pack_color_rgba(const StagingTex &dst,
                     const float *src,
                     float rgb_scale,
                     uint64_t &non_finite_count,
                     uint64_t &clamped_fp16_count) {
    uint8_t *base = static_cast<uint8_t *>(dst.buf.contents);
    const uint32_t w = dst.width;
    const uint32_t h = dst.height;
    uint64_t nf = 0;
    uint64_t cl = 0;

    if (dst.format == MTLPixelFormatRGBA16Float) {
#if defined(__aarch64__)
        const float32x4_t v_scale = {rgb_scale, rgb_scale, rgb_scale, 1.0f};
        const float32x4_t v_fallback = {0.0f, 0.0f, 0.0f, 1.0f};
        const float32x4_t v_max = vdupq_n_f32(kFp16Max);
        const float32x4_t v_min = vdupq_n_f32(-kFp16Max);
        const float32x4_t v_inf = vdupq_n_f32(INFINITY);
#endif
        for (uint32_t y = 0; y < h; ++y) {
            const float *srow = src + static_cast<size_t>(y) * w * 4;
            uint16_t *drow = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(y) * dst.row_bytes);
            uint32_t x = 0;
#if defined(__aarch64__)
            for (; x < w; ++x) {
                float32x4_t v = vld1q_f32(srow + static_cast<size_t>(x) * 4);
                // Detect finite: |v| < +inf (false for NaN, +inf, -inf).
                uint32x4_t finite_mask = vcltq_f32(vabsq_f32(v), v_inf);
                if (vminvq_u32(finite_mask) == 0) {
                    for (int c = 0; c < 4; ++c) {
                        if (!std::isfinite(srow[static_cast<size_t>(x) * 4 + c])) ++nf;
                    }
                    v = vbslq_f32(finite_mask, v, v_fallback);
                }
                v = vmulq_f32(v, v_scale);
                // Check post-scale finiteness & FP16 range.
                uint32x4_t in_range = vcleq_f32(vabsq_f32(v), v_max);
                if (vminvq_u32(in_range) == 0) {
                    float tmp[4];
                    vst1q_f32(tmp, v);
                    for (int c = 0; c < 3; ++c) {
                        if (std::isfinite(tmp[c]) && std::fabs(tmp[c]) > kFp16Max) ++cl;
                        else if (!std::isfinite(tmp[c])) ++cl;
                    }
                    v = vmaxq_f32(v_min, vminq_f32(v_max, v));
                }
                float16x4_t h4 = vcvt_f16_f32(v);
                vst1_f16(reinterpret_cast<float16_t *>(drow + static_cast<size_t>(x) * 4), h4);
            }
#else
            for (; x < w; ++x) {
                for (int c = 0; c < 4; ++c) {
                    float v = srow[static_cast<size_t>(x) * 4 + c];
                    if (!std::isfinite(v)) {
                        ++nf;
                        v = (c == 3) ? 1.0f : 0.0f;
                    } else if (c < 3) {
                        v *= rgb_scale;
                        if (!std::isfinite(v) || std::fabs(v) > kFp16Max) {
                            ++cl;
                            v = std::clamp(std::isfinite(v) ? v : std::copysign(kFp16Max, v), -kFp16Max, kFp16Max);
                        }
                    }
                    drow[static_cast<size_t>(x) * 4 + c] = float_to_fp16_bits(v);
                }
            }
#endif
        }
    } else if (dst.format == MTLPixelFormatRGBA32Float) {
        for (uint32_t y = 0; y < h; ++y) {
            const float *srow = src + static_cast<size_t>(y) * w * 4;
            float *drow = reinterpret_cast<float *>(base + static_cast<size_t>(y) * dst.row_bytes);
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(x) * 4;
                for (int c = 0; c < 4; ++c) {
                    float v = srow[idx + c];
                    if (!std::isfinite(v)) {
                        ++nf;
                        v = (c == 3) ? 1.0f : 0.0f;
                    } else if (c < 3) {
                        v *= rgb_scale;
                    }
                    drow[idx + c] = v;
                }
            }
        }
    }
    non_finite_count = nf;
    clamped_fp16_count = cl;
}

void unpack_color_rgba(const StagingTex &src,
                       float *dst,
                       float inv_rgb_scale,
                       uint64_t &non_finite_count) {
    const uint8_t *base = static_cast<const uint8_t *>(src.buf.contents);
    const uint32_t w = src.width;
    const uint32_t h = src.height;
    uint64_t nf = 0;

    if (src.format == MTLPixelFormatRGBA16Float) {
#if defined(__aarch64__)
        const float32x4_t v_inv = {inv_rgb_scale, inv_rgb_scale, inv_rgb_scale, 1.0f};
        const float32x4_t v_fallback = {0.0f, 0.0f, 0.0f, 1.0f};
        const float32x4_t v_inf = vdupq_n_f32(INFINITY);
#endif
        for (uint32_t y = 0; y < h; ++y) {
            const uint16_t *srow = reinterpret_cast<const uint16_t *>(base + static_cast<size_t>(y) * src.row_bytes);
            float *drow = dst + static_cast<size_t>(y) * w * 4;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(x) * 4;
#if defined(__aarch64__)
                float16x4_t h4 = vld1_f16(reinterpret_cast<const float16_t *>(srow + idx));
                float32x4_t v = vcvt_f32_f16(h4);
                v = vmulq_f32(v, v_inv);
                uint32x4_t finite_mask = vcltq_f32(vabsq_f32(v), v_inf);
                if (vminvq_u32(finite_mask) == 0) {
                    float tmp[4];
                    vst1q_f32(tmp, v);
                    for (int c = 0; c < 4; ++c) {
                        if (!std::isfinite(tmp[c])) ++nf;
                    }
                    v = vbslq_f32(finite_mask, v, v_fallback);
                }
                vst1q_f32(drow + idx, v);
#else
                for (int c = 0; c < 4; ++c) {
                    float v = fp16_bits_to_float(srow[idx + c]);
                    if (c < 3) v *= inv_rgb_scale;
                    if (!std::isfinite(v)) {
                        ++nf;
                        v = (c == 3) ? 1.0f : 0.0f;
                    }
                    drow[idx + c] = v;
                }
#endif
            }
        }
    } else if (src.format == MTLPixelFormatRGBA32Float) {
        for (uint32_t y = 0; y < h; ++y) {
            const float *srow = reinterpret_cast<const float *>(base + static_cast<size_t>(y) * src.row_bytes);
            float *drow = dst + static_cast<size_t>(y) * w * 4;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(x) * 4;
                for (int c = 0; c < 4; ++c) {
                    float v = srow[idx + c];
                    if (c < 3) v *= inv_rgb_scale;
                    if (!std::isfinite(v)) {
                        ++nf;
                        v = (c == 3) ? 1.0f : 0.0f;
                    }
                    drow[idx + c] = v;
                }
            }
        }
    }
    non_finite_count = nf;
}

void pack_rgb_to_rgba(const StagingTex &dst,
                      const float *src_rgb,
                      float def_r, float def_g, float def_b, float def_a,
                      bool clamp_nonneg) {
    uint8_t *base = static_cast<uint8_t *>(dst.buf.contents);
    const uint32_t w = dst.width;
    const uint32_t h = dst.height;

    if (dst.format == MTLPixelFormatRGBA16Float) {
        const uint16_t dr = float_to_fp16_bits(def_r);
        const uint16_t dg = float_to_fp16_bits(def_g);
        const uint16_t db = float_to_fp16_bits(def_b);
        const uint16_t da = float_to_fp16_bits(def_a);
        if (!src_rgb) {
            for (uint32_t y = 0; y < h; ++y) {
                uint16_t *drow = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(y) * dst.row_bytes);
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t di = static_cast<size_t>(x) * 4;
                    drow[di + 0] = dr;
                    drow[di + 1] = dg;
                    drow[di + 2] = db;
                    drow[di + 3] = da;
                }
            }
            return;
        }
#if defined(__aarch64__)
        const float32x4_t v_min = vdupq_n_f32(clamp_nonneg ? 0.0f : -kFp16Max);
        const float32x4_t v_max = vdupq_n_f32(kFp16Max);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_inf = vdupq_n_f32(INFINITY);
#endif
        for (uint32_t y = 0; y < h; ++y) {
            const float *srow = src_rgb + static_cast<size_t>(y) * w * 3;
            uint16_t *drow = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(y) * dst.row_bytes);
            for (uint32_t x = 0; x < w; ++x) {
                const size_t si = static_cast<size_t>(x) * 3;
                const size_t di = static_cast<size_t>(x) * 4;
#if defined(__aarch64__)
                float32x4_t v = {srow[si + 0], srow[si + 1], srow[si + 2], def_a};
                uint32x4_t fm = vcltq_f32(vabsq_f32(v), v_inf);
                v = vbslq_f32(fm, v, v_zero);
                v = vmaxq_f32(v_min, vminq_f32(v_max, v));
                vst1_f16(reinterpret_cast<float16_t *>(drow + di), vcvt_f16_f32(v));
#else
                float r = std::isfinite(srow[si + 0]) ? srow[si + 0] : 0.0f;
                float g = std::isfinite(srow[si + 1]) ? srow[si + 1] : 0.0f;
                float b = std::isfinite(srow[si + 2]) ? srow[si + 2] : 0.0f;
                if (clamp_nonneg) {
                    r = std::max(0.0f, r);
                    g = std::max(0.0f, g);
                    b = std::max(0.0f, b);
                }
                drow[di + 0] = float_to_fp16_bits(r);
                drow[di + 1] = float_to_fp16_bits(g);
                drow[di + 2] = float_to_fp16_bits(b);
                drow[di + 3] = da;
#endif
            }
        }
    } else if (dst.format == MTLPixelFormatRGBA8Unorm) {
        const uint8_t dr = float_to_unorm8(def_r);
        const uint8_t dg = float_to_unorm8(def_g);
        const uint8_t db = float_to_unorm8(def_b);
        const uint8_t da = float_to_unorm8(def_a);
        for (uint32_t y = 0; y < h; ++y) {
            uint8_t *drow = base + static_cast<size_t>(y) * dst.row_bytes;
            if (!src_rgb) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t di = static_cast<size_t>(x) * 4;
                    drow[di + 0] = dr;
                    drow[di + 1] = dg;
                    drow[di + 2] = db;
                    drow[di + 3] = da;
                }
            } else {
                const float *srow = src_rgb + static_cast<size_t>(y) * w * 3;
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t si = static_cast<size_t>(x) * 3;
                    const size_t di = static_cast<size_t>(x) * 4;
                    drow[di + 0] = float_to_unorm8(srow[si + 0]);
                    drow[di + 1] = float_to_unorm8(srow[si + 1]);
                    drow[di + 2] = float_to_unorm8(srow[si + 2]);
                    drow[di + 3] = da;
                }
            }
        }
    }
}

void pack_rg(const StagingTex &dst, const float *src_rg, float def_x, float def_y) {
    uint8_t *base = static_cast<uint8_t *>(dst.buf.contents);
    const uint32_t w = dst.width;
    const uint32_t h = dst.height;

    if (dst.format == MTLPixelFormatRG16Float) {
        const uint16_t dx = float_to_fp16_bits(def_x);
        const uint16_t dy = float_to_fp16_bits(def_y);
        for (uint32_t y = 0; y < h; ++y) {
            uint16_t *drow = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(y) * dst.row_bytes);
            if (!src_rg) {
                for (uint32_t x = 0; x < w; ++x) {
                    drow[static_cast<size_t>(x) * 2 + 0] = dx;
                    drow[static_cast<size_t>(x) * 2 + 1] = dy;
                }
            } else {
                const float *srow = src_rg + static_cast<size_t>(y) * w * 2;
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(x) * 2;
                    drow[i + 0] = float_to_fp16_bits(srow[i + 0]);
                    drow[i + 1] = float_to_fp16_bits(srow[i + 1]);
                }
            }
        }
    } else if (dst.format == MTLPixelFormatRG32Float) {
        for (uint32_t y = 0; y < h; ++y) {
            float *drow = reinterpret_cast<float *>(base + static_cast<size_t>(y) * dst.row_bytes);
            if (!src_rg) {
                for (uint32_t x = 0; x < w; ++x) {
                    drow[static_cast<size_t>(x) * 2 + 0] = def_x;
                    drow[static_cast<size_t>(x) * 2 + 1] = def_y;
                }
            } else {
                const float *srow = src_rg + static_cast<size_t>(y) * w * 2;
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(x) * 2;
                    drow[i + 0] = std::isfinite(srow[i + 0]) ? srow[i + 0] : 0.0f;
                    drow[i + 1] = std::isfinite(srow[i + 1]) ? srow[i + 1] : 0.0f;
                }
            }
        }
    }
}

void pack_scalar(const StagingTex &dst,
                 const float *src_r,
                 float def_val,
                 float clamp_lo,
                 float clamp_hi) {
    uint8_t *base = static_cast<uint8_t *>(dst.buf.contents);
    const uint32_t w = dst.width;
    const uint32_t h = dst.height;

    if (dst.format == MTLPixelFormatR32Float || dst.format == MTLPixelFormatDepth32Float) {
        for (uint32_t y = 0; y < h; ++y) {
            float *drow = reinterpret_cast<float *>(base + static_cast<size_t>(y) * dst.row_bytes);
            if (!src_r) {
                std::fill_n(drow, w, def_val);
            } else {
                const float *srow = src_r + static_cast<size_t>(y) * w;
                for (uint32_t x = 0; x < w; ++x) {
                    float v = srow[x];
                    drow[x] = std::isfinite(v) ? std::clamp(v, clamp_lo, clamp_hi) : def_val;
                }
            }
        }
    } else if (dst.format == MTLPixelFormatR16Float) {
        const uint16_t dv = float_to_fp16_bits(std::clamp(def_val, clamp_lo, clamp_hi));
        for (uint32_t y = 0; y < h; ++y) {
            uint16_t *drow = reinterpret_cast<uint16_t *>(base + static_cast<size_t>(y) * dst.row_bytes);
            if (!src_r) {
                std::fill_n(drow, w, dv);
            } else {
                const float *srow = src_r + static_cast<size_t>(y) * w;
                for (uint32_t x = 0; x < w; ++x) {
                    float v = srow[x];
                    v = std::isfinite(v) ? std::clamp(v, clamp_lo, clamp_hi) : def_val;
                    drow[x] = float_to_fp16_bits(v);
                }
            }
        }
    } else if (dst.format == MTLPixelFormatR8Unorm) {
        const uint8_t dv = float_to_unorm8(def_val);
        for (uint32_t y = 0; y < h; ++y) {
            uint8_t *drow = base + static_cast<size_t>(y) * dst.row_bytes;
            if (!src_r) {
                std::memset(drow, dv, w);
            } else {
                const float *srow = src_r + static_cast<size_t>(y) * w;
                for (uint32_t x = 0; x < w; ++x) {
                    float v = srow[x];
                    drow[x] = std::isfinite(v) ? float_to_unorm8(v) : dv;
                }
            }
        }
    }
}

API_AVAILABLE(macos(26.0))
MTLTextureUsage query_reactive_usage(id<MTLFXTemporalDenoisedScaler> scaler) {
    if (@available(macOS 27.0, *)) {
        return scaler.reactiveMaskTextureUsage;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        return scaler.reactiveTextureUsage;
#pragma clang diagnostic pop
    }
}

struct FormatCombo {
    MTLPixelFormat color;
    MTLPixelFormat output;
    MTLPixelFormat depth;
    MTLPixelFormat motion;
    MTLPixelFormat albedo;
    MTLPixelFormat normal;
    MTLPixelFormat roughness;
    MTLPixelFormat reactive;
    MTLPixelFormat spec_hit;
    MTLPixelFormat strength;
};

} // namespace

struct MfxContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLFXTemporalDenoisedScaler> scaler API_AVAILABLE(macos(26.0)) = nil;

    StagingTex color;
    StagingTex depth;
    StagingTex motion;
    StagingTex diffuse_albedo;
    StagingTex specular_albedo;
    StagingTex normal;
    StagingTex roughness;
    StagingTex specular_hit_dist;
    StagingTex reactive_mask;
    StagingTex denoise_strength;
    StagingTex exposure; // 1x1 R16Float when auto_exposure == 0
    StagingTex output;

    MfxInfo info = {};
    bool force_reset = true;
    uint64_t frame_counter = 0;
};

extern "C" {

int32_t mfx_abi_version(void) {
    return MFX_ABI_VERSION;
}

const char *mfx_pixel_format_name(uint32_t pixel_format) {
    switch (static_cast<MTLPixelFormat>(pixel_format)) {
        case MTLPixelFormatInvalid:      return "Invalid";
        case MTLPixelFormatR8Unorm:      return "R8Unorm";
        case MTLPixelFormatR16Float:     return "R16Float";
        case MTLPixelFormatRG16Float:    return "RG16Float";
        case MTLPixelFormatR32Float:     return "R32Float";
        case MTLPixelFormatDepth32Float: return "Depth32Float";
        case MTLPixelFormatRGBA8Unorm:   return "RGBA8Unorm";
        case MTLPixelFormatRGBA16Float:  return "RGBA16Float";
        case MTLPixelFormatRG32Float:    return "RG32Float";
        case MTLPixelFormatRGBA32Float:  return "RGBA32Float";
        default:                         return "Other";
    }
}

void mfx_usage_to_string(uint32_t usage, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    buf[0] = '\0';
    struct Flag { MTLTextureUsage bit; const char *name; };
    static const Flag kFlags[] = {
        {MTLTextureUsageShaderRead,      "ShaderRead"},
        {MTLTextureUsageShaderWrite,     "ShaderWrite"},
        {MTLTextureUsageRenderTarget,    "RenderTarget"},
        {MTLTextureUsagePixelFormatView, "PixelFormatView"},
        {MTLTextureUsageShaderAtomic,    "ShaderAtomic"},
    };
    size_t pos = 0;
    for (const auto &f : kFlags) {
        if ((usage & f.bit) != 0) {
            int n = snprintf(buf + pos, (pos < cap) ? (cap - pos) : 0,
                             "%s%s", (pos > 0) ? "|" : "", f.name);
            if (n > 0) pos = std::min(cap - 1, pos + static_cast<size_t>(n));
        }
    }
    if (pos == 0) {
        snprintf(buf, cap, "None");
    }
}

int32_t mfx_query_device(MfxDeviceInfo *out_info) {
    if (!out_info) return MFX_ERR_INVALID_ARG;
    std::memset(out_info, 0, sizeof(*out_info));

    @autoreleasepool {
        NSOperatingSystemVersion os = [[NSProcessInfo processInfo] operatingSystemVersion];
        snprintf(out_info->os_version, sizeof(out_info->os_version),
                 "%ld.%ld.%ld",
                 static_cast<long>(os.majorVersion),
                 static_cast<long>(os.minorVersion),
                 static_cast<long>(os.patchVersion));

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return MFX_ERR_NO_DEVICE;

        copy_cstr(out_info->device_name, sizeof(out_info->device_name), dev.name.UTF8String);
        copy_cstr(out_info->architecture, sizeof(out_info->architecture), dev.architecture.name.UTF8String);
        out_info->registry_id = static_cast<uint64_t>(dev.registryID);
        out_info->max_buffer_length = static_cast<uint64_t>(dev.maxBufferLength);
        out_info->has_unified_memory = dev.hasUnifiedMemory ? 1 : 0;
        out_info->supports_raytracing = dev.supportsRaytracing ? 1 : 0;

        if (@available(macOS 26.0, *)) {
            const BOOL sup = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev];
            const BOOL sup4 = [MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:dev];
            out_info->supports_denoised_scaler = sup ? 1 : 0;
            out_info->supports_metal4_fx = sup4 ? 1 : 0;
            if (sup) {
                out_info->min_scale = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:dev];
                out_info->max_scale = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
            }
            return MFX_OK;
        }
        return MFX_ERR_UNSUPPORTED_OS;
    }
}

MfxContext *mfx_create(const MfxConfig *cfg,
                       MfxInfo *out_info,
                       char *err_buf,
                       size_t err_cap) {
    write_error(err_buf, err_cap, "");
    if (!cfg || cfg->input_width == 0 || cfg->input_height == 0 ||
        cfg->output_width == 0 || cfg->output_height == 0) {
        write_error(err_buf, err_cap, "Invalid MfxConfig: input/output dimensions must be > 0.");
        return nullptr;
    }

    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            auto t0 = std::chrono::steady_clock::now();

            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                write_error(err_buf, err_cap, "MTLCreateSystemDefaultDevice() returned nil.");
                return nullptr;
            }
            if (![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev]) {
                char tmp[256];
                snprintf(tmp, sizeof(tmp),
                         "MTLFXTemporalDenoisedScaler is not supported on Metal device '%s'.",
                         dev.name.UTF8String);
                write_error(err_buf, err_cap, tmp);
                return nullptr;
            }

            const float min_scale = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:dev];
            const float max_scale = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
            const float sx = static_cast<float>(cfg->output_width) / static_cast<float>(cfg->input_width);
            const float sy = static_cast<float>(cfg->output_height) / static_cast<float>(cfg->input_height);
            constexpr float kEps = 1e-4f;
            if (sx < min_scale - kEps || sx > max_scale + kEps ||
                sy < min_scale - kEps || sy > max_scale + kEps) {
                char tmp[256];
                snprintf(tmp, sizeof(tmp),
                         "Requested scale (%.4fx, %.4fx) for %ux%u -> %ux%u is outside device range [%.4f, %.4f].",
                         sx, sy, cfg->input_width, cfg->input_height,
                         cfg->output_width, cfg->output_height, min_scale, max_scale);
                write_error(err_buf, err_cap, tmp);
                return nullptr;
            }

            // Build ordered format fallback candidates (signed FP16 normals always preserved!).
            std::vector<MTLPixelFormat> color_fmts = cfg->prefer_fp32_color
                ? std::vector<MTLPixelFormat>{MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA16Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatRGBA16Float};
            std::vector<MTLPixelFormat> depth_fmts = cfg->prefer_depth32_format
                ? std::vector<MTLPixelFormat>{MTLPixelFormatDepth32Float, MTLPixelFormatR32Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatR32Float, MTLPixelFormatDepth32Float};
            std::vector<MTLPixelFormat> motion_fmts = cfg->prefer_fp32_motion
                ? std::vector<MTLPixelFormat>{MTLPixelFormatRG32Float, MTLPixelFormatRG16Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatRG16Float, MTLPixelFormatRG32Float};
            std::vector<MTLPixelFormat> albedo_fmts = {MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA8Unorm};
            std::vector<MTLPixelFormat> rough_fmts = {MTLPixelFormatR16Float, MTLPixelFormatR8Unorm};
            std::vector<MTLPixelFormat> react_fmts = cfg->enable_reactive_mask
                ? std::vector<MTLPixelFormat>{MTLPixelFormatR8Unorm, MTLPixelFormatR16Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatInvalid};
            std::vector<MTLPixelFormat> hit_fmts = cfg->enable_specular_hit_distance
                ? std::vector<MTLPixelFormat>{MTLPixelFormatR16Float, MTLPixelFormatR32Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatInvalid};
            std::vector<MTLPixelFormat> strength_fmts = cfg->enable_denoise_strength_mask
                ? std::vector<MTLPixelFormat>{MTLPixelFormatR8Unorm, MTLPixelFormatR16Float, MTLPixelFormatR32Float}
                : std::vector<MTLPixelFormat>{MTLPixelFormatInvalid};

            id<MTLFXTemporalDenoisedScaler> scaler = nil;
            FormatCombo chosen = {};

            for (MTLPixelFormat cf : color_fmts) {
                for (MTLPixelFormat df : depth_fmts) {
                    for (MTLPixelFormat mf : motion_fmts) {
                        for (MTLPixelFormat af : albedo_fmts) {
                            for (MTLPixelFormat rf : rough_fmts) {
                                for (MTLPixelFormat rmf : react_fmts) {
                                    for (MTLPixelFormat hf : hit_fmts) {
                                        for (MTLPixelFormat sf : strength_fmts) {
                                            MTLFXTemporalDenoisedScalerDescriptor *desc =
                                                [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
                                            desc.inputWidth  = cfg->input_width;
                                            desc.inputHeight = cfg->input_height;
                                            desc.outputWidth  = cfg->output_width;
                                            desc.outputHeight = cfg->output_height;
                                            desc.colorTextureFormat          = cf;
                                            desc.outputTextureFormat         = cf;
                                            desc.depthTextureFormat          = df;
                                            desc.motionTextureFormat         = mf;
                                            desc.diffuseAlbedoTextureFormat  = af;
                                            desc.specularAlbedoTextureFormat = af;
                                            desc.normalTextureFormat         = MTLPixelFormatRGBA16Float;
                                            desc.roughnessTextureFormat      = rf;
                                            desc.autoExposureEnabled         = cfg->auto_exposure ? YES : NO;
                                            desc.requiresSynchronousInitialization =
                                                cfg->synchronous_init ? YES : NO;

                                            if (cfg->enable_reactive_mask) {
                                                desc.reactiveMaskTextureEnabled = YES;
                                                desc.reactiveMaskTextureFormat  = rmf;
                                            }
                                            if (cfg->enable_specular_hit_distance) {
                                                desc.specularHitDistanceTextureEnabled = YES;
                                                desc.specularHitDistanceTextureFormat  = hf;
                                            }
                                            if (cfg->enable_denoise_strength_mask) {
                                                desc.denoiseStrengthMaskTextureEnabled = YES;
                                                desc.denoiseStrengthMaskTextureFormat  = sf;
                                            }

                                            scaler = [desc newTemporalDenoisedScalerWithDevice:dev];
                                            if (scaler) {
                                                chosen = {cf, cf, df, mf, af, MTLPixelFormatRGBA16Float,
                                                          rf, rmf, hf, sf};
                                                goto found_scaler;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

        found_scaler:
            if (!scaler) {
                char tmp[256];
                snprintf(tmp, sizeof(tmp),
                         "All MTLFXTemporalDenoisedScalerDescriptor format combinations returned nil "
                         "(%ux%u -> %ux%u, reactive=%d, specHit=%d, strength=%d).",
                         cfg->input_width, cfg->input_height,
                         cfg->output_width, cfg->output_height,
                         cfg->enable_reactive_mask, cfg->enable_specular_hit_distance,
                         cfg->enable_denoise_strength_mask);
                write_error(err_buf, err_cap, tmp);
                return nullptr;
            }

            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (!queue) {
                write_error(err_buf, err_cap, "Failed to create MTLCommandQueue.");
                return nullptr;
            }
            queue.label = @"metalfx_denoise_queue";

            MfxContext *ctx = new MfxContext();
            ctx->device = dev;
            ctx->queue = queue;
            ctx->scaler = scaler;
            ctx->force_reset = true;
            ctx->frame_counter = 0;

            // Query exact required MTLTextureUsage bits from the instantiated scaler.
            const MTLTextureUsage u_color   = scaler.colorTextureUsage;
            const MTLTextureUsage u_depth   = scaler.depthTextureUsage;
            const MTLTextureUsage u_motion  = scaler.motionTextureUsage;
            const MTLTextureUsage u_dalb    = scaler.diffuseAlbedoTextureUsage;
            const MTLTextureUsage u_salb    = scaler.specularAlbedoTextureUsage;
            const MTLTextureUsage u_normal  = scaler.normalTextureUsage;
            const MTLTextureUsage u_rough   = scaler.roughnessTextureUsage;
            const MTLTextureUsage u_out     = scaler.outputTextureUsage;
            const MTLTextureUsage u_react   = cfg->enable_reactive_mask ? query_reactive_usage(scaler) : 0;
            const MTLTextureUsage u_hit     = cfg->enable_specular_hit_distance ? scaler.specularHitDistanceTextureUsage : 0;
            const MTLTextureUsage u_str     = cfg->enable_denoise_strength_mask ? scaler.denoiseStrengthMaskTextureUsage : 0;

            const uint32_t iw = cfg->input_width;
            const uint32_t ih = cfg->input_height;
            const uint32_t ow = cfg->output_width;
            const uint32_t oh = cfg->output_height;

            bool ok = true;
            ok = ok && ctx->color.allocate(dev, iw, ih, chosen.color, u_color, "mfx_color", err_buf, err_cap);
            ok = ok && ctx->depth.allocate(dev, iw, ih, chosen.depth, u_depth, "mfx_depth", err_buf, err_cap);
            ok = ok && ctx->motion.allocate(dev, iw, ih, chosen.motion, u_motion, "mfx_motion", err_buf, err_cap);
            ok = ok && ctx->diffuse_albedo.allocate(dev, iw, ih, chosen.albedo, u_dalb, "mfx_diffuse_albedo", err_buf, err_cap);
            ok = ok && ctx->specular_albedo.allocate(dev, iw, ih, chosen.albedo, u_salb, "mfx_specular_albedo", err_buf, err_cap);
            ok = ok && ctx->normal.allocate(dev, iw, ih, chosen.normal, u_normal, "mfx_normal", err_buf, err_cap);
            ok = ok && ctx->roughness.allocate(dev, iw, ih, chosen.roughness, u_rough, "mfx_roughness", err_buf, err_cap);
            ok = ok && ctx->output.allocate(dev, ow, oh, chosen.output, u_out, "mfx_output", err_buf, err_cap);

            if (ok && cfg->enable_reactive_mask) {
                ok = ctx->reactive_mask.allocate(dev, iw, ih, chosen.reactive, u_react, "mfx_reactive_mask", err_buf, err_cap);
            }
            if (ok && cfg->enable_specular_hit_distance) {
                ok = ctx->specular_hit_dist.allocate(dev, iw, ih, chosen.spec_hit, u_hit, "mfx_specular_hit_dist", err_buf, err_cap);
            }
            if (ok && cfg->enable_denoise_strength_mask) {
                ok = ctx->denoise_strength.allocate(dev, iw, ih, chosen.strength, u_str, "mfx_denoise_strength", err_buf, err_cap);
            }
            if (ok && !cfg->auto_exposure) {
                ok = ctx->exposure.allocate(dev, 1, 1, MTLPixelFormatR16Float, MTLTextureUsageShaderRead, "mfx_exposure", err_buf, err_cap);
            }

            if (!ok) {
                delete ctx;
                return nullptr;
            }

            auto t1 = std::chrono::steady_clock::now();

            MfxInfo &info = ctx->info;
            copy_cstr(info.device_name, sizeof(info.device_name), dev.name.UTF8String);
            copy_cstr(info.architecture, sizeof(info.architecture), dev.architecture.name.UTF8String);
            info.input_width = static_cast<uint32_t>(scaler.inputWidth);
            info.input_height = static_cast<uint32_t>(scaler.inputHeight);
            info.output_width = static_cast<uint32_t>(scaler.outputWidth);
            info.output_height = static_cast<uint32_t>(scaler.outputHeight);
            info.min_scale = scaler.inputContentMinScale;
            info.max_scale = scaler.inputContentMaxScale;
            info.default_depth_reversed = scaler.isDepthReversed ? 1 : 0;

            info.color_format = static_cast<uint32_t>(scaler.colorTextureFormat);
            info.depth_format = static_cast<uint32_t>(scaler.depthTextureFormat);
            info.motion_format = static_cast<uint32_t>(scaler.motionTextureFormat);
            info.diffuse_albedo_format = static_cast<uint32_t>(scaler.diffuseAlbedoTextureFormat);
            info.specular_albedo_format = static_cast<uint32_t>(scaler.specularAlbedoTextureFormat);
            info.normal_format = static_cast<uint32_t>(scaler.normalTextureFormat);
            info.roughness_format = static_cast<uint32_t>(scaler.roughnessTextureFormat);
            info.specular_hit_distance_format = cfg->enable_specular_hit_distance
                ? static_cast<uint32_t>(scaler.specularHitDistanceTextureFormat) : 0;
            info.reactive_mask_format = cfg->enable_reactive_mask
                ? static_cast<uint32_t>(scaler.reactiveMaskTextureFormat) : 0;
            info.denoise_strength_mask_format = cfg->enable_denoise_strength_mask
                ? static_cast<uint32_t>(scaler.denoiseStrengthMaskTextureFormat) : 0;
            info.output_format = static_cast<uint32_t>(scaler.outputTextureFormat);

            info.color_usage = static_cast<uint32_t>(u_color);
            info.depth_usage = static_cast<uint32_t>(u_depth);
            info.motion_usage = static_cast<uint32_t>(u_motion);
            info.diffuse_albedo_usage = static_cast<uint32_t>(u_dalb);
            info.specular_albedo_usage = static_cast<uint32_t>(u_salb);
            info.normal_usage = static_cast<uint32_t>(u_normal);
            info.roughness_usage = static_cast<uint32_t>(u_rough);
            info.specular_hit_distance_usage = static_cast<uint32_t>(u_hit);
            info.reactive_mask_usage = static_cast<uint32_t>(u_react);
            info.denoise_strength_mask_usage = static_cast<uint32_t>(u_str);
            info.output_usage = static_cast<uint32_t>(u_out);

            info.auto_exposure_enabled = cfg->auto_exposure ? 1 : 0;
            info.reactive_mask_enabled = cfg->enable_reactive_mask ? 1 : 0;
            info.specular_hit_distance_enabled = cfg->enable_specular_hit_distance ? 1 : 0;
            info.denoise_strength_mask_enabled = cfg->enable_denoise_strength_mask ? 1 : 0;
            info.create_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (out_info) {
                *out_info = info;
            }
            return ctx;
        } else {
            write_error(err_buf, err_cap, "MTLFXTemporalDenoisedScaler requires macOS 26.0 or newer.");
            return nullptr;
        }
    }
}

int32_t mfx_process_frame(MfxContext *ctx,
                          const MfxFrameInput *in_frame,
                          MfxFrameOutput *out_frame,
                          char *err_buf,
                          size_t err_cap) {
    write_error(err_buf, err_cap, "");
    if (!ctx || !in_frame || !out_frame || !in_frame->color_rgba || !out_frame->output_rgba) {
        write_error(err_buf, err_cap, "mfx_process_frame: NULL context, frame struct, color_rgba, or output_rgba.");
        return MFX_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            auto t_wall0 = std::chrono::steady_clock::now();

            const float in_scale = (in_frame->input_color_scale > 0.0f &&
                                    std::isfinite(in_frame->input_color_scale))
                ? in_frame->input_color_scale : 1.0f;
            const float inv_in_scale = 1.0f / in_scale;
            const float pre_exp = (in_frame->pre_exposure > 0.0f &&
                                   std::isfinite(in_frame->pre_exposure))
                ? in_frame->pre_exposure : in_scale;
            const float exp_val = (in_frame->exposure_value > 0.0f &&
                                   std::isfinite(in_frame->exposure_value))
                ? in_frame->exposure_value : 1.0f;
            const bool depth_rev = (in_frame->depth_reversed != 0);
            const float far_depth = depth_rev ? 0.0f : 1.0f;

            // 1. Pack FP32 host inputs into reusable shared staging MTLBuffers.
            auto t_in0 = std::chrono::steady_clock::now();
            uint64_t nf_in = 0;
            uint64_t cl_in = 0;
            pack_color_rgba(ctx->color, in_frame->color_rgba, in_scale, nf_in, cl_in);
            pack_scalar(ctx->depth, in_frame->depth_r, far_depth, 0.0f, 1.0f);
            pack_rg(ctx->motion, in_frame->motion_rg, 0.0f, 0.0f);
            pack_rgb_to_rgba(ctx->diffuse_albedo, in_frame->diffuse_albedo_rgb,
                             0.5f, 0.5f, 0.5f, 1.0f, /*clamp_nonneg=*/true);
            pack_rgb_to_rgba(ctx->specular_albedo, in_frame->specular_albedo_rgb,
                             0.04f, 0.04f, 0.04f, 1.0f, /*clamp_nonneg=*/true);
            pack_rgb_to_rgba(ctx->normal, in_frame->normal_xyz,
                             0.0f, 0.0f, 1.0f, 0.0f, /*clamp_nonneg=*/false);
            pack_scalar(ctx->roughness, in_frame->roughness_r, 0.5f, 0.0f, 1.0f);

            if (ctx->info.reactive_mask_enabled) {
                pack_scalar(ctx->reactive_mask, in_frame->reactive_mask_r, 0.0f, 0.0f, 1.0f);
            }
            if (ctx->info.specular_hit_distance_enabled) {
                pack_scalar(ctx->specular_hit_dist, in_frame->specular_hit_dist_r, 1.0f, 0.0f, kFp16Max);
            }
            if (ctx->info.denoise_strength_mask_enabled) {
                pack_scalar(ctx->denoise_strength, in_frame->denoise_strength_r, 0.0f, 0.0f, 1.0f);
            }
            if (!ctx->info.auto_exposure_enabled && ctx->exposure.buf) {
                uint16_t *ep = static_cast<uint16_t *>(ctx->exposure.buf.contents);
                ep[0] = float_to_fp16_bits(exp_val);
            }
            auto t_in1 = std::chrono::steady_clock::now();

            // 2. Bind per-frame textures, camera matrices, and scaler properties.
            id<MTLFXTemporalDenoisedScaler> s = ctx->scaler;
            s.colorTexture = ctx->color.tex;
            s.depthTexture = ctx->depth.tex;
            s.motionTexture = ctx->motion.tex;
            s.diffuseAlbedoTexture = ctx->diffuse_albedo.tex;
            s.specularAlbedoTexture = ctx->specular_albedo.tex;
            s.normalTexture = ctx->normal.tex;
            s.roughnessTexture = ctx->roughness.tex;
            s.outputTexture = ctx->output.tex;

            if (ctx->info.reactive_mask_enabled) {
                s.reactiveMaskTexture = ctx->reactive_mask.tex;
            }
            if (ctx->info.specular_hit_distance_enabled) {
                s.specularHitDistanceTexture = ctx->specular_hit_dist.tex;
            }
            if (ctx->info.denoise_strength_mask_enabled) {
                s.denoiseStrengthMaskTexture = ctx->denoise_strength.tex;
            }
            if (!ctx->info.auto_exposure_enabled) {
                s.exposureTexture = ctx->exposure.tex;
            }

            s.worldToViewMatrix = in_frame->world_to_view_row_major
                ? row_major_to_simd(in_frame->world_to_view_row_major)
                : matrix_identity_float4x4;
            s.viewToClipMatrix = in_frame->view_to_clip_row_major
                ? row_major_to_simd(in_frame->view_to_clip_row_major)
                : make_default_projection(ctx->info.input_width, ctx->info.input_height, depth_rev);

            s.jitterOffsetX = in_frame->jitter_offset_x;
            s.jitterOffsetY = in_frame->jitter_offset_y;
            s.motionVectorScaleX = in_frame->motion_vector_scale_x;
            s.motionVectorScaleY = in_frame->motion_vector_scale_y;
            s.depthReversed = depth_rev ? YES : NO;
            s.preExposure = pre_exp;
            s.shouldResetHistory = (in_frame->reset != 0 || ctx->force_reset) ? YES : NO;

            // 3. Submit upload blit, isolated MetalFX scaler pass, and readback blit back-to-back
            //    on the same serial command queue so GPU timings isolate MetalFX cleanly with zero
            //    intermediate CPU stalls.
            id<MTLCommandBuffer> cb_upload = [ctx->queue commandBuffer];
            id<MTLCommandBuffer> cb_scaler = [ctx->queue commandBuffer];
            id<MTLCommandBuffer> cb_read   = [ctx->queue commandBuffer];
            if (!cb_upload || !cb_scaler || !cb_read) {
                write_error(err_buf, err_cap, "Failed to allocate MTLCommandBuffer.");
                return MFX_ERR_CMD_BUFFER;
            }
            cb_upload.label = @"mfx_upload";
            cb_scaler.label = @"mfx_temporal_denoised_scaler";
            cb_read.label   = @"mfx_readback";

            id<MTLBlitCommandEncoder> blit_up = [cb_upload blitCommandEncoder];
            if (!blit_up) {
                write_error(err_buf, err_cap, "Failed to create upload MTLBlitCommandEncoder.");
                return MFX_ERR_CMD_BUFFER;
            }
            ctx->color.encode_upload(blit_up);
            ctx->depth.encode_upload(blit_up);
            ctx->motion.encode_upload(blit_up);
            ctx->diffuse_albedo.encode_upload(blit_up);
            ctx->specular_albedo.encode_upload(blit_up);
            ctx->normal.encode_upload(blit_up);
            ctx->roughness.encode_upload(blit_up);
            if (ctx->info.reactive_mask_enabled) ctx->reactive_mask.encode_upload(blit_up);
            if (ctx->info.specular_hit_distance_enabled) ctx->specular_hit_dist.encode_upload(blit_up);
            if (ctx->info.denoise_strength_mask_enabled) ctx->denoise_strength.encode_upload(blit_up);
            if (!ctx->info.auto_exposure_enabled) ctx->exposure.encode_upload(blit_up);
            [blit_up endEncoding];

            [s encodeToCommandBuffer:cb_scaler];

            id<MTLBlitCommandEncoder> blit_dn = [cb_read blitCommandEncoder];
            if (!blit_dn) {
                write_error(err_buf, err_cap, "Failed to create readback MTLBlitCommandEncoder.");
                return MFX_ERR_CMD_BUFFER;
            }
            ctx->output.encode_readback(blit_dn);
            [blit_dn endEncoding];

            [cb_upload commit];
            [cb_scaler commit];
            [cb_read commit];
            [cb_read waitUntilCompleted];

            auto check_cb = [&](id<MTLCommandBuffer> cb, const char *stage) -> bool {
                if (cb.status == MTLCommandBufferStatusError) {
                    const char *desc = cb.error ? cb.error.localizedDescription.UTF8String : "unknown Metal error";
                    char tmp[512];
                    snprintf(tmp, sizeof(tmp), "GPU command buffer failed during %s: %s", stage, desc);
                    write_error(err_buf, err_cap, tmp);
                    return false;
                }
                return true;
            };
            if (!check_cb(cb_upload, "upload") ||
                !check_cb(cb_scaler, "MetalFX encodeToCommandBuffer") ||
                !check_cb(cb_read, "readback")) {
                return MFX_ERR_GPU_EXECUTION;
            }

            // 4. Unpack readback staging buffer to float32 RGBA and undo input_color_scale.
            auto t_out0 = std::chrono::steady_clock::now();
            uint64_t nf_out = 0;
            unpack_color_rgba(ctx->output, out_frame->output_rgba, inv_in_scale, nf_out);
            auto t_out1 = std::chrono::steady_clock::now();

            auto cb_ms = [](id<MTLCommandBuffer> cb) -> double {
                const CFTimeInterval s_t = cb.GPUStartTime;
                const CFTimeInterval e_t = cb.GPUEndTime;
                return (e_t > s_t && s_t > 0.0) ? (e_t - s_t) * 1000.0 : 0.0;
            };
            const double up_ms = cb_ms(cb_upload);
            const double sc_ms = cb_ms(cb_scaler);
            const double rd_ms = cb_ms(cb_read);
            double span_ms = up_ms + sc_ms + rd_ms;
            if (cb_upload.GPUStartTime > 0.0 && cb_read.GPUEndTime > cb_upload.GPUStartTime) {
                span_ms = (cb_read.GPUEndTime - cb_upload.GPUStartTime) * 1000.0;
            }

            out_frame->convert_in_ms = std::chrono::duration<double, std::milli>(t_in1 - t_in0).count();
            out_frame->upload_gpu_ms = up_ms;
            out_frame->scaler_gpu_ms = sc_ms;
            out_frame->readback_gpu_ms = rd_ms;
            out_frame->total_gpu_ms = span_ms;
            out_frame->convert_out_ms = std::chrono::duration<double, std::milli>(t_out1 - t_out0).count();
            out_frame->total_wall_ms = std::chrono::duration<double, std::milli>(t_out1 - t_wall0).count();
            out_frame->non_finite_input_count = nf_in;
            out_frame->clamped_fp16_input_count = cl_in;
            out_frame->non_finite_output_count = nf_out;
            out_frame->frame_index = ctx->frame_counter;

            ctx->force_reset = false;
            ctx->frame_counter += 1;
            return MFX_OK;
        }
        write_error(err_buf, err_cap, "MTLFXTemporalDenoisedScaler requires macOS 26.0 or newer.");
        return MFX_ERR_UNSUPPORTED_OS;
    }
}

void mfx_reset(MfxContext *ctx) {
    if (!ctx) return;
    ctx->force_reset = true;
}

void mfx_destroy(MfxContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        delete ctx;
    }
}

} // extern "C"

#ifdef MFX_BUILD_CLI
static void print_usage(const char *prog) {
    printf("Usage: %s [--help] [--version] [--probe] [--instantiate WxH [OUT_WxH]]\n", prog);
    printf("\n");
    printf("Standalone Apple MetalFX Temporal Denoised Scaler helper (ABI v%d).\n", mfx_abi_version());
    printf("For multi-layer 32-bit OpenEXR animation sequences, invoke metalfx_denoise.py\n");
    printf("(which loads libmetalfx_denoise.dylib via ctypes and uses Blender's OpenImageIO).\n");
    printf("\n");
    printf("Options:\n");
    printf("  -h, --help                 Show this help message and exit (0 Metal calls).\n");
    printf("  -V, --version              Print ABI version and exit (0 Metal calls).\n");
    printf("  --probe                    Query Metal device & MetalFX support (0 GPU dispatch).\n");
    printf("  --instantiate WxH [OWxOH]  Create a descriptor with requiresSynchronousInitialization=NO\n");
    printf("                             and print resolved pixel formats & texture usage masks\n");
    printf("                             (run only when GPU is idle).\n");
    printf("  --reactive                 Enable reactive mask during --instantiate.\n");
    printf("  --spec-hit                 Enable specular hit distance during --instantiate.\n");
    printf("  --denoise-strength         Enable denoise strength mask during --instantiate.\n");
}

static bool parse_wh(const char *s, uint32_t &w, uint32_t &h) {
    unsigned uw = 0, uh = 0;
    if (sscanf(s, "%ux%u", &uw, &uh) == 2 && uw > 0 && uh > 0) {
        w = uw;
        h = uh;
        return true;
    }
    return false;
}

int main(int argc, char **argv) {
    if (argc <= 1) {
        print_usage(argv[0]);
        return 0;
    }

    bool do_probe = false;
    bool do_inst = false;
    bool reactive = false;
    bool spec_hit = false;
    bool strength = false;
    uint32_t iw = 1920, ih = 1080, ow = 0, oh = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "-V") == 0 || strcmp(argv[i], "--version") == 0) {
            printf("metalfx_denoise ABI v%d\n", mfx_abi_version());
            return 0;
        } else if (strcmp(argv[i], "--probe") == 0) {
            do_probe = true;
        } else if (strcmp(argv[i], "--instantiate") == 0) {
            do_inst = true;
            if (i + 1 < argc && parse_wh(argv[i + 1], iw, ih)) {
                ++i;
                if (i + 1 < argc && parse_wh(argv[i + 1], ow, oh)) {
                    ++i;
                }
            }
        } else if (strcmp(argv[i], "--reactive") == 0) {
            reactive = true;
        } else if (strcmp(argv[i], "--spec-hit") == 0) {
            spec_hit = true;
        } else if (strcmp(argv[i], "--denoise-strength") == 0) {
            strength = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (do_probe || do_inst) {
        MfxDeviceInfo d = {};
        int32_t rc = mfx_query_device(&d);
        if (rc != MFX_OK) {
            fprintf(stderr, "mfx_query_device failed (rc=%d, macOS=%s)\n", rc, d.os_version);
            return 1;
        }
        printf("macOS:                    %s\n", d.os_version);
        printf("device:                   %s (%s, id=0x%llx)\n",
               d.device_name, d.architecture, static_cast<unsigned long long>(d.registry_id));
        printf("unified_memory:           %s\n", d.has_unified_memory ? "YES" : "NO");
        printf("raytracing:               %s\n", d.supports_raytracing ? "YES" : "NO");
        printf("max_buffer_gib:           %.1f\n", static_cast<double>(d.max_buffer_length) / (1024.0 * 1024.0 * 1024.0));
        printf("supports_denoised_scaler: %s\n", d.supports_denoised_scaler ? "YES" : "NO");
        printf("supports_metal4_fx:       %s\n", d.supports_metal4_fx ? "YES" : "NO");
        printf("scale_range:              [%.4f, %.4f]\n", d.min_scale, d.max_scale);
    }

    if (do_inst) {
        if (ow == 0 || oh == 0) {
            ow = iw;
            oh = ih;
        }
        MfxConfig cfg = {};
        cfg.input_width = iw;
        cfg.input_height = ih;
        cfg.output_width = ow;
        cfg.output_height = oh;
        cfg.auto_exposure = 1;
        cfg.synchronous_init = 0;
        cfg.enable_reactive_mask = reactive ? 1 : 0;
        cfg.enable_specular_hit_distance = spec_hit ? 1 : 0;
        cfg.enable_denoise_strength_mask = strength ? 1 : 0;

        MfxInfo info = {};
        char err[512] = {};
        MfxContext *ctx = mfx_create(&cfg, &info, err, sizeof(err));
        if (!ctx) {
            fprintf(stderr, "mfx_create failed: %s\n", err);
            return 1;
        }
        auto show = [](const char *name, uint32_t fmt, uint32_t usage) {
            char ubuf[128] = {};
            mfx_usage_to_string(usage, ubuf, sizeof(ubuf));
            printf("  %-22s fmt=%-12s usage=%s\n", name, mfx_pixel_format_name(fmt), ubuf);
        };
        printf("\nInstantiated %ux%u -> %ux%u in %.2f ms (default_depth_reversed=%s):\n",
               info.input_width, info.input_height, info.output_width, info.output_height,
               info.create_ms, info.default_depth_reversed ? "YES" : "NO");
        show("color", info.color_format, info.color_usage);
        show("depth", info.depth_format, info.depth_usage);
        show("motion", info.motion_format, info.motion_usage);
        show("diffuse_albedo", info.diffuse_albedo_format, info.diffuse_albedo_usage);
        show("specular_albedo", info.specular_albedo_format, info.specular_albedo_usage);
        show("normal", info.normal_format, info.normal_usage);
        show("roughness", info.roughness_format, info.roughness_usage);
        if (info.reactive_mask_enabled) {
            show("reactive_mask", info.reactive_mask_format, info.reactive_mask_usage);
        }
        if (info.specular_hit_distance_enabled) {
            show("specular_hit_dist", info.specular_hit_distance_format, info.specular_hit_distance_usage);
        }
        if (info.denoise_strength_mask_enabled) {
            show("denoise_strength", info.denoise_strength_mask_format, info.denoise_strength_mask_usage);
        }
        show("output", info.output_format, info.output_usage);
        mfx_destroy(ctx);
    }
    return 0;
}
#endif // MFX_BUILD_CLI