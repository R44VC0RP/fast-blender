// Public C ABI for Apple MetalFX Temporal Denoised Scaler (MTLFXTemporalDenoisedScaler).
// Designed for 1:1 native-resolution temporal ray reconstruction (and optional up to 3x
// temporal upscaling) on Apple Silicon running macOS 26.0+ / Xcode 27.2 SDK.

#ifndef METALFX_DENOISE_H
#define METALFX_DENOISE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MFX_ABI_VERSION 1

// Status codes returned by C ABI functions.
#define MFX_OK                     0
#define MFX_ERR_INVALID_ARG       -1
#define MFX_ERR_UNSUPPORTED_OS    -2
#define MFX_ERR_NO_DEVICE         -3
#define MFX_ERR_UNSUPPORTED_DEV   -4
#define MFX_ERR_BAD_SCALE         -5
#define MFX_ERR_CREATE_SCALER     -6
#define MFX_ERR_ALLOC_RESOURCE    -7
#define MFX_ERR_CMD_BUFFER        -8
#define MFX_ERR_GPU_EXECUTION     -9

typedef struct MfxContext MfxContext;

// Zero-dispatch device capability query result.
typedef struct MfxDeviceInfo {
    char device_name[128];
    char architecture[64];
    char os_version[32];
    uint64_t registry_id;
    uint64_t max_buffer_length;
    int32_t has_unified_memory;
    int32_t supports_raytracing;
    int32_t supports_denoised_scaler;
    int32_t supports_metal4_fx;
    float min_scale;
    float max_scale;
} MfxDeviceInfo;

// Configuration passed to mfx_create().
typedef struct MfxConfig {
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;

    // 1 = let MetalFX compute exposure automatically (default); 0 = use 1x1 R16Float exposureTexture.
    int32_t auto_exposure;
    // 1 = compile optimal underlying MetalFX pipelines synchronously inside mfx_create().
    int32_t synchronous_init;

    // Optional guide/mask enable flags (0 = disabled, 1 = enabled).
    int32_t enable_reactive_mask;
    int32_t enable_specular_hit_distance;
    int32_t enable_denoise_strength_mask;

    // Precision preferences (0 = compact FP16 default, 1 = try FP32 first with FP16 fallback).
    int32_t prefer_fp32_color;
    int32_t prefer_fp32_motion;
    // 0 = try R32Float depth first then Depth32Float; 1 = try Depth32Float first then R32Float.
    int32_t prefer_depth32_format;
} MfxConfig;

// Metadata & resolved Metal formats/usages populated by mfx_create().
typedef struct MfxInfo {
    char device_name[128];
    char architecture[64];
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    float min_scale;
    float max_scale;
    int32_t default_depth_reversed;

    // Resolved MTLPixelFormat numeric values (decode via mfx_pixel_format_name).
    uint32_t color_format;
    uint32_t depth_format;
    uint32_t motion_format;
    uint32_t diffuse_albedo_format;
    uint32_t specular_albedo_format;
    uint32_t normal_format;
    uint32_t roughness_format;
    uint32_t specular_hit_distance_format;
    uint32_t reactive_mask_format;
    uint32_t denoise_strength_mask_format;
    uint32_t output_format;

    // Queried minimum MTLTextureUsage bitmasks from the instantiated scaler.
    uint32_t color_usage;
    uint32_t depth_usage;
    uint32_t motion_usage;
    uint32_t diffuse_albedo_usage;
    uint32_t specular_albedo_usage;
    uint32_t normal_usage;
    uint32_t roughness_usage;
    uint32_t specular_hit_distance_usage;
    uint32_t reactive_mask_usage;
    uint32_t denoise_strength_mask_usage;
    uint32_t output_usage;

    int32_t auto_exposure_enabled;
    int32_t reactive_mask_enabled;
    int32_t specular_hit_distance_enabled;
    int32_t denoise_strength_mask_enabled;
    double create_ms;
} MfxInfo;

// Per-frame input pointers (contiguous top-down row-major float32 arrays at input_width x input_height).
// Any guide pointer other than color_rgba may be NULL; neutral safe defaults are uploaded instead.
typedef struct MfxFrameInput {
    const float *color_rgba;             // required: H * W * 4 linear HDR RGBA
    const float *depth_r;                // optional: H * W * 1 NDC depth in [0, 1]
    const float *motion_rg;              // optional: H * W * 2 motion vectors (in pixels prior to scale)
    const float *diffuse_albedo_rgb;     // optional: H * W * 3 linear diffuse albedo
    const float *specular_albedo_rgb;    // optional: H * W * 3 linear specular albedo (w/ Fresnel)
    const float *normal_xyz;             // optional: H * W * 3 signed world-space normals [-1, 1]
    const float *roughness_r;            // optional: H * W * 1 linear roughness [0, 1]
    const float *specular_hit_dist_r;    // optional: H * W * 1 hit distance (used if enabled)
    const float *reactive_mask_r;        // optional: H * W * 1 reactive mask [0, 1] (used if enabled)
    const float *denoise_strength_r;     // optional: H * W * 1 strength mask [0, 1] (1=ignore denoiser)

    // 4x4 row-major matrices (NULL -> identity / default perspective projection).
    const float *world_to_view_row_major; // 16 floats: world -> right-handed view (+X right, +Y up, -Z fwd)
    const float *view_to_clip_row_major;  // 16 floats: view -> Metal clip (z in [0, 1])

    float jitter_offset_x;               // subpixel jitter offset X (pixels)
    float jitter_offset_y;               // subpixel jitter offset Y (pixels)
    float motion_vector_scale_x;         // multiplies motion_rg.x into top-down pixels to prev frame
    float motion_vector_scale_y;         // multiplies motion_rg.y into top-down pixels to prev frame

    // Scaler exposure/pre-exposure parameters:
    //   input_color_scale: multiplied into color_rgba RGB before FP16 staging and divided out on readback.
    //   pre_exposure:      value assigned to scaler.preExposure (typically == input_color_scale * bias).
    //   exposure_value:    written to 1x1 R16Float exposureTexture when auto_exposure == 0.
    float input_color_scale;
    float pre_exposure;
    float exposure_value;

    int32_t depth_reversed;              // 1 = 0.0 is farthest (MetalFX default); 0 = 1.0 is farthest
    int32_t reset;                       // 1 = set shouldResetHistory = YES on this frame
} MfxFrameInput;

// Per-frame output buffer & exact GPU/CPU timing report.
typedef struct MfxFrameOutput {
    float *output_rgba;                  // required caller buffer: output_height * output_width * 4 float32

    double convert_in_ms;                // CPU FP32 -> staging buffer pack time
    double upload_gpu_ms;                // GPU blit upload time (GPUEndTime - GPUStartTime)
    double scaler_gpu_ms;                // GPU MetalFX encodeToCommandBuffer time ONLY
    double readback_gpu_ms;              // GPU blit readback time
    double total_gpu_ms;                 // End-to-end GPU span (readback end - upload start)
    double convert_out_ms;               // CPU staging buffer -> FP32 unpack time
    double total_wall_ms;                // Full wall time of mfx_process_frame()

    uint64_t non_finite_input_count;     // NaN/Inf scalars sanitized in color_rgba input
    uint64_t clamped_fp16_input_count;   // Finite color RGB scalars clamped to [-65504, 65504]
    uint64_t non_finite_output_count;    // NaN/Inf scalars sanitized in output_rgba readback
    uint64_t frame_index;                // Monotonic processed frame counter (0-based)
} MfxFrameOutput;

// Pure CPU ABI version check (zero Metal calls).
int32_t mfx_abi_version(void);

// Zero-dispatch device & MetalFX class-level support query.
int32_t mfx_query_device(MfxDeviceInfo *out_info);

// Create a MetalFX temporal denoised scaler context and allocate compliant private textures.
MfxContext *mfx_create(const MfxConfig *cfg,
                       MfxInfo *out_info,
                       char *err_buf,
                       size_t err_cap);

// Process one frame sequentially through MTLFXTemporalDenoisedScaler.
int32_t mfx_process_frame(MfxContext *ctx,
                          const MfxFrameInput *in_frame,
                          MfxFrameOutput *out_frame,
                          char *err_buf,
                          size_t err_cap);

// Force shouldResetHistory = YES on the next mfx_process_frame() call.
void mfx_reset(MfxContext *ctx);

// Release all Metal resources and free the context.
void mfx_destroy(MfxContext *ctx);

// Pure CPU helper returning a human-readable MTLPixelFormat name.
const char *mfx_pixel_format_name(uint32_t pixel_format);

// Pure CPU helper formatting an MTLTextureUsage bitmask (e.g. "ShaderRead|ShaderWrite").
void mfx_usage_to_string(uint32_t usage, char *buf, size_t cap);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // METALFX_DENOISE_H