#!/usr/bin/env python3
"""Standalone Apple MetalFX Temporal Denoised Scaler CLI for Blender 5.4 OpenEXR sequences.

Wraps Apple's hardware MTLFXTemporalDenoisedScaler (macOS 26.0+, Xcode 27.2 SDK) via
libmetalfx_denoise.dylib (ctypes) and OpenImageIO (bundled inside Blender 5.4 Python 3.13)
for 1:1 native-resolution temporal ray reconstruction (or optional up to 3x temporal upscaling).

Auto-reexecs into Blender's bundled Python 3.13 (numpy + OpenImageIO / OpenEXR) when invoked
from system /usr/bin/python3.

Verified Blender 5.4 / Cycles -> MetalFX coordinate conventions:
  - Image origin: OpenEXR scanlines & OpenImageIO are top-down (row 0 = top), matching Metal
    textures where (0, 0) is upper-left.
  - Motion vectors (MTLFXTemporalDenoisedScaler.h:269-289): MetalFX expects top-down pixels
    pointing from current pixel to previous frame (object moving +10 right, +10 down => (-10, -10)).
    Cycles Denoising Backward Motion.xy and Vector.xy store (pos_{t-1} - pos_t) in Y-up raster
    pixels (camera.h:659-662), so motionVectorScaleX = +1.0, motionVectorScaleY = -1.0!
    During reverse warm-up (t+1 -> t), Vector.zw stores (pos_t - pos_{t+1}) in Y-up raster,
    so (-vz, -vw) with motionVectorScale = (+1.0, -1.0) points to t+1 cleanly.
  - Normals (WWDC25 Session 211): signed world-space normals [-1, 1] in RGBA16Float.
    Cycles 'Normal' pass is already multi-sample world-space; 'Denoising Normal' is in Cycles
    camera space (+Z forward), converted via flip Z -> Blender view (-Z forward) -> view_to_world.
  - Depth (MTLFXTemporalDenoisedScaler.h:297-300): NDC in [0, 1] matching viewToClipMatrix.
    Default depthReversed=YES: 1.0 = near, 0.0 = far/sky (best FP32 precision).
    Optional --no-depth-reversed: 0.0 = near, 1.0 = far/sky.
  - Matrices: simd_float4x4 column-major in Metal; stored row-major in cameras.json and C ABI.
  - Pre-exposure: multiplies HDR RGB into safe FP16 range before upload, sets scaler.preExposure,
    and divides readback RGB back out so output 32-bit float EXRs remain unbiased linear HDR.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_BLENDER = pathlib.Path(os.environ.get(
    "FAST_BLENDER_SUPER",
    pathlib.Path(__file__).resolve().parents[2] / "build/custom/bin/Blender.app/Contents/MacOS/Blender",
))
DEFAULT_BUNDLED_PYTHON = pathlib.Path(os.environ.get(
    "FAST_BLENDER_PYTHON", DEFAULT_BLENDER.parents[1] / "Resources/5.4/python/bin/python3.13"
))


def _find_blender_python(blender_hint: Optional[str] = None) -> Optional[str]:
    candidates: List[pathlib.Path] = []
    search_bins: List[pathlib.Path] = []
    if blender_hint:
        search_bins.append(pathlib.Path(blender_hint))
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        search_bins.append(pathlib.Path(env_bin))
    if DEFAULT_BLENDER.exists():
        search_bins.append(DEFAULT_BLENDER)

    for b in search_bins:
        res_dir = b.parent.parent / "Resources"
        if res_dir.is_dir():
            for p in sorted(res_dir.glob("*/python/bin/python3*"), reverse=True):
                if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith("-config"):
                    candidates.append(p)

    if DEFAULT_BUNDLED_PYTHON.is_file() and os.access(DEFAULT_BUNDLED_PYTHON, os.X_OK):
        candidates.append(DEFAULT_BUNDLED_PYTHON)

    for c in candidates:
        if re.match(r"^python3\.\d+$", c.name):
            return str(c)
    return str(candidates[0]) if candidates else None


def _maybe_reexec_blender_python() -> None:
    if os.environ.get("_METALFX_DENOISE_REEXEC") == "1":
        return
    try:
        import numpy  # noqa: F401
        import OpenImageIO  # noqa: F401
        return
    except ImportError:
        pass

    blender_hint: Optional[str] = None
    for i, tok in enumerate(sys.argv[1:], start=1):
        if tok == "--blender" and i + 1 < len(sys.argv):
            blender_hint = sys.argv[i + 1]
            break
        if tok.startswith("--blender="):
            blender_hint = tok.split("=", 1)[1]
            break

    bpy_py = _find_blender_python(blender_hint)
    if bpy_py and os.path.realpath(bpy_py) != os.path.realpath(sys.executable):
        env = os.environ.copy()
        env["_METALFX_DENOISE_REEXEC"] = "1"
        os.execve(bpy_py, [bpy_py, str(pathlib.Path(__file__).resolve()), *sys.argv[1:]], env)


_maybe_reexec_blender_python()

import argparse
import ctypes
import glob
import json
import math
import statistics
import time
from dataclasses import dataclass, field

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        f"error: numpy is required (auto-reexec could not find Blender Python 3.13): {exc}"
    )

try:
    import OpenImageIO as oiio
except ImportError:
    oiio = None  # type: ignore[assignment]


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_DYLIB = SCRIPT_DIR / "libmetalfx_denoise.dylib"
EXPECTED_ABI_VERSION = 1

FP16_MAX = 65504.0
FP16_SAFE_TRIGGER = 48000.0
FP16_TARGET_PEAK = 32768.0
DEPTH_SENTINEL = 1.0e9


# ---------------------------------------------------------------------------
# ctypes C ABI bindings (matching metalfx_denoise.h byte-for-byte)
# ---------------------------------------------------------------------------

class MfxDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 128),
        ("architecture", ctypes.c_char * 64),
        ("os_version", ctypes.c_char * 32),
        ("registry_id", ctypes.c_uint64),
        ("max_buffer_length", ctypes.c_uint64),
        ("has_unified_memory", ctypes.c_int32),
        ("supports_raytracing", ctypes.c_int32),
        ("supports_denoised_scaler", ctypes.c_int32),
        ("supports_metal4_fx", ctypes.c_int32),
        ("min_scale", ctypes.c_float),
        ("max_scale", ctypes.c_float),
    ]


class MfxConfig(ctypes.Structure):
    _fields_ = [
        ("input_width", ctypes.c_uint32),
        ("input_height", ctypes.c_uint32),
        ("output_width", ctypes.c_uint32),
        ("output_height", ctypes.c_uint32),
        ("auto_exposure", ctypes.c_int32),
        ("synchronous_init", ctypes.c_int32),
        ("enable_reactive_mask", ctypes.c_int32),
        ("enable_specular_hit_distance", ctypes.c_int32),
        ("enable_denoise_strength_mask", ctypes.c_int32),
        ("prefer_fp32_color", ctypes.c_int32),
        ("prefer_fp32_motion", ctypes.c_int32),
        ("prefer_depth32_format", ctypes.c_int32),
    ]


class MfxInfo(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 128),
        ("architecture", ctypes.c_char * 64),
        ("input_width", ctypes.c_uint32),
        ("input_height", ctypes.c_uint32),
        ("output_width", ctypes.c_uint32),
        ("output_height", ctypes.c_uint32),
        ("min_scale", ctypes.c_float),
        ("max_scale", ctypes.c_float),
        ("default_depth_reversed", ctypes.c_int32),
        ("color_format", ctypes.c_uint32),
        ("depth_format", ctypes.c_uint32),
        ("motion_format", ctypes.c_uint32),
        ("diffuse_albedo_format", ctypes.c_uint32),
        ("specular_albedo_format", ctypes.c_uint32),
        ("normal_format", ctypes.c_uint32),
        ("roughness_format", ctypes.c_uint32),
        ("specular_hit_distance_format", ctypes.c_uint32),
        ("reactive_mask_format", ctypes.c_uint32),
        ("denoise_strength_mask_format", ctypes.c_uint32),
        ("output_format", ctypes.c_uint32),
        ("color_usage", ctypes.c_uint32),
        ("depth_usage", ctypes.c_uint32),
        ("motion_usage", ctypes.c_uint32),
        ("diffuse_albedo_usage", ctypes.c_uint32),
        ("specular_albedo_usage", ctypes.c_uint32),
        ("normal_usage", ctypes.c_uint32),
        ("roughness_usage", ctypes.c_uint32),
        ("specular_hit_distance_usage", ctypes.c_uint32),
        ("reactive_mask_usage", ctypes.c_uint32),
        ("denoise_strength_mask_usage", ctypes.c_uint32),
        ("output_usage", ctypes.c_uint32),
        ("auto_exposure_enabled", ctypes.c_int32),
        ("reactive_mask_enabled", ctypes.c_int32),
        ("specular_hit_distance_enabled", ctypes.c_int32),
        ("denoise_strength_mask_enabled", ctypes.c_int32),
        ("create_ms", ctypes.c_double),
    ]


_F32P = ctypes.POINTER(ctypes.c_float)


class MfxFrameInput(ctypes.Structure):
    _fields_ = [
        ("color_rgba", _F32P),
        ("depth_r", _F32P),
        ("motion_rg", _F32P),
        ("diffuse_albedo_rgb", _F32P),
        ("specular_albedo_rgb", _F32P),
        ("normal_xyz", _F32P),
        ("roughness_r", _F32P),
        ("specular_hit_dist_r", _F32P),
        ("reactive_mask_r", _F32P),
        ("denoise_strength_r", _F32P),
        ("world_to_view_row_major", _F32P),
        ("view_to_clip_row_major", _F32P),
        ("jitter_offset_x", ctypes.c_float),
        ("jitter_offset_y", ctypes.c_float),
        ("motion_vector_scale_x", ctypes.c_float),
        ("motion_vector_scale_y", ctypes.c_float),
        ("input_color_scale", ctypes.c_float),
        ("pre_exposure", ctypes.c_float),
        ("exposure_value", ctypes.c_float),
        ("depth_reversed", ctypes.c_int32),
        ("reset", ctypes.c_int32),
    ]


class MfxFrameOutput(ctypes.Structure):
    _fields_ = [
        ("output_rgba", _F32P),
        ("convert_in_ms", ctypes.c_double),
        ("upload_gpu_ms", ctypes.c_double),
        ("scaler_gpu_ms", ctypes.c_double),
        ("readback_gpu_ms", ctypes.c_double),
        ("total_gpu_ms", ctypes.c_double),
        ("convert_out_ms", ctypes.c_double),
        ("total_wall_ms", ctypes.c_double),
        ("non_finite_input_count", ctypes.c_uint64),
        ("clamped_fp16_input_count", ctypes.c_uint64),
        ("non_finite_output_count", ctypes.c_uint64),
        ("frame_index", ctypes.c_uint64),
    ]


class MetalFXLibrary:
    """Thin ctypes loader for libmetalfx_denoise.dylib (loading performs 0 GPU calls)."""

    REQUIRED_SYMBOLS = (
        "mfx_abi_version",
        "mfx_query_device",
        "mfx_create",
        "mfx_process_frame",
        "mfx_reset",
        "mfx_destroy",
        "mfx_pixel_format_name",
        "mfx_usage_to_string",
    )

    def __init__(self, path: pathlib.Path = DEFAULT_DYLIB) -> None:
        self.path = pathlib.Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Shared library not found: {self.path}. Run `bash {SCRIPT_DIR / 'build.sh'}` first."
            )
        lib = ctypes.CDLL(str(self.path))
        for sym in self.REQUIRED_SYMBOLS:
            if not hasattr(lib, sym):
                raise RuntimeError(f"Missing symbol '{sym}' in {self.path}")

        lib.mfx_abi_version.argtypes = []
        lib.mfx_abi_version.restype = ctypes.c_int32

        lib.mfx_query_device.argtypes = [ctypes.POINTER(MfxDeviceInfo)]
        lib.mfx_query_device.restype = ctypes.c_int32

        lib.mfx_create.argtypes = [
            ctypes.POINTER(MfxConfig),
            ctypes.POINTER(MfxInfo),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mfx_create.restype = ctypes.c_void_p

        lib.mfx_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MfxFrameInput),
            ctypes.POINTER(MfxFrameOutput),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.mfx_process_frame.restype = ctypes.c_int32

        lib.mfx_reset.argtypes = [ctypes.c_void_p]
        lib.mfx_reset.restype = None

        lib.mfx_destroy.argtypes = [ctypes.c_void_p]
        lib.mfx_destroy.restype = None

        lib.mfx_pixel_format_name.argtypes = [ctypes.c_uint32]
        lib.mfx_pixel_format_name.restype = ctypes.c_char_p

        lib.mfx_usage_to_string.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.mfx_usage_to_string.restype = None

        self.lib = lib
        self.abi_version = int(lib.mfx_abi_version())
        if self.abi_version != EXPECTED_ABI_VERSION:
            raise RuntimeError(
                f"ABI mismatch for {self.path}: got {self.abi_version}, expected {EXPECTED_ABI_VERSION}"
            )

    def fmt_name(self, fmt: int) -> str:
        raw = self.lib.mfx_pixel_format_name(ctypes.c_uint32(fmt))
        return raw.decode("utf-8", errors="replace") if raw else "Unknown"

    def usage_str(self, usage: int) -> str:
        buf = ctypes.create_string_buffer(128)
        self.lib.mfx_usage_to_string(ctypes.c_uint32(usage), buf, len(buf))
        return buf.value.decode("utf-8", errors="replace")

    def info_to_dict(self, info: MfxInfo) -> Dict[str, Any]:
        textures: Dict[str, Dict[str, Any]] = {
            "color": {"format": self.fmt_name(info.color_format), "usage": self.usage_str(info.color_usage), "usage_bits": int(info.color_usage)},
            "depth": {"format": self.fmt_name(info.depth_format), "usage": self.usage_str(info.depth_usage), "usage_bits": int(info.depth_usage)},
            "motion": {"format": self.fmt_name(info.motion_format), "usage": self.usage_str(info.motion_usage), "usage_bits": int(info.motion_usage)},
            "diffuse_albedo": {"format": self.fmt_name(info.diffuse_albedo_format), "usage": self.usage_str(info.diffuse_albedo_usage), "usage_bits": int(info.diffuse_albedo_usage)},
            "specular_albedo": {"format": self.fmt_name(info.specular_albedo_format), "usage": self.usage_str(info.specular_albedo_usage), "usage_bits": int(info.specular_albedo_usage)},
            "normal": {"format": self.fmt_name(info.normal_format), "usage": self.usage_str(info.normal_usage), "usage_bits": int(info.normal_usage)},
            "roughness": {"format": self.fmt_name(info.roughness_format), "usage": self.usage_str(info.roughness_usage), "usage_bits": int(info.roughness_usage)},
            "output": {"format": self.fmt_name(info.output_format), "usage": self.usage_str(info.output_usage), "usage_bits": int(info.output_usage)},
        }
        if info.reactive_mask_enabled:
            textures["reactive_mask"] = {"format": self.fmt_name(info.reactive_mask_format), "usage": self.usage_str(info.reactive_mask_usage), "usage_bits": int(info.reactive_mask_usage)}
        if info.specular_hit_distance_enabled:
            textures["specular_hit_distance"] = {"format": self.fmt_name(info.specular_hit_distance_format), "usage": self.usage_str(info.specular_hit_distance_usage), "usage_bits": int(info.specular_hit_distance_usage)}
        if info.denoise_strength_mask_enabled:
            textures["denoise_strength_mask"] = {"format": self.fmt_name(info.denoise_strength_mask_format), "usage": self.usage_str(info.denoise_strength_mask_usage), "usage_bits": int(info.denoise_strength_mask_usage)}
        return {
            "device_name": info.device_name.decode("utf-8", errors="replace"),
            "architecture": info.architecture.decode("utf-8", errors="replace"),
            "input_size": [int(info.input_width), int(info.input_height)],
            "output_size": [int(info.output_width), int(info.output_height)],
            "min_scale": float(info.min_scale),
            "max_scale": float(info.max_scale),
            "default_depth_reversed": bool(info.default_depth_reversed),
            "auto_exposure_enabled": bool(info.auto_exposure_enabled),
            "reactive_mask_enabled": bool(info.reactive_mask_enabled),
            "specular_hit_distance_enabled": bool(info.specular_hit_distance_enabled),
            "denoise_strength_mask_enabled": bool(info.denoise_strength_mask_enabled),
            "create_ms": float(info.create_ms),
            "textures": textures,
        }


def _f32_ptr(arr: Optional[np.ndarray]) -> Any:
    if arr is None:
        return None
    if not arr.flags["C_CONTIGUOUS"] or arr.dtype != np.float32:
        raise ValueError("Expected C-contiguous float32 ndarray")
    return arr.ctypes.data_as(_F32P)


# ---------------------------------------------------------------------------
# Sequence discovery & OpenEXR I/O (OpenImageIO)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"(\d+)")


def _natural_key(path: str) -> Tuple[Any, ...]:
    name = os.path.basename(path)
    return tuple(int(tok) if tok.isdigit() else tok.lower() for tok in _NUM_RE.split(name))


def _extract_frame_number(path: str, fallback: int) -> int:
    stem = pathlib.Path(path).stem
    nums = _NUM_RE.findall(stem)
    return int(nums[-1]) if nums else fallback


def discover_exr_files(specs: Sequence[str]) -> List[str]:
    files: List[str] = []
    for spec in specs:
        p = pathlib.Path(spec)
        if p.is_dir():
            files.extend(
                sorted(
                    (str(x) for x in p.iterdir() if x.is_file() and x.suffix.lower() == ".exr"),
                    key=_natural_key,
                )
            )
        elif "%" in spec and any(c in spec for c in "diux"):
            pat = re.sub(r"%0?\d*[diux]", "*", spec)
            files.extend(sorted(glob.glob(pat), key=_natural_key))
        elif "#" in spec:
            pat = re.sub(r"#+", "*", spec)
            files.extend(sorted(glob.glob(pat), key=_natural_key))
        elif any(ch in spec for ch in "*?[]"):
            files.extend(sorted(glob.glob(spec), key=_natural_key))
        elif p.is_file():
            files.append(str(p))
        else:
            raise FileNotFoundError(f"Input path or pattern matched nothing: {spec}")

    seen = set()
    uniq: List[str] = []
    for f in files:
        rf = os.path.abspath(f)
        if rf not in seen:
            seen.add(rf)
            uniq.append(f)
    return uniq


def _read_all_exr_channels(path: str) -> Tuple[int, int, Dict[str, np.ndarray]]:
    """Read all float32 channels across every subimage/part of an OpenEXR file."""
    if oiio is None:
        raise RuntimeError(
            "OpenImageIO is not available. Run via Blender's bundled Python 3.13."
        )
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise RuntimeError(f"OpenImageIO failed to open '{path}': {oiio.geterror()}")
    channels: Dict[str, np.ndarray] = {}
    width = 0
    height = 0
    try:
        sub_idx = 0
        while True:
            spec = inp.spec()
            if sub_idx == 0:
                width, height = int(spec.width), int(spec.height)
            elif int(spec.width) != width or int(spec.height) != height:
                sub_idx += 1
                if not inp.seek_subimage(sub_idx, 0):
                    break
                continue

            pixels = inp.read_image(format="float")
            if pixels is None:
                raise RuntimeError(
                    f"Failed reading subimage {sub_idx} of '{path}': {oiio.geterror()}"
                )
            arr = np.asarray(pixels, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[:, :, None]

            part_name = ""
            if hasattr(spec, "get_string_attribute"):
                part_name = (
                    spec.get_string_attribute("oiio:subimagename", "")
                    or spec.get_string_attribute("name", "")
                )

            for ci, cname in enumerate(spec.channelnames):
                plane = np.ascontiguousarray(arr[:, :, ci], dtype=np.float32)
                channels[cname] = plane
                if part_name and "." not in cname:
                    channels[f"{part_name}.{cname}"] = plane

            sub_idx += 1
            if not inp.seek_subimage(sub_idx, 0):
                break
    finally:
        inp.close()
    return width, height, channels


def _index_passes(
    channels: Dict[str, np.ndarray],
    preferred_layer: Optional[str] = None,
) -> Tuple[str, Dict[str, Dict[str, np.ndarray]]]:
    by_layer: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for full_name, plane in channels.items():
        parts = full_name.split(".")
        if len(parts) >= 3:
            layer = parts[0]
            pname = ".".join(parts[1:-1]).strip().lower()
            ch = parts[-1].strip().upper()
        elif len(parts) == 2:
            layer = ""
            pname = parts[0].strip().lower()
            ch = parts[1].strip().upper()
        else:
            layer = ""
            ch = parts[0].strip().upper()
            pname = "depth" if ch == "Z" else "__flat__"
        by_layer.setdefault(layer, {}).setdefault(pname, {})[ch] = plane

    non_empty = [k for k in by_layer.keys() if k]
    chosen_layer = ""
    if preferred_layer:
        for k in by_layer.keys():
            if k.lower() == preferred_layer.lower():
                chosen_layer = k
                break
    elif non_empty:
        for cand in ("ViewLayer", "RenderLayer", "View Layer"):
            if cand in by_layer:
                chosen_layer = cand
                break
        if not chosen_layer:
            chosen_layer = non_empty[0]

    merged: Dict[str, Dict[str, np.ndarray]] = {}
    if "" in by_layer:
        for pname, cmap in by_layer[""].items():
            merged[pname] = dict(cmap)
    if chosen_layer and chosen_layer in by_layer:
        for pname, cmap in by_layer[chosen_layer].items():
            merged[pname] = dict(cmap)
    return chosen_layer, merged


def _pick_pass(
    passes: Dict[str, Dict[str, np.ndarray]],
    candidates: Sequence[str],
    chan_sets: Sequence[Tuple[str, ...]],
    fill_missing_last: Optional[float] = None,
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    for cand in candidates:
        key = cand.strip().lower()
        if key not in passes:
            continue
        cmap = passes[key]
        for cset in chan_sets:
            if all(c in cmap for c in cset):
                if len(cset) == 1:
                    return cand, np.ascontiguousarray(cmap[cset[0]], dtype=np.float32)
                return cand, np.ascontiguousarray(
                    np.stack([cmap[c] for c in cset], axis=-1), dtype=np.float32
                )
            if (
                fill_missing_last is not None
                and len(cset) == 4
                and all(c in cmap for c in cset[:3])
            ):
                ref = cmap[cset[0]]
                alpha = np.full_like(ref, fill_missing_last, dtype=np.float32)
                return cand, np.ascontiguousarray(
                    np.stack([cmap[cset[0]], cmap[cset[1]], cmap[cset[2]], alpha], axis=-1),
                    dtype=np.float32,
                )
        if len(chan_sets[0]) == 1 and len(cmap) == 1:
            only_plane = next(iter(cmap.values()))
            return cand, np.ascontiguousarray(only_plane, dtype=np.float32)
    return None, None


def save_exr(
    path: str,
    rgba: np.ndarray,
    compression: str = "zip",
    extra_channels: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    if oiio is None:
        raise RuntimeError("OpenImageIO is required to write EXR files.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w, c = rgba.shape
    if c != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got shape {rgba.shape}")
    ch_names = ["R", "G", "B", "A"]
    planes = [np.ascontiguousarray(rgba[:, :, i], dtype=np.float32) for i in range(4)]
    if extra_channels:
        for k, arr in extra_channels.items():
            if arr.shape == (h, w):
                ch_names.append(k)
                planes.append(np.ascontiguousarray(arr, dtype=np.float32))
    stacked = np.ascontiguousarray(np.stack(planes, axis=-1), dtype=np.float32)
    spec = oiio.ImageSpec(w, h, len(ch_names), "float")
    spec.channelnames = tuple(ch_names)
    spec.attribute("compression", compression)
    spec.attribute("Software", "metalfx_denoise.py (Apple MTLFXTemporalDenoisedScaler)")
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"OpenImageIO failed creating '{path}': {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"OpenImageIO failed opening '{path}': {oiio.geterror()}")
        if not out.write_image(stacked):
            raise RuntimeError(f"OpenImageIO failed writing '{path}': {oiio.geterror()}")
    finally:
        out.close()


def save_preview_png(path: str, rgba: np.ndarray, exposure_ev: float = 0.0) -> None:
    """Write an ACES-filmic (Narkowicz 2015) + sRGB 8-bit PNG preview."""
    if oiio is None:
        raise RuntimeError("OpenImageIO is required to write PNG previews.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rgb = np.maximum(np.nan_to_num(rgba[:, :, :3], nan=0.0, posinf=FP16_MAX, neginf=0.0), 0.0)
    if exposure_ev != 0.0:
        rgb = rgb * float(2.0 ** exposure_ev)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((rgb * (a * rgb + b)) / (rgb * (c * rgb + d) + e), 0.0, 1.0)
    srgb = np.where(
        mapped <= 0.0031308,
        mapped * 12.92,
        1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055,
    )
    alpha = np.clip(np.nan_to_num(rgba[:, :, 3:4], nan=1.0), 0.0, 1.0)
    u8 = np.ascontiguousarray(
        np.round(np.concatenate([srgb, alpha], axis=-1) * 255.0).astype(np.uint8)
    )
    h, w, _ = u8.shape
    spec = oiio.ImageSpec(w, h, 4, "uint8")
    spec.channelnames = ("R", "G", "B", "A")
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"OpenImageIO failed creating preview '{path}': {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"OpenImageIO failed opening preview '{path}': {oiio.geterror()}")
        if not out.write_image(u8):
            raise RuntimeError(f"OpenImageIO failed writing preview '{path}': {oiio.geterror()}")
    finally:
        out.close()


def save_gray_png(path: str, mask: np.ndarray) -> None:
    if oiio is None:
        raise RuntimeError("OpenImageIO is required to write PNG masks.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    u8 = np.ascontiguousarray(
        np.round(np.clip(np.nan_to_num(mask, nan=0.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    )
    h, w = u8.shape
    spec = oiio.ImageSpec(w, h, 1, "uint8")
    spec.channelnames = ("Y",)
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"OpenImageIO failed creating mask '{path}': {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"OpenImageIO failed opening mask '{path}': {oiio.geterror()}")
        if not out.write_image(u8):
            raise RuntimeError(f"OpenImageIO failed writing mask '{path}': {oiio.geterror()}")
    finally:
        out.close()


# ---------------------------------------------------------------------------
# Camera matrices, depth -> NDC, normal space, and reactive mask helpers
# ---------------------------------------------------------------------------

def make_perspective_metal(
    width: int,
    height: int,
    fov_y_deg: float,
    near: float,
    far: float,
    depth_reversed: bool,
) -> np.ndarray:
    """Build 4x4 row-major right-handed (+X right, +Y up, -Z fwd) -> Metal NDC (z in [0,1])."""
    aspect = float(width) / max(float(height), 1.0)
    fov_y = math.radians(max(1.0, min(179.0, float(fov_y_deg))))
    fy = 1.0 / math.tan(0.5 * fov_y)
    fx = fy / aspect
    n = max(1e-5, float(near))
    f = max(n + 1e-3, float(far))
    inv_fn = 1.0 / (f - n)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = fx
    m[1, 1] = fy
    if depth_reversed:
        m[2, 2] = n * inv_fn
        m[2, 3] = (f * n) * inv_fn
    else:
        m[2, 2] = -f * inv_fn
        m[2, 3] = -(f * n) * inv_fn
    m[3, 2] = -1.0
    return np.ascontiguousarray(m, dtype=np.float32)


def opengl_proj_to_metal(p_gl: np.ndarray, depth_reversed: bool) -> np.ndarray:
    """Convert OpenGL projection matrix (z in [-1, 1]) to Metal NDC (z in [0, 1])."""
    m = np.array(p_gl, dtype=np.float64, copy=True)
    if depth_reversed:
        m[2, :] = 0.5 * (m[3, :] - m[2, :])
    else:
        m[2, :] = 0.5 * (m[2, :] + m[3, :])
    return np.ascontiguousarray(m, dtype=np.float32)


@dataclass
class CameraFrame:
    world_to_view: np.ndarray      # (4, 4) float32 row-major
    view_to_clip: np.ndarray       # (4, 4) float32 row-major (Metal NDC matching depth_reversed)
    near: float
    far: float
    camera_type: str = "PERSP"
    jitter_x: float = 0.0
    jitter_y: float = 0.0
    pre_exposure: Optional[float] = None
    from_file: bool = False
    follow_reflections: Optional[bool] = None
    albedo_roughness_weighting: Optional[bool] = None


def load_cameras_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_camera_frame(
    cam_doc: Optional[Dict[str, Any]],
    frame_number: int,
    width: int,
    height: int,
    depth_reversed: bool,
    fallback_fov_y: float,
    fallback_near: float,
    fallback_far: float,
) -> CameraFrame:
    default_w2v = np.eye(4, dtype=np.float32)
    default_v2c = make_perspective_metal(
        width, height, fallback_fov_y, fallback_near, fallback_far, depth_reversed
    )
    if not cam_doc:
        return CameraFrame(
            world_to_view=default_w2v,
            view_to_clip=default_v2c,
            near=fallback_near,
            far=fallback_far,
            from_file=False,
        )

    rec: Optional[Dict[str, Any]] = None
    frames_obj = cam_doc.get("frames")
    if isinstance(frames_obj, dict):
        rec = frames_obj.get(str(frame_number))
    elif isinstance(frames_obj, list):
        for item in frames_obj:
            if isinstance(item, dict) and int(item.get("frame", -999999)) == frame_number:
                rec = item
                break

    if rec is None:
        return CameraFrame(
            world_to_view=default_w2v,
            view_to_clip=default_v2c,
            near=fallback_near,
            far=fallback_far,
            from_file=False,
        )

    w2v_raw = rec.get("world_to_view")
    w2v = (
        np.ascontiguousarray(np.asarray(w2v_raw, dtype=np.float32).reshape(4, 4))
        if w2v_raw is not None
        else default_w2v
    )

    near = float(rec.get("clip_start", rec.get("near", fallback_near)))
    far = float(rec.get("clip_end", rec.get("far", fallback_far)))
    cam_type = str(rec.get("camera_type", "PERSP")).upper()

    v2c: Optional[np.ndarray] = None
    if depth_reversed and rec.get("view_to_clip_reversed_z") is not None:
        v2c = np.asarray(rec["view_to_clip_reversed_z"], dtype=np.float32).reshape(4, 4)
    elif (not depth_reversed) and rec.get("view_to_clip_standard_z") is not None:
        v2c = np.asarray(rec["view_to_clip_standard_z"], dtype=np.float32).reshape(4, 4)
    elif rec.get("view_to_clip_opengl") is not None:
        p_gl = np.asarray(rec["view_to_clip_opengl"], dtype=np.float32).reshape(4, 4)
        v2c = opengl_proj_to_metal(p_gl, depth_reversed)
    elif rec.get("view_to_clip") is not None:
        v2c_in = np.asarray(rec["view_to_clip"], dtype=np.float32).reshape(4, 4)
        conv = str(rec.get("depth_convention", cam_doc.get("depth_convention", "metal_reversed_z"))).lower()
        if "opengl" in conv:
            v2c = opengl_proj_to_metal(v2c_in, depth_reversed)
        elif ("reversed" in conv and not depth_reversed) or ("standard" in conv and depth_reversed):
            # Flip z_ndc = 1 - z_ndc => row2' = row3 - row2.
            v2c = v2c_in.copy()
            v2c[2, :] = v2c[3, :] - v2c[2, :]
        else:
            v2c = v2c_in

    if v2c is None:
        fov_y = math.degrees(float(rec["angle_y"])) if "angle_y" in rec else fallback_fov_y
        v2c = make_perspective_metal(width, height, fov_y, near, far, depth_reversed)

    meta = cam_doc.get("denoising_pass_options", {})
    follow_refl = rec.get("denoising_pass_follow_reflections", meta.get("follow_reflections"))
    alb_rw = rec.get(
        "denoising_pass_use_albedo_roughness_weighting",
        meta.get("use_albedo_roughness_weighting"),
    )

    jitter = rec.get("jitter")
    jx = float(rec.get("jitter_x", jitter[0] if isinstance(jitter, (list, tuple)) and len(jitter) >= 2 else 0.0))
    jy = float(rec.get("jitter_y", jitter[1] if isinstance(jitter, (list, tuple)) and len(jitter) >= 2 else 0.0))
    pre_exp = rec.get("pre_exposure")

    return CameraFrame(
        world_to_view=np.ascontiguousarray(w2v, dtype=np.float32),
        view_to_clip=np.ascontiguousarray(v2c, dtype=np.float32),
        near=near,
        far=far,
        camera_type=cam_type,
        jitter_x=jx,
        jitter_y=jy,
        pre_exposure=float(pre_exp) if pre_exp is not None else None,
        from_file=True,
        follow_reflections=bool(follow_refl) if follow_refl is not None else None,
        albedo_roughness_weighting=bool(alb_rw) if alb_rw is not None else None,
    )


def detect_camera_cut(
    prev_cam: Optional[CameraFrame],
    curr_cam: CameraFrame,
    angle_deg_thresh: float,
    dist_thresh: float,
) -> Tuple[bool, str]:
    if prev_cam is None or not (prev_cam.from_file and curr_cam.from_file):
        return False, ""
    if angle_deg_thresh <= 0.0 and dist_thresh <= 0.0:
        return False, ""
    try:
        v2w_prev = np.linalg.inv(prev_cam.world_to_view.astype(np.float64))
        v2w_curr = np.linalg.inv(curr_cam.world_to_view.astype(np.float64))
    except np.linalg.LinAlgError:
        return False, ""

    if angle_deg_thresh > 0.0:
        # Forward vector in view space is (0, 0, -1) -> -col 2 of v2w.
        f0 = -v2w_prev[:3, 2]
        f1 = -v2w_curr[:3, 2]
        n0 = float(np.linalg.norm(f0))
        n1 = float(np.linalg.norm(f1))
        if n0 > 1e-8 and n1 > 1e-8:
            cos_a = max(-1.0, min(1.0, float(np.dot(f0, f1) / (n0 * n1))))
            ang = math.degrees(math.acos(cos_a))
            if ang >= angle_deg_thresh:
                return True, f"angle jump {ang:.1f} deg >= {angle_deg_thresh:.1f} deg"
    if dist_thresh > 0.0:
        dist = float(np.linalg.norm(v2w_curr[:3, 3] - v2w_prev[:3, 3]))
        if dist >= dist_thresh:
            return True, f"translation jump {dist:.2f} >= {dist_thresh:.2f}"
    return False, ""


def compute_ray_cos_theta(width: int, height: int, view_to_clip: np.ndarray) -> np.ndarray:
    """Compute cos(theta) = -ray_dir_view.z for each top-down pixel center (for ray-length -> Z)."""
    p = view_to_clip.astype(np.float64)
    fx = abs(float(p[0, 0]))
    fy = abs(float(p[1, 1]))
    cx = float(p[0, 2])
    cy = float(p[1, 2])
    if fx < 1e-8 or fy < 1e-8:
        return np.ones((height, width), dtype=np.float32)
    xs = ((np.arange(width, dtype=np.float64) + 0.5) / float(width)) * 2.0 - 1.0
    # Top-down row 0 corresponds to y_ndc = +1 in Metal NDC.
    ys = 1.0 - ((np.arange(height, dtype=np.float64) + 0.5) / float(height)) * 2.0
    vx = (xs[None, :] + cx) / fx
    vy = (ys[:, None] + cy) / fy
    cos_t = 1.0 / np.sqrt(vx * vx + vy * vy + 1.0)
    return np.ascontiguousarray(cos_t, dtype=np.float32)


def linear_depth_to_ndc(
    linear_depth: np.ndarray,
    cam: CameraFrame,
    depth_reversed: bool,
    is_ray_length: bool = False,
    cos_theta_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert positive linear Cycles depth to Metal NDC [0, 1] matching cam.view_to_clip.

    Returns (ndc_depth float32, sky_mask bool).
    """
    d = linear_depth.astype(np.float32, copy=False)
    finite = np.isfinite(d)
    far_cut = min(DEPTH_SENTINEL, max(cam.far * 0.999, cam.near + 1.0)) if cam.far < DEPTH_SENTINEL else DEPTH_SENTINEL
    sky_mask = (~finite) | (d <= 0.0) | (d >= DEPTH_SENTINEL)

    z = np.where(sky_mask, np.float32(cam.far), d)
    if is_ray_length and cam.camera_type == "PERSP":
        cos_t = cos_theta_cache if cos_theta_cache is not None else compute_ray_cos_theta(
            d.shape[1], d.shape[0], cam.view_to_clip
        )
        z = z * cos_t

    # Also treat exact far-clip writes (e.g. Cycles Denoising Depth background) as sky.
    sky_mask = sky_mask | (z >= far_cut)

    z_clamped = np.maximum(z, np.float32(max(cam.near, 1e-5)))
    zv = -z_clamped  # Blender right-handed view space: -Z is forward
    p = cam.view_to_clip
    num = np.float32(p[2, 2]) * zv + np.float32(p[2, 3])
    den = np.float32(p[3, 2]) * zv + np.float32(p[3, 3])
    safe_den = np.where(np.abs(den) < 1e-12, np.float32(1e-12), den)
    ndc = num / safe_den

    if depth_reversed:
        ndc = np.clip(ndc, np.float32(1e-6), np.float32(1.0))
        ndc = np.where(sky_mask, np.float32(0.0), ndc)
    else:
        ndc = np.clip(ndc, np.float32(0.0), np.float32(1.0 - 1e-6))
        ndc = np.where(sky_mask, np.float32(1.0), ndc)

    return np.ascontiguousarray(ndc, dtype=np.float32), sky_mask


def prepare_normals(
    raw_normal: np.ndarray,
    source_is_cycles_cam: bool,
    target_space: str,
    world_to_view: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Cycles normals to signed unit-length target_space ('world' or 'view').

    Returns (normal_xyz float32 in [-1, 1], zero_normal_mask bool).
    """
    n = np.nan_to_num(raw_normal.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    mag = np.linalg.norm(n, axis=-1)
    zero_mask = mag < 0.05

    r_w2v = world_to_view[:3, :3].astype(np.float32)
    if source_is_cycles_cam:
        # Cycles camera space has +Z forward; Blender right-handed view space has -Z forward.
        n[:, :, 2] = -n[:, :, 2]
        if target_space == "world":
            # n_world = R_w2v^T @ n_view  <=>  row-vector n_view @ R_w2v
            n = n @ r_w2v
    else:
        # Raw Cycles 'Normal' pass is already in world space.
        if target_space == "view":
            try:
                r_inv = np.linalg.inv(r_w2v.astype(np.float64)).astype(np.float32)
                n = n @ r_inv
            except np.linalg.LinAlgError:
                n = n @ r_w2v.T

    mag2 = np.linalg.norm(n, axis=-1, keepdims=True)
    safe_mag = np.where(mag2 > 1e-5, mag2, np.float32(1.0))
    n = np.where(zero_mask[:, :, None], np.float32(0.0), n / safe_mag)
    n = np.clip(n, np.float32(-1.0), np.float32(1.0))
    return np.ascontiguousarray(n, dtype=np.float32), zero_mask


def _box_blur_3x3(img: np.ndarray) -> np.ndarray:
    """Fast 3x3 average via edge padding (suppresses 1-pixel MC fireflies in spike detection)."""
    p = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    return (
        p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
        + p[1:-1, 0:-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:,   0:-2] + p[2:,   1:-1] + p[2:,   2:]
    ) * np.float32(1.0 / 9.0)


def _dilate_bool_3x3(mask: np.ndarray) -> np.ndarray:
    """Fast 3x3 binary dilation via edge padding."""
    p = np.pad(mask, ((1, 1), (1, 1)), mode="edge")
    return (
        p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:]
        | p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
        | p[2:,   0:-2] | p[2:,   1:-1] | p[2:,   2:]
    )


def _max_abs_diff_3x3(img: np.ndarray) -> np.ndarray:
    """Max absolute difference between each pixel and its 8 neighbors."""
    p = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    c = p[1:-1, 1:-1]
    d = np.abs(p[0:-2, 0:-2] - c)
    for sl in (
        (slice(0, -2), slice(1, -1)),
        (slice(0, -2), slice(2, None)),
        (slice(1, -1), slice(0, -2)),
        (slice(1, -1), slice(2, None)),
        (slice(2, None), slice(0, -2)),
        (slice(2, None), slice(1, -1)),
        (slice(2, None), slice(2, None)),
    ):
        np.maximum(d, np.abs(p[sl] - c), out=d)
    return d


def hdr_compress_forward(
    rgb_exposed: np.ndarray,
    mode: str,
    knee: float,
) -> Tuple[np.ndarray, int]:
    """Invertible soft HDR highlight compression in exposed linear RGB space.

    Sanitizes NaN/Inf/negative values to 0 and keeps values strictly bounded for FP16 MetalFX.
    Returns (compressed float32 (H,W,3), count of pixels exceeding knee/2).
    """
    finite = np.isfinite(rgb_exposed)
    e = np.where(finite, np.maximum(rgb_exposed, np.float32(0.0)), np.float32(0.0)).astype(
        np.float32, copy=False
    )
    if mode == "none":
        return np.ascontiguousarray(e, dtype=np.float32), 0

    k = np.float32(max(1e-3, float(knee)))
    inv_k = np.float32(1.0 / float(k))
    fp16_cap = np.float32(min(float(k) * 16.0, 60000.0))

    if mode == "reinhard":
        # Luminance-preserving Reinhard shoulder: scale = 1 / (1 + luma / K).
        luma = (
            np.float32(0.2126) * e[:, :, 0]
            + np.float32(0.7152) * e[:, :, 1]
            + np.float32(0.0722) * e[:, :, 2]
        )
        n_comp = int(np.count_nonzero(luma > np.float32(0.5) * k))
        scale = np.float32(1.0) / (np.float32(1.0) + luma * inv_k)
        out = np.minimum(e * scale[:, :, None], fp16_cap)
        return np.ascontiguousarray(out, dtype=np.float32), n_comp

    if mode == "karis":
        # Max-channel Karis shoulder: strictly caps every RGB channel in [0, K), preserves hue.
        mx = np.max(e, axis=-1)
        n_comp = int(np.count_nonzero(mx > np.float32(0.5) * k))
        scale = np.float32(1.0) / (np.float32(1.0) + mx * inv_k)
        out = e * scale[:, :, None]
        return np.ascontiguousarray(out, dtype=np.float32), n_comp

    if mode == "log":
        # Smooth hue-preserving log shoulder with unit slope at 0: m' = K * log1p(m / K).
        mx = np.max(e, axis=-1)
        n_comp = int(np.count_nonzero(mx > np.float32(0.5) * k))
        mp = k * np.log1p(mx * inv_k)
        safe_mx = np.where(mx > np.float32(1e-8), mx, np.float32(1.0))
        scale = np.where(mx > np.float32(1e-8), mp / safe_mx, np.float32(1.0))
        out = np.minimum(e * scale[:, :, None], np.float32(60000.0))
        return np.ascontiguousarray(out, dtype=np.float32), n_comp

    raise ValueError(f"Unknown --hdr-compress mode: {mode!r}")


def hdr_compress_inverse(
    rgb_compressed: np.ndarray,
    mode: str,
    knee: float,
    eps: float = 1e-3,
) -> Tuple[np.ndarray, int]:
    """Exact bounded inverse of hdr_compress_forward()."""
    finite = np.isfinite(rgb_compressed)
    y = np.where(finite, np.maximum(rgb_compressed, np.float32(0.0)), np.float32(0.0)).astype(
        np.float32, copy=False
    )
    if mode == "none":
        return np.ascontiguousarray(y, dtype=np.float32), 0

    k = np.float32(max(1e-3, float(knee)))
    inv_k = np.float32(1.0 / float(k))
    eps_f = np.float32(max(1e-6, min(0.25, float(eps))))

    if mode == "reinhard":
        luma = (
            np.float32(0.2126) * y[:, :, 0]
            + np.float32(0.7152) * y[:, :, 1]
            + np.float32(0.0722) * y[:, :, 2]
        )
        raw_den = np.float32(1.0) - luma * inv_k
        n_clamp = int(np.count_nonzero(raw_den < eps_f))
        scale = np.float32(1.0) / np.maximum(raw_den, eps_f)
        out = y * scale[:, :, None]
        out = np.where(np.isfinite(out), np.maximum(out, np.float32(0.0)), np.float32(0.0))
        return np.ascontiguousarray(out, dtype=np.float32), n_clamp

    if mode == "karis":
        mx = np.max(y, axis=-1)
        raw_den = np.float32(1.0) - mx * inv_k
        n_clamp = int(np.count_nonzero(raw_den < eps_f))
        scale = np.float32(1.0) / np.maximum(raw_den, eps_f)
        out = y * scale[:, :, None]
        out = np.where(np.isfinite(out), np.maximum(out, np.float32(0.0)), np.float32(0.0))
        return np.ascontiguousarray(out, dtype=np.float32), n_clamp

    if mode == "log":
        mx = np.max(y, axis=-1)
        mp_max = np.float32(float(k) * math.log1p(1.0 / float(eps_f)))
        n_clamp = int(np.count_nonzero(mx > mp_max))
        mp = np.minimum(mx, mp_max)
        m = k * np.expm1(mp * inv_k)
        safe_mx = np.where(mx > np.float32(1e-8), mx, np.float32(1.0))
        scale = np.where(mx > np.float32(1e-8), m / safe_mx, np.float32(1.0))
        out = y * scale[:, :, None]
        out = np.where(np.isfinite(out), np.maximum(out, np.float32(0.0)), np.float32(0.0))
        return np.ascontiguousarray(out, dtype=np.float32), n_clamp

    raise ValueError(f"Unknown --hdr-compress mode: {mode!r}")


def compute_sequence_exposure_scale(
    color_rgba: np.ndarray,
    mode: str,
    cam_pre_exposure: Optional[float],
) -> float:
    """Compute a constant per-sequence exposure multiplier bringing HDR radiance into exposed space.

    For explicit --pre-exposure floats, returns that exact value.
    In 'auto' mode, leaves already-exposed scenes (median luma <= 2.0) at 1.0 (or cam_pre_exposure)
    and normalizes un-exposed physical-sky scenes (median luma > 2.0) to median ~0.35.
    """
    if mode != "auto":
        val = float(mode)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"--pre-exposure must be 'auto' or a positive float, got {mode!r}")
        return val
    if cam_pre_exposure is not None and math.isfinite(cam_pre_exposure) and cam_pre_exposure > 0.0:
        if abs(float(cam_pre_exposure) - 1.0) > 1e-6:
            return float(cam_pre_exposure)
    rgb = color_rgba[:, :, :3]
    finite = np.all(np.isfinite(rgb), axis=-1)
    if not np.any(finite):
        return 1.0
    r = np.maximum(rgb[:, :, 0][finite], np.float32(0.0))
    g = np.maximum(rgb[:, :, 1][finite], np.float32(0.0))
    b = np.maximum(rgb[:, :, 2][finite], np.float32(0.0))
    luma = np.float32(0.2126) * r + np.float32(0.7152) * g + np.float32(0.0722) * b
    pos = luma[luma > np.float32(1e-4)]
    if pos.size == 0:
        return 1.0
    med = float(np.median(pos))
    if med > 2.0:
        return max(1e-5, min(1.0, 0.35 / med))
    return 1.0


def reproject_zero_motion_volumes(
    motion_cycles_xy: Optional[np.ndarray],
    depth_raw: Optional[np.ndarray],
    sky_mask: np.ndarray,
    vol_zero_norm: np.ndarray,
    curr_cam: CameraFrame,
    prev_cam: Optional[CameraFrame],
    is_ray_length: bool = False,
    cos_theta_cache: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Fill Cycles' zero motion vectors on static world-space volumes via exact camera reprojection.

    Cycles does not populate Vector / Denoising Backward Motion on volume hits (writes (0, 0)),
    causing severe motion streaking when the camera moves past VDB clouds/fog. For normal-less
    non-sky pixels with near-zero motion and valid depth, reprojects from curr_cam into prev_cam
    and writes Cycles Y-up pixel deltas (pos_prev - pos_curr).

    Returns (updated_motion_xy, reprojected_bool_mask).
    """
    h, w = sky_mask.shape
    empty_mask = np.zeros((h, w), dtype=bool)
    if (
        motion_cycles_xy is None
        or depth_raw is None
        or prev_cam is None
        or curr_cam.camera_type != "PERSP"
        or prev_cam.camera_type != "PERSP"
    ):
        return motion_cycles_xy, empty_mask

    if float(np.max(np.abs(curr_cam.world_to_view - prev_cam.world_to_view))) < 1e-6 and float(
        np.max(np.abs(curr_cam.view_to_clip - prev_cam.view_to_clip))
    ) < 1e-6:
        return motion_cycles_xy, empty_mask

    vol_mask = (~sky_mask) & vol_zero_norm
    if not np.any(vol_mask):
        return motion_cycles_xy, empty_mask

    mv_zero = (
        np.isfinite(motion_cycles_xy[:, :, 0])
        & np.isfinite(motion_cycles_xy[:, :, 1])
        & (
            motion_cycles_xy[:, :, 0] * motion_cycles_xy[:, :, 0]
            + motion_cycles_xy[:, :, 1] * motion_cycles_xy[:, :, 1]
            < np.float32(1e-10)
        )
    )
    cand = vol_mask & mv_zero & np.isfinite(depth_raw) & (depth_raw > np.float32(max(curr_cam.near, 1e-4)))
    if not np.any(cand):
        return motion_cycles_xy, empty_mask

    ys, xs = np.nonzero(cand)
    p_cur = curr_cam.view_to_clip.astype(np.float64)
    p_prv = prev_cam.view_to_clip.astype(np.float64)
    if abs(p_cur[0, 0]) < 1e-9 or abs(p_cur[1, 1]) < 1e-9:
        return motion_cycles_xy, empty_mask

    try:
        rel = prev_cam.world_to_view.astype(np.float64) @ np.linalg.inv(
            curr_cam.world_to_view.astype(np.float64)
        )
    except np.linalg.LinAlgError:
        return motion_cycles_xy, empty_mask

    d = depth_raw[ys, xs].astype(np.float64)
    ndc_x = (xs.astype(np.float64) + 0.5) / float(w) * 2.0 - 1.0
    ndc_y = 1.0 - (ys.astype(np.float64) + 0.5) / float(h) * 2.0
    # Blender right-handed view space: x_ndc = P00*x/(-z) + P02*(-1)? Note P[0,2] multiplies z (-1 fwd).
    rx = (ndc_x + p_cur[0, 2]) / p_cur[0, 0]
    ry = (ndc_y + p_cur[1, 2]) / p_cur[1, 1]
    if is_ray_length:
        if cos_theta_cache is not None:
            z_pos = d * cos_theta_cache[ys, xs].astype(np.float64)
        else:
            z_pos = d / np.sqrt(rx * rx + ry * ry + 1.0)
    else:
        z_pos = d

    xv = rx * z_pos
    yv = ry * z_pos
    zv = -z_pos

    px = rel[0, 0] * xv + rel[0, 1] * yv + rel[0, 2] * zv + rel[0, 3]
    py = rel[1, 0] * xv + rel[1, 1] * yv + rel[1, 2] * zv + rel[1, 3]
    pz = rel[2, 0] * xv + rel[2, 1] * yv + rel[2, 2] * zv + rel[2, 3]

    cx = p_prv[0, 0] * px + p_prv[0, 1] * py + p_prv[0, 2] * pz + p_prv[0, 3]
    cy = p_prv[1, 0] * px + p_prv[1, 1] * py + p_prv[1, 2] * pz + p_prv[1, 3]
    cw = p_prv[3, 0] * px + p_prv[3, 1] * py + p_prv[3, 2] * pz + p_prv[3, 3]

    ok = np.isfinite(cw) & (cw > 1e-6)
    if not np.any(ok):
        return motion_cycles_xy, empty_mask

    ys_ok = ys[ok]
    xs_ok = xs[ok]
    nx_p = cx[ok] / cw[ok]
    ny_p = cy[ok] / cw[ok]
    x_prev = (nx_p + 1.0) * 0.5 * float(w) - 0.5
    y_prev = (1.0 - ny_p) * 0.5 * float(h) - 0.5

    dx_td = x_prev - xs_ok.astype(np.float64)
    dy_td = y_prev - ys_ok.astype(np.float64)
    # Cycles stores Y-up (pos_prev - pos_curr); mv_scale_y = -1 converts back to top-down.
    out_mv = np.array(motion_cycles_xy, dtype=np.float32, copy=True)
    out_mv[ys_ok, xs_ok, 0] = dx_td.astype(np.float32)
    out_mv[ys_ok, xs_ok, 1] = (-dy_td).astype(np.float32)

    reproj_mask = np.zeros((h, w), dtype=bool)
    reproj_mask[ys_ok, xs_ok] = True
    return np.ascontiguousarray(out_mv, dtype=np.float32), reproj_mask


def compute_auto_reactive_mask(
    color_rgba: np.ndarray,
    sky_mask: np.ndarray,
    zero_normal_mask: np.ndarray,
    diffuse_albedo: Optional[np.ndarray],
    specular_albedo: Optional[np.ndarray],
    has_sky_motion: bool,
    prev_luma_smooth: Optional[np.ndarray],
    motion_cycles_xy: Optional[np.ndarray],
    motion_scale_x: float,
    motion_scale_y: float,
    strength: float,
    emit_luma_thresh: float,
    spike_log_thresh: float,
    depth_raw: Optional[np.ndarray] = None,
    vol_reproj_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a [0, 1] MetalFX reactive mask to prevent ghosting on:
      1. Sky / depth-sentinel background pixels (lower weight if analytical sky motion exists).
      2. Volumetric / normal-less pixels (||normal|| < 0.05 on non-sky hits), with elevated
         weight on volumetric cloud silhouettes, log-depth discontinuities, and high-variance edges.
      3. High-luminance self-emissive pixels (low albedo + high linear luminance: afterburners/lamps).
      4. Neighborhood-averaged temporal luminance spikes (flashing lights, without triggering on
         isolated 1-pixel Monte Carlo fireflies!).

    Expects color_rgba in exposed (or compressed exposed) linear space so thresholds remain calibrated.
    Returns (reactive_mask float32 (H,W), current_luma_smooth float32 (H,W)).
    """
    rgb = np.maximum(
        np.nan_to_num(color_rgba[:, :, :3], nan=0.0, posinf=FP16_MAX, neginf=0.0),
        np.float32(0.0),
    )
    luma = (
        np.float32(0.2126) * rgb[:, :, 0]
        + np.float32(0.7152) * rgb[:, :, 1]
        + np.float32(0.0722) * rgb[:, :, 2]
    )
    luma_smooth = _box_blur_3x3(luma)
    h, w = luma.shape
    mask = np.zeros((h, w), dtype=np.float32)

    if strength <= 0.0:
        return mask, luma_smooth

    s = np.float32(max(0.0, min(1.0, strength)))

    # 1. Sky / background (depth sentinel).
    sky_w = np.float32(0.15 if has_sky_motion else 0.55) * s
    mask = np.where(sky_mask, np.maximum(mask, sky_w), mask)

    # 2. Normal-less volumes / transparent rays / volumetric cloud edges.
    vol_mask = (~sky_mask) & zero_normal_mask
    if np.any(vol_mask):
        if vol_reproj_mask is not None and np.any(vol_reproj_mask):
            # Reprojected volumes have accurate camera-parallax motion vectors: let MetalFX
            # accumulate more cleanly in cloud interiors while keeping depth/silhouette edges reactive.
            vol_base = np.where(vol_reproj_mask, np.float32(0.35) * s, np.float32(0.70) * s)
        else:
            vol_base = np.float32(0.65) * s
        mask = np.where(vol_mask, np.maximum(mask, vol_base), mask)

        # 2a. Cloud-to-sky silhouette boundary (1-px ring on both sides).
        cloud_sil = (_dilate_bool_3x3(vol_mask) & sky_mask) | (_dilate_bool_3x3(sky_mask) & vol_mask)
        mask = np.where(cloud_sil, np.maximum(mask, np.float32(0.95) * s), mask)

        # 2b. Volumetric log-depth jumps (overlapping cloud layers / wispy edges).
        if depth_raw is not None:
            d_safe = np.where(
                np.isfinite(depth_raw) & (depth_raw > np.float32(0.0)) & (~sky_mask),
                depth_raw,
                np.float32(0.0),
            )
            log_d = np.log1p(d_safe)
            d_jump = _max_abs_diff_3x3(log_d)
            r_djump = np.clip((d_jump - np.float32(0.30)) * np.float32(1.0), np.float32(0.0), np.float32(1.0))
            mask = np.where(vol_mask, np.maximum(mask, (np.float32(0.45) + np.float32(0.55) * r_djump) * s * (r_djump > 0.0)), mask)

        # 2c. Local 3x3 luminance variance on volume boundaries (crisp silver linings / wispy edges).
        luma_sq_smooth = _box_blur_3x3(luma * luma)
        luma_std = np.sqrt(np.maximum(luma_sq_smooth - luma_smooth * luma_smooth, np.float32(0.0)))
        cov = luma_std / (luma_smooth + np.float32(0.05))
        r_var = np.clip((cov - np.float32(0.25)) * np.float32(1.5), np.float32(0.0), np.float32(1.0))
        mask = np.where(vol_mask & (r_var > np.float32(0.0)), np.maximum(mask, (np.float32(0.40) + np.float32(0.55) * r_var) * s), mask)

    # 3. High-luminance emission (near-zero diffuse + specular albedo, bright smooth luminance).
    if diffuse_albedo is not None or specular_albedo is not None:
        total_alb = np.zeros((h, w), dtype=np.float32)
        if diffuse_albedo is not None:
            total_alb += np.max(np.maximum(diffuse_albedo, np.float32(0.0)), axis=-1)
        if specular_albedo is not None:
            total_alb += np.max(np.maximum(specular_albedo, np.float32(0.0)), axis=-1)
        low_alb = np.clip((np.float32(0.04) - total_alb) / np.float32(0.04), np.float32(0.0), np.float32(1.0))
        if emit_luma_thresh > 0.0:
            t_emit = np.float32(emit_luma_thresh)
        else:
            pos = luma_smooth[luma_smooth > 1e-4]
            med = float(np.median(pos)) if pos.size > 0 else 0.2
            t_emit = np.float32(max(2.0, 6.0 * med))
        log_excess = np.log1p(luma_smooth) - np.log1p(t_emit)
        r_emit = np.clip(log_excess * np.float32(0.5), np.float32(0.0), np.float32(1.0)) * low_alb * s
        mask = np.maximum(mask, r_emit)

    # 4. Warped temporal luminance spike (3x3 smoothed so 1-px MC fireflies stay denoised).
    if prev_luma_smooth is not None and spike_log_thresh > 0.0:
        if motion_cycles_xy is not None:
            dx = np.nan_to_num(motion_cycles_xy[:, :, 0], nan=0.0) * np.float32(motion_scale_x)
            dy = np.nan_to_num(motion_cycles_xy[:, :, 1], nan=0.0) * np.float32(motion_scale_y)
            cols = np.arange(w, dtype=np.float32)[None, :] + dx
            rows = np.arange(h, dtype=np.float32)[:, None] + dy
            in_bounds = (cols >= 0.0) & (cols <= float(w - 1)) & (rows >= 0.0) & (rows <= float(h - 1))
            ci = np.clip(np.rint(cols).astype(np.int32), 0, w - 1)
            ri = np.clip(np.rint(rows).astype(np.int32), 0, h - 1)
            prev_w = prev_luma_smooth[ri, ci]
        else:
            in_bounds = np.ones((h, w), dtype=bool)
            prev_w = prev_luma_smooth

        bright_enough = np.maximum(luma_smooth, prev_w) > np.float32(0.25)
        log_diff = np.abs(np.log1p(luma_smooth) - np.log1p(prev_w))
        r_spike = np.clip(
            (log_diff - np.float32(spike_log_thresh)) / np.float32(max(0.5, spike_log_thresh)),
            np.float32(0.0),
            np.float32(1.0),
        )
        r_spike = np.where(in_bounds & bright_enough, r_spike * s, np.float32(0.0))
        mask = np.maximum(mask, r_spike)

    return np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32), luma_smooth


def compute_smooth_fp16_scale(
    color_rgba: np.ndarray,
    prev_scale: Optional[float],
    mode: str,
    cam_pre_exposure: Optional[float],
) -> float:
    """Compute multiplicative scale applied to linear RGB before FP16 staging."""
    if mode != "auto":
        val = float(mode)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"--pre-exposure must be 'auto' or a positive float, got {mode!r}")
        return val

    rgb = color_rgba[:, :, :3]
    finite_mask = np.isfinite(rgb)
    peak = float(np.max(np.abs(rgb[finite_mask]))) if np.any(finite_mask) else 0.0
    base = float(cam_pre_exposure) if (cam_pre_exposure is not None and cam_pre_exposure > 0.0) else 1.0

    # Drop immediately when scaled peak exceeds safe FP16 headroom to avoid clipping to inf.
    target = base
    if peak * target > FP16_SAFE_TRIGGER and peak > 0.0:
        target = min(target, FP16_TARGET_PEAK / peak)
    target = max(1e-4, min(1024.0, target))

    if prev_scale is None:
        return target
    if target < prev_scale:
        return target
    # Relax back upward smoothly so temporal history does not pump.
    return prev_scale + 0.10 * (target - prev_scale)


# ---------------------------------------------------------------------------
# Per-frame EXR loader
# ---------------------------------------------------------------------------

@dataclass
class LoadedFrame:
    path: str
    frame_number: int
    width: int
    height: int
    color_rgba: np.ndarray
    depth_raw: Optional[np.ndarray] = None
    depth_pass_name: Optional[str] = None
    motion_bwd_xy: Optional[np.ndarray] = None     # Cycles Y-up (pos_{t-1} - pos_t)
    motion_bwd_has_sky: bool = False
    motion_fwd_zw: Optional[np.ndarray] = None     # Cycles Y-up Vector.zw (pos_t - pos_{t+1})
    vector_raw: Optional[np.ndarray] = None        # Optional 4-ch Vector for --copy-vector-pass
    diffuse_albedo: Optional[np.ndarray] = None
    specular_albedo: Optional[np.ndarray] = None
    normal_raw: Optional[np.ndarray] = None
    normal_is_cycles_cam: bool = False
    world_normal_raw: Optional[np.ndarray] = None  # Kept for accurate volume zero-normal check
    roughness: Optional[np.ndarray] = None
    specular_hit_dist: Optional[np.ndarray] = None
    reactive_explicit: Optional[np.ndarray] = None
    denoise_strength: Optional[np.ndarray] = None
    passes_found: Dict[str, str] = field(default_factory=dict)


def load_exr_frame(
    path: str,
    frame_number: int,
    color_pass_override: Optional[str],
    prefer_combined: bool,
    view_layer: Optional[str],
    vector_path: Optional[str],
    normal_pass_pref: str,
    depth_pass_pref: str,
    motion_pass_pref: str,
    roughness_mode: str,
    cam_follow_reflections: Optional[bool],
    keep_vector_for_copy: bool,
    depth_source: str = "vector",
) -> LoadedFrame:
    w, h, raw_ch = _read_all_exr_channels(path)
    chosen_layer, passes = _index_passes(raw_ch, preferred_layer=view_layer)

    vec_passes = passes
    if vector_path is not None:
        vw, vh, vch = _read_all_exr_channels(vector_path)
        if vw != w or vh != h:
            raise ValueError(
                f"Resolution mismatch between beauty '{path}' ({w}x{h}) "
                f"and companion vector EXR '{vector_path}' ({vw}x{vh})"
            )
        _, vec_passes = _index_passes(vch, preferred_layer=view_layer)

    found: Dict[str, str] = {}
    if chosen_layer:
        found["view_layer"] = chosen_layer

    # 1. Color pass (default prefers raw 'Noisy Image' for ray reconstruction!).
    if color_pass_override:
        color_cands: Tuple[str, ...] = (color_pass_override,)
    elif prefer_combined:
        color_cands = ("Combined", "Image", "__flat__", "Beauty", "RGBA", "Noisy Image")
    else:
        color_cands = ("Noisy Image", "Combined", "Image", "__flat__", "Beauty", "RGBA")

    cname, color = _pick_pass(
        passes,
        color_cands,
        (("R", "G", "B", "A"), ("RED", "GREEN", "BLUE", "ALPHA")),
        fill_missing_last=1.0,
    )
    if color is None:
        raise KeyError(
            f"Could not find color pass (tried {color_cands}) in '{path}'. "
            f"Available passes: {sorted(passes.keys())}"
        )
    found["color"] = cname or ""

    # 2. Motion vectors (prefer Cycles 5.4 'Denoising Backward Motion' which tracks sky too!).
    def _pick_vec(cands: Sequence[str], csets: Sequence[Tuple[str, ...]]) -> Tuple[Optional[str], Optional[np.ndarray], bool]:
        nm, arr = _pick_pass(vec_passes, cands, csets)
        if arr is not None:
            return nm, arr, (vec_passes is not passes)
        if vec_passes is not passes:
            nm, arr = _pick_pass(passes, cands, csets)
            if arr is not None:
                return nm, arr, False
        return None, None, False

    bm_name, bm_arr, bm_ext = _pick_vec(("Denoising Backward Motion",), (("X", "Y", "Z"), ("R", "G", "B")))
    v_name, v_arr, v_ext = _pick_vec(("Vector", "Motion", "Velocity"), (("X", "Y", "Z", "W"), ("R", "G", "B", "A")))

    motion_bwd_xy: Optional[np.ndarray] = None
    motion_bwd_has_sky = False
    if motion_pass_pref == "vector" and v_arr is not None:
        motion_bwd_xy = np.ascontiguousarray(v_arr[:, :, :2], dtype=np.float32)
        found["motion"] = f"{v_name}{'@vecdir' if v_ext else ''}"
    elif motion_pass_pref == "denoising" and bm_arr is not None:
        motion_bwd_xy = np.ascontiguousarray(bm_arr[:, :, :2], dtype=np.float32)
        motion_bwd_has_sky = True
        found["motion"] = f"{bm_name}{'@vecdir' if bm_ext else ''}"
    elif bm_arr is not None:
        motion_bwd_xy = np.ascontiguousarray(bm_arr[:, :, :2], dtype=np.float32)
        motion_bwd_has_sky = True
        found["motion"] = f"{bm_name}{'@vecdir' if bm_ext else ''}"
    elif v_arr is not None:
        motion_bwd_xy = np.ascontiguousarray(v_arr[:, :, :2], dtype=np.float32)
        found["motion"] = f"{v_name}{'@vecdir' if v_ext else ''}"

    motion_fwd_zw = (
        np.ascontiguousarray(v_arr[:, :, 2:4], dtype=np.float32)
        if (v_arr is not None and v_arr.shape[-1] >= 4)
        else None
    )

    # 3. Depth pass.
    if depth_pass_pref == "denoising":
        d_cands: Tuple[str, ...] = ("Denoising Depth", "Depth", "Z")
    elif depth_pass_pref == "z":
        d_cands = ("Depth", "Z", "Denoising Depth")
    else:
        # Prefer anti-aliased camera-Z Denoising Depth when follow_reflections is known False;
        # otherwise prefer primary-hit camera-Z Depth pass first.
        if cam_follow_reflections is False:
            d_cands = ("Denoising Depth", "Depth", "Z")
        else:
            d_cands = ("Depth", "Denoising Depth", "Z")
    if depth_source == "beauty":
        d_name, depth_raw = _pick_pass(passes, d_cands, (("Z",), ("V",), ("X",), ("R",)))
        d_ext = False
        if depth_raw is None and vec_passes is not passes:
            d_name, depth_raw = _pick_pass(vec_passes, d_cands, (("Z",), ("V",), ("X",), ("R",)))
            d_ext = depth_raw is not None
    else:
        d_name, depth_raw, d_ext = _pick_vec(d_cands, (("Z",), ("V",), ("X",), ("R",)))
    if depth_raw is not None:
        found["depth"] = f"{d_name}{'@vecdir' if d_ext else ''}"

    # 4. Diffuse & Specular Albedo passes.
    da_name, diff_alb = _pick_pass(
        passes,
        ("Denoising Albedo", "DiffCol", "Diffuse Color", "Diffuse Albedo", "Albedo"),
        (("R", "G", "B"), ("X", "Y", "Z")),
    )
    if diff_alb is None and vec_passes is not passes:
        da_name, diff_alb = _pick_pass(
            vec_passes,
            ("Denoising Albedo", "DiffCol", "Diffuse Color", "Diffuse Albedo", "Albedo"),
            (("R", "G", "B"), ("X", "Y", "Z")),
        )
    if diff_alb is not None:
        found["diffuse_albedo"] = da_name or ""

    sa_name, spec_alb = _pick_pass(
        passes,
        ("Denoising Specular Albedo", "GlossCol", "Glossy Color", "Specular Albedo"),
        (("R", "G", "B"), ("X", "Y", "Z")),
    )
    if spec_alb is None and vec_passes is not passes:
        sa_name, spec_alb = _pick_pass(
            vec_passes,
            ("Denoising Specular Albedo", "GlossCol", "Glossy Color", "Specular Albedo"),
            (("R", "G", "B"), ("X", "Y", "Z")),
        )
    if spec_alb is not None:
        found["specular_albedo"] = sa_name or ""

    # 5. Normal pass (world-space 'Normal' preferred per Apple WWDC25 211).
    wn_name, world_norm = _pick_pass(passes, ("Normal", "World Normal"), (("X", "Y", "Z"), ("R", "G", "B")))
    dn_name, den_norm = _pick_pass(passes, ("Denoising Normal",), (("X", "Y", "Z"), ("R", "G", "B")))
    normal_raw: Optional[np.ndarray] = None
    normal_is_cycles_cam = False
    if normal_pass_pref == "world" and world_norm is not None:
        normal_raw, normal_is_cycles_cam = world_norm, False
        found["normal"] = f"{wn_name} (world)"
    elif normal_pass_pref == "denoising" and den_norm is not None:
        normal_raw, normal_is_cycles_cam = den_norm, True
        found["normal"] = f"{dn_name} (cycles_cam)"
    elif world_norm is not None:
        normal_raw, normal_is_cycles_cam = world_norm, False
        found["normal"] = f"{wn_name} (world)"
    elif den_norm is not None:
        normal_raw, normal_is_cycles_cam = den_norm, True
        found["normal"] = f"{dn_name} (cycles_cam)"

    # 6. Roughness pass (Cycles Denoising Roughness stores perceptual sqrt(alpha) in [0, 1]).
    r_name, rough = _pick_pass(
        passes,
        ("Denoising Roughness", "Roughness"),
        (("X",), ("V",), ("R",), ("Y",)),
    )
    if rough is not None:
        rough = np.clip(np.nan_to_num(rough, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if roughness_mode == "alpha":
            rough = np.ascontiguousarray(rough * rough, dtype=np.float32)
        found["roughness"] = f"{r_name} ({roughness_mode})"

    # 7. Optional Specular Hit Distance / Reactive Mask / Denoise Strength Mask passes.
    sh_name, spec_hit = _pick_pass(
        passes,
        ("Denoising Specular Hit Distance", "Specular Hit Distance", "Hit Distance"),
        (("X",), ("V",), ("R",), ("Z",)),
    )
    if spec_hit is not None:
        found["specular_hit_distance"] = sh_name or ""

    rm_name, react_exp = _pick_pass(
        passes,
        ("Reactive Mask", "MetalFX Reactive"),
        (("X",), ("V",), ("R",), ("Y",)),
    )
    if react_exp is not None:
        found["reactive_mask"] = rm_name or ""

    ds_name, den_str = _pick_pass(
        passes,
        ("Denoise Strength Mask", "MetalFX Denoise Strength"),
        (("X",), ("V",), ("R",), ("Y",)),
    )
    if den_str is not None:
        found["denoise_strength_mask"] = ds_name or ""

    return LoadedFrame(
        path=path,
        frame_number=frame_number,
        width=w,
        height=h,
        color_rgba=color,
        depth_raw=depth_raw,
        depth_pass_name=d_name,
        motion_bwd_xy=motion_bwd_xy,
        motion_bwd_has_sky=motion_bwd_has_sky,
        motion_fwd_zw=motion_fwd_zw,
        vector_raw=v_arr if (keep_vector_for_copy and v_arr is not None) else None,
        diffuse_albedo=diff_alb,
        specular_albedo=spec_alb,
        normal_raw=normal_raw,
        normal_is_cycles_cam=normal_is_cycles_cam,
        world_normal_raw=world_norm,
        roughness=rough,
        specular_hit_dist=spec_hit,
        reactive_explicit=react_exp,
        denoise_strength=den_str,
        passes_found=found,
    )


def _match_vector_file(
    beauty_path: str,
    frame_number: int,
    vec_by_frame: Dict[int, str],
    vec_by_name: Dict[str, str],
) -> Optional[str]:
    base = os.path.basename(beauty_path)
    if base in vec_by_name:
        return vec_by_name[base]
    return vec_by_frame.get(frame_number)


def _parse_int_set(spec: str) -> set:
    out = set()
    if not spec.strip():
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


def _parse_output_size(spec: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", spec)
    if not m:
        raise ValueError(f"Invalid --output-size '{spec}', expected WxH (e.g. 1920x1080).")
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        raise ValueError(f"--output-size dimensions must be > 0, got {w}x{h}.")
    return w, h


def _stats_summary(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None, "sum": None}
    s = sorted(float(v) for v in vals)
    p90_idx = min(len(s) - 1, int(math.ceil(0.90 * len(s))) - 1)
    return {
        "count": len(s),
        "mean": round(statistics.fmean(s), 4),
        "median": round(statistics.median(s), 4),
        "p90": round(s[p90_idx], 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "sum": round(sum(s), 4),
    }


# ---------------------------------------------------------------------------
# Argument parser & main pipeline
# ---------------------------------------------------------------------------

def build_parser(lib_status: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="metalfx_denoise.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Hardware temporal ray-reconstruction denoiser using Apple "
            "MTLFXTemporalDenoisedScaler on Blender 5.4 multi-layer OpenEXR sequences."
        ),
        epilog=(
            f"Runtime status: python={sys.version.split()[0]} ({sys.executable})\n"
            f"                oiio={'OK' if oiio is not None else 'MISSING'} | {lib_status}\n\n"
            "Examples:\n"
            "  # 1:1 native-resolution temporal denoising with 2 reverse warm-up frames:\n"
            "  ./metalfx_denoise.py -i /tmp/seq_16spp -o /tmp/out_16_mfx \\\n"
            "      --warmup-frames 2 --preview-dir /tmp/out_16_mfx_png\n\n"
            "  # 1.5x temporal upscaling (1280x720 -> 1920x1080, extra 2.25x ray savings):\n"
            "  ./metalfx_denoise.py -i /tmp/seq_720p_16spp -o /tmp/out_1080p_mfx --scale 1.5\n\n"
            "  # Motion-blurred sequence using 1-spp companion Vector pass:\n"
            "  ./metalfx_denoise.py -i /tmp/seq_mblur --vector-dir /tmp/seq_vec1spp -o /tmp/out_mfx\n"
        ),
    )
    p.add_argument("-i", "--input", nargs="+", help="Input EXR directory, glob, frame_####.exr, or files.")
    p.add_argument("-o", "--output", help="Output directory for 32-bit float OpenEXR files.")
    p.add_argument("--cameras", default="", help="Optional cameras.json path (auto-detects <input>/cameras.json).")
    p.add_argument("--vector-dir", default="", help="Optional companion 1-spp motion-vector EXR directory.")
    p.add_argument("--lib", default=str(DEFAULT_DYLIB), help="Path to libmetalfx_denoise.dylib.")
    p.add_argument("--blender", default="", help="Optional Blender binary path hint for auto-reexec.")

    p.add_argument("--scale", type=float, default=1.0, help="Output scale factor (default: 1.0 native 1:1; up to 3.0).")
    p.add_argument("--output-size", default="", help="Explicit output resolution WxH (overrides --scale).")

    p.add_argument("--warmup-frames", type=int, default=2, help="Number of warm-up frames to prime frame 0 history (default: 2; 0 disables).")
    p.add_argument("--warmup-mode", choices=("auto", "reverse", "repeat"), default="auto",
                   help="Prime frame 0 via reverse sequence [k..1->0] (uses Vector.zw) or repeated frame 0 (default: auto).")

    p.add_argument("--color-pass", default="", help="Explicit input color pass name (default: Noisy Image -> Combined).")
    p.add_argument("--prefer-combined", action="store_true", help="Prefer Combined over Noisy Image (post-OIDN stabilization test).")
    p.add_argument("--view-layer", default="", help="Preferred EXR view layer name (default: ViewLayer/first).")
    p.add_argument("--normal-pass", choices=("auto", "world", "denoising"), default="auto",
                   help="Normal pass selection (default: auto prefers world-space Normal).")
    p.add_argument("--normal-space", choices=("world", "view"), default="world",
                   help="Normal coordinate space sent to MetalFX (default: world per WWDC25 211).")
    p.add_argument("--depth-pass", choices=("auto", "z", "denoising"), default="auto",
                   help="Depth pass selection (default: auto picks Denoising Depth when follow_reflections=false, else Depth).")
    p.add_argument("--motion-pass", choices=("auto", "denoising", "vector"), default="auto",
                   help="Motion pass selection (default: auto prefers Denoising Backward Motion for sky tracking).")
    p.add_argument("--roughness-mode", choices=("perceptual", "alpha"), default="perceptual",
                   help="Cycles Denoising Roughness is perceptual sqrt(alpha); 'alpha' squares it (default: perceptual).")

    p.add_argument("--motion-scale", type=float, default=1.0, help="Scalar multiplier on motion vectors (default: 1.0).")
    p.add_argument("--motion-flip-x", action="store_true", help="Negate motionVectorScaleX (diagnostic override).")
    p.add_argument("--motion-no-flip-y", action="store_true", help="Do not flip Y on Cycles motion vectors (diagnostic override).")

    p.add_argument("--depth-reversed", dest="depth_reversed", action="store_true", default=True,
                   help="Use Metal reversed-Z depth (1=near, 0=far/sky; MetalFX default).")
    p.add_argument("--no-depth-reversed", dest="depth_reversed", action="store_false",
                   help="Use standard Metal depth (0=near, 1=far/sky).")
    p.add_argument("--fov-y", type=float, default=39.597752,
                   help="Fallback vertical FOV in degrees when cameras.json is absent (default: 39.6 deg = 50mm FF).")
    p.add_argument("--near", type=float, default=0.1, help="Fallback near clip when cameras.json is absent (default: 0.1).")
    p.add_argument("--far", type=float, default=1000.0, help="Fallback far clip when cameras.json is absent (default: 1000.0).")

    p.add_argument("--reactive-strength", type=float, default=0.75,
                   help="Auto reactive mask strength in [0, 1] for sky/volumes/emission/spikes (default: 0.75; 0 disables).")
    p.add_argument("--emit-luma-thresh", type=float, default=0.0,
                   help="Luminance threshold for emissive reactive mask (0 = auto max(2.0, 6*median)).")
    p.add_argument("--spike-log-thresh", type=float, default=1.5,
                   help="Log1p 3x3-smoothed temporal spike threshold (default: 1.5; 0 disables spike term).")
    p.add_argument("--save-reactive-dir", default="", help="Optional directory to write 8-bit grayscale reactive mask PNGs.")

    p.add_argument("--hdr-compress", choices=("reinhard", "karis", "log", "none"), default="reinhard",
                   help="Invertible soft HDR highlight compression in exposed space before FP16 staging (default: reinhard).")
    p.add_argument("--hdr-knee", type=float, default=32.0,
                   help="Soft HDR compression knee K in exposed linear space; bounds peaks inside [0, K) (default: 32.0).")
    p.add_argument("--hdr-inv-eps", type=float, default=1e-3,
                   help="Minimum denominator (1 - y'/K) when inverting Reinhard/Karis HDR compression (default: 1e-3).")
    p.add_argument("--volume-motion-reproj", choices=("auto", "off"), default="auto",
                   help="Analytically reproject camera parallax onto zero-motion normal-less volumes (default: auto).")
    p.add_argument("--clamp-albedo", choices=("off", "on"), default="off",
                   help="Clamp diffuse/specular albedo passes to [0, 1] before MetalFX upload (default: off).")
    p.add_argument("--depth-source", choices=("beauty", "vector"), default="vector",
                   help="When --vector-dir is supplied, prefer discrete primary-hit depth from vector EXR or multi-sample beauty EXR (default: vector).")
    p.add_argument("--pre-exposure", default="auto",
                   help="Exposure / FP16 pre-exposure scale: 'auto' (normalizes physical-sky median>2 to ~0.35 under HDR compress) or positive float (default: auto).")
    p.add_argument("--pre-exposure-bias", type=float, default=1.0,
                   help="Optional extra multiplier on scaler.preExposure without rescaling output (default: 1.0).")
    p.add_argument("--auto-exposure", dest="auto_exposure", action="store_true", default=True,
                   help="Enable MetalFX autoExposureEnabled (default: enabled).")
    p.add_argument("--no-auto-exposure", dest="auto_exposure", action="store_false",
                   help="Disable autoExposureEnabled and supply a 1x1 R16Float exposureTexture.")
    p.add_argument("--exposure", type=float, default=1.0,
                   help="Exposure value for 1x1 exposureTexture when --no-auto-exposure is set (default: 1.0).")

    p.add_argument("--fp32-color", action="store_true", help="Prefer RGBA32Float color/output with RGBA16Float fallback.")
    p.add_argument("--fp32-motion", action="store_true", help="Prefer RG32Float motion with RG16Float fallback.")
    p.add_argument("--prefer-depth32", action="store_true", help="Try Depth32Float before R32Float for depth texture.")
    p.add_argument("--async-init", action="store_true", help="Set requiresSynchronousInitialization=NO (faster startup, slower first frames).")

    p.add_argument("--reset-frames", default="", help="Comma-separated frame numbers forcing shouldResetHistory=YES.")
    p.add_argument("--auto-cut-angle", type=float, default=35.0,
                   help="Auto-reset history when camera forward jumps >= deg (default: 35; 0 disables).")
    p.add_argument("--auto-cut-dist", type=float, default=50.0,
                   help="Auto-reset history when camera origin jumps >= units (default: 50; 0 disables).")

    p.add_argument("--use-scaler-alpha", action="store_true",
                   help="Keep MetalFX output alpha instead of preserving input color alpha at 1:1.")
    p.add_argument("--copy-vector-pass", action="store_true",
                   help="Copy Vector.X/Y/Z/W into output EXR (1:1 only) for anim_bench.py eval --motion-comp.")
    p.add_argument("--exr-compression", default="zip",
                   choices=("zip", "zips", "piz", "none", "rle", "pxr24"),
                   help="OpenEXR compression codec (default: zip).")
    p.add_argument("--preview-dir", default="", help="Optional directory for ACES-filmic sRGB 8-bit PNG previews.")
    p.add_argument("--preview-exposure", type=float, default=0.0, help="EV exposure offset for PNG previews (default: 0.0).")
    p.add_argument("--report-json", default="", help="Output JSON report path (default: <output>/metalfx_report.json).")

    p.add_argument("--check-lib", action="store_true",
                   help="Verify ctypes load & symbol resolution of libmetalfx_denoise.dylib and exit (0 GPU work).")
    p.add_argument("--probe", action="store_true",
                   help="Query Metal device & MetalFX support via mfx_query_device and exit (0 GPU dispatch).")
    return p


def _try_load_lib(lib_path: pathlib.Path) -> Tuple[Optional[MetalFXLibrary], str]:
    try:
        mfx = MetalFXLibrary(lib_path)
        return mfx, f"dylib=OK ({mfx.path.name}, ABI v{mfx.abi_version}, {len(mfx.REQUIRED_SYMBOLS)} symbols)"
    except Exception as exc:
        return None, f"dylib=ERROR ({exc})"


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Extract --lib early so --help verifies the exact library path with zero GPU calls.
    lib_path = DEFAULT_DYLIB
    for i, tok in enumerate(raw_argv):
        if tok == "--lib" and i + 1 < len(raw_argv):
            lib_path = pathlib.Path(raw_argv[i + 1])
            break
        if tok.startswith("--lib="):
            lib_path = pathlib.Path(tok.split("=", 1)[1])
            break

    mfx_lib, lib_status = _try_load_lib(lib_path)
    parser = build_parser(lib_status)
    args = parser.parse_args(raw_argv)

    if args.check_lib:
        if mfx_lib is None:
            print(f"error: {lib_status}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "ok": True,
                    "python": sys.executable,
                    "python_version": sys.version.split()[0],
                    "numpy": np.__version__,
                    "oiio": getattr(oiio, "VERSION_STRING", "ok") if oiio is not None else None,
                    "dylib": str(mfx_lib.path),
                    "abi_version": mfx_lib.abi_version,
                    "symbols": list(mfx_lib.REQUIRED_SYMBOLS),
                    "gpu_dispatches": 0,
                },
                indent=2,
            )
        )
        return 0

    if mfx_lib is None:
        print(f"error: {lib_status}", file=sys.stderr)
        return 1

    if args.probe:
        dev = MfxDeviceInfo()
        rc = int(mfx_lib.lib.mfx_query_device(ctypes.byref(dev)))
        if rc != 0:
            print(f"error: mfx_query_device returned {rc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "os_version": dev.os_version.decode("utf-8", errors="replace"),
                    "device_name": dev.device_name.decode("utf-8", errors="replace"),
                    "architecture": dev.architecture.decode("utf-8", errors="replace"),
                    "registry_id": hex(int(dev.registry_id)),
                    "max_buffer_gib": round(float(dev.max_buffer_length) / (1024.0 ** 3), 2),
                    "has_unified_memory": bool(dev.has_unified_memory),
                    "supports_raytracing": bool(dev.supports_raytracing),
                    "supports_denoised_scaler": bool(dev.supports_denoised_scaler),
                    "supports_metal4_fx": bool(dev.supports_metal4_fx),
                    "min_scale": float(dev.min_scale),
                    "max_scale": float(dev.max_scale),
                    "gpu_dispatches": 0,
                },
                indent=2,
            )
        )
        return 0

    if not args.input or not args.output:
        parser.error("the following arguments are required: -i/--input, -o/--output")

    if oiio is None:
        print("error: OpenImageIO is not installed in this Python interpreter.", file=sys.stderr)
        return 1

    in_files = discover_exr_files(args.input)
    if not in_files:
        print(f"error: no .exr files found in {args.input}", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(os.path.abspath(os.path.expanduser(args.output)))
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = pathlib.Path(os.path.abspath(os.path.expanduser(args.preview_dir))) if args.preview_dir else None
    reactive_dir = pathlib.Path(os.path.abspath(os.path.expanduser(args.save_reactive_dir))) if args.save_reactive_dir else None
    report_path = pathlib.Path(os.path.abspath(os.path.expanduser(args.report_json))) if args.report_json else (out_dir / "metalfx_report.json")

    # Auto-discover cameras.json if omitted.
    cam_path: Optional[pathlib.Path] = None
    cam_doc: Optional[Dict[str, Any]] = None
    if args.cameras:
        cam_path = pathlib.Path(os.path.abspath(os.path.expanduser(args.cameras)))
        if not cam_path.is_file():
            print(f"error: cameras file not found: {cam_path}", file=sys.stderr)
            return 2
        cam_doc = load_cameras_json(cam_path)
    else:
        first_parent = pathlib.Path(os.path.abspath(in_files[0])).parent
        auto_cam = first_parent / "cameras.json"
        if auto_cam.is_file():
            cam_path = auto_cam
            cam_doc = load_cameras_json(cam_path)

    # Index optional companion vector EXR files.
    vec_by_frame: Dict[int, str] = {}
    vec_by_name: Dict[str, str] = {}
    if args.vector_dir:
        vfiles = discover_exr_files([args.vector_dir])
        for idx, vf in enumerate(vfiles):
            vec_by_name[os.path.basename(vf)] = vf
            vec_by_frame[_extract_frame_number(vf, idx)] = vf

    frame_numbers = [_extract_frame_number(p, idx) for idx, p in enumerate(in_files)]
    reset_set = _parse_int_set(args.reset_frames)

    # Load first frame to inspect resolution & available optional passes.
    t_load0 = time.perf_counter()
    first_cam_meta = (cam_doc or {}).get("denoising_pass_options", {})
    first_follow = first_cam_meta.get("follow_reflections")
    first_frame = load_exr_frame(
        path=in_files[0],
        frame_number=frame_numbers[0],
        color_pass_override=args.color_pass or None,
        prefer_combined=bool(args.prefer_combined),
        view_layer=args.view_layer or None,
        vector_path=_match_vector_file(in_files[0], frame_numbers[0], vec_by_frame, vec_by_name),
        normal_pass_pref=args.normal_pass,
        depth_pass_pref=args.depth_pass,
        motion_pass_pref=args.motion_pass,
        roughness_mode=args.roughness_mode,
        cam_follow_reflections=bool(first_follow) if first_follow is not None else None,
        keep_vector_for_copy=bool(args.copy_vector_pass),
        depth_source=args.depth_source,
    )
    first_load_ms = (time.perf_counter() - t_load0) * 1000.0

    in_w, in_h = first_frame.width, first_frame.height
    if args.output_size:
        out_w, out_h = _parse_output_size(args.output_size)
    else:
        if args.scale < 1.0:
            print(f"error: --scale must be >= 1.0 (got {args.scale})", file=sys.stderr)
            return 2
        out_w = max(1, int(round(in_w * float(args.scale))))
        out_h = max(1, int(round(in_h * float(args.scale))))

    scale_x = float(out_w) / float(in_w)
    scale_y = float(out_h) / float(in_h)
    mv_scale_x = (-1.0 if args.motion_flip_x else 1.0) * float(args.motion_scale)
    mv_scale_y = (1.0 if args.motion_no_flip_y else -1.0) * float(args.motion_scale)

    # Warnings for missing optional/recommended passes (emitted once clearly).
    warnings: List[str] = []
    if cam_doc is None:
        warnings.append(
            f"No cameras.json found; using identity worldToView and fallback perspective "
            f"(fov_y={args.fov_y:.2f} deg, near={args.near}, far={args.far}). "
            "Render with export_mfx_passes_hook.py for exact per-frame camera matrices."
        )
    if first_frame.depth_raw is None:
        warnings.append("Missing Depth / Denoising Depth pass; synthesizing constant far-plane NDC depth.")
    if first_frame.motion_bwd_xy is None:
        warnings.append("Missing Denoising Backward Motion / Vector pass; synthesizing zero motion vectors.")
    elif not first_frame.motion_bwd_has_sky:
        warnings.append(
            "Using Vector.xy (no Denoising Backward Motion pass); background/sky rays have zero motion "
            "(mitigated with higher sky reactive mask weight)."
        )
    if first_frame.diffuse_albedo is None:
        warnings.append("Missing Denoising Albedo pass; synthesizing neutral gray (0.5, 0.5, 0.5).")
    if first_frame.specular_albedo is None:
        warnings.append("Missing Denoising Specular Albedo pass; synthesizing dielectric F0 (0.04, 0.04, 0.04).")
    if first_frame.normal_raw is None:
        warnings.append("Missing Normal / Denoising Normal pass; synthesizing neutral (0, 0, 1).")
    elif first_frame.normal_is_cycles_cam and args.normal_space == "world" and cam_doc is None:
        warnings.append(
            "Only camera-space 'Denoising Normal' found and no cameras.json present; "
            "normals are flipped Z into view space (enable world-space 'Normal' pass or pass --cameras)."
        )
    if first_frame.roughness is None:
        warnings.append("Missing Denoising Roughness / Roughness pass; synthesizing neutral 0.5.")
    if first_frame.specular_hit_dist is None:
        warnings.append(
            "No specular hit distance pass present (Cycles 5.4 does not emit one by default); "
            "specularHitDistanceTextureEnabled=NO."
        )

    enable_reactive = (args.reactive_strength > 0.0) or (first_frame.reactive_explicit is not None)
    enable_spec_hit = first_frame.specular_hit_dist is not None
    enable_strength = first_frame.denoise_strength is not None

    cfg = MfxConfig(
        input_width=in_w,
        input_height=in_h,
        output_width=out_w,
        output_height=out_h,
        auto_exposure=1 if args.auto_exposure else 0,
        synchronous_init=0 if args.async_init else 1,
        enable_reactive_mask=1 if enable_reactive else 0,
        enable_specular_hit_distance=1 if enable_spec_hit else 0,
        enable_denoise_strength_mask=1 if enable_strength else 0,
        prefer_fp32_color=1 if args.fp32_color else 0,
        prefer_fp32_motion=1 if args.fp32_motion else 0,
        prefer_depth32_format=1 if args.prefer_depth32 else 0,
    )
    info = MfxInfo()
    err_buf = ctypes.create_string_buffer(1024)
    ctx = mfx_lib.lib.mfx_create(ctypes.byref(cfg), ctypes.byref(info), err_buf, len(err_buf))
    if not ctx:
        print(f"error: mfx_create failed: {err_buf.value.decode('utf-8', errors='replace')}", file=sys.stderr)
        return 1

    info_dict = mfx_lib.info_to_dict(info)

    # Resolve warm-up schedule.
    warmup_n = max(0, int(args.warmup_frames))
    cameras_resolved = [
        resolve_camera_frame(
            cam_doc, fn, in_w, in_h, bool(args.depth_reversed),
            args.fov_y, args.near, args.far,
        )
        for fn in frame_numbers
    ]
    if warmup_n == 0:
        eff_warmup_mode = "none"
        warmup_indices: List[int] = []
    else:
        want_reverse = (
            args.warmup_mode == "reverse"
            or (args.warmup_mode == "auto" and len(in_files) > 1 and first_frame.motion_fwd_zw is not None)
        )
        if want_reverse and len(in_files) > 1:
            max_k = min(warmup_n, len(in_files) - 1)
            safe_k = 0
            for k in range(1, max_k + 1):
                is_cut, _ = detect_camera_cut(
                    cameras_resolved[k - 1], cameras_resolved[k],
                    args.auto_cut_angle, args.auto_cut_dist,
                )
                if is_cut or frame_numbers[k] in reset_set:
                    break
                safe_k = k
            if safe_k >= 1:
                eff_warmup_mode = "reverse"
                # Encode [safe_k, safe_k-1, ..., 1], then real frame 0 follows using motion 0 -> 1.
                warmup_indices = list(range(safe_k, 0, -1))
            else:
                eff_warmup_mode = "repeat"
                warmup_indices = [0] * warmup_n
        else:
            eff_warmup_mode = "repeat"
            warmup_indices = [0] * warmup_n

    conventions = {
        "image_origin": "top-left (OpenEXR/OpenImageIO top-down matches Metal textures)",
        "matrix_storage_json_and_abi": "4x4 row-major (transposed to simd_float4x4 columns in ObjC++)",
        "view_space": "right-handed Blender camera (+X right, +Y up, -Z forward)",
        "clip_space": "Metal NDC (x,y in [-1,1], +Y up, z in [0,1])",
        "depth_reversed": bool(args.depth_reversed),
        "depth_meaning": "1.0=near, 0.0=far/sky" if args.depth_reversed else "0.0=near, 1.0=far/sky",
        "normal_space": args.normal_space,
        "normal_encoding": "signed unit float in [-1, 1] (RGBA16Float); (0,0,0) on background",
        "motion_meaning": "top-down pixels pointing to previous encoded frame (moving +10,+10 => -10,-10)",
        "motion_vector_scale": [mv_scale_x, mv_scale_y],
        "roughness_mode": args.roughness_mode,
        "hdr_compress": args.hdr_compress,
        "hdr_knee": float(args.hdr_knee),
        "hdr_inv_eps": float(args.hdr_inv_eps),
        "volume_motion_reproj": args.volume_motion_reproj,
        "clamp_albedo": args.clamp_albedo,
        "depth_source": args.depth_source,
        "pre_exposure_mode": args.pre_exposure,
        "pre_exposure_bias": float(args.pre_exposure_bias),
        "auto_exposure": bool(args.auto_exposure),
        "reactive_strength": float(args.reactive_strength) if enable_reactive else 0.0,
        "warmup_mode": eff_warmup_mode,
        "warmup_count": len(warmup_indices),
    }

    print(
        f"[metalfx] Device: {info_dict['device_name']} ({info_dict['architecture']}) | "
        f"{in_w}x{in_h} -> {out_w}x{out_h} ({scale_x:.3f}x, {scale_y:.3f}x) | "
        f"init={info_dict['create_ms']:.1f} ms | frames={len(in_files)} | "
        f"warmup={len(warmup_indices)} ({eff_warmup_mode})",
        flush=True,
    )
    print(
        f"[metalfx] Formats: color={info_dict['textures']['color']['format']} "
        f"depth={info_dict['textures']['depth']['format']} "
        f"motion={info_dict['textures']['motion']['format']} "
        f"albedo={info_dict['textures']['diffuse_albedo']['format']} "
        f"normal={info_dict['textures']['normal']['format']} "
        f"rough={info_dict['textures']['roughness']['format']} "
        f"out={info_dict['textures']['output']['format']}"
        + (f" reactive={info_dict['textures']['reactive_mask']['format']}" if enable_reactive else "")
        + (f" specHit={info_dict['textures']['specular_hit_distance']['format']}" if enable_spec_hit else ""),
        flush=True,
    )
    print(
        f"[metalfx] Conventions: depthReversed={args.depth_reversed} "
        f"normalSpace={args.normal_space} mvScale=({mv_scale_x:+.3f}, {mv_scale_y:+.3f}) "
        f"passes={first_frame.passes_found}",
        flush=True,
    )
    for wmsg in warnings:
        print(f"[metalfx] WARN: {wmsg}", flush=True)

    # Neutral fallback buffers are only allocated if a pass is missing (C++ also guards NULL).
    out_rgba = np.empty((out_h, out_w, 4), dtype=np.float32)
    zero_motion = np.zeros((in_h, in_w, 2), dtype=np.float32)
    cos_cache: Optional[np.ndarray] = None
    cos_cache_key: Optional[Tuple[float, float, float, float]] = None

    # Cache loaded warmup frames briefly to avoid reading frames [0..k] twice.
    frame_cache: Dict[int, Tuple[LoadedFrame, float]] = {0: (first_frame, first_load_ms)}

    def _get_frame(idx: int, evict: bool) -> Tuple[LoadedFrame, float]:
        if idx in frame_cache:
            val = frame_cache.pop(idx) if evict else frame_cache[idx]
            return val
        t0 = time.perf_counter()
        cf = cameras_resolved[idx]
        lf = load_exr_frame(
            path=in_files[idx],
            frame_number=frame_numbers[idx],
            color_pass_override=args.color_pass or None,
            prefer_combined=bool(args.prefer_combined),
            view_layer=args.view_layer or None,
            vector_path=_match_vector_file(in_files[idx], frame_numbers[idx], vec_by_frame, vec_by_name),
            normal_pass_pref=args.normal_pass,
            depth_pass_pref=args.depth_pass,
            motion_pass_pref=args.motion_pass,
            roughness_mode=args.roughness_mode,
            cam_follow_reflections=cf.follow_reflections,
            keep_vector_for_copy=bool(args.copy_vector_pass),
            depth_source=args.depth_source,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        if not evict:
            frame_cache[idx] = (lf, ms)
        return lf, ms

    seq_exp_scale = compute_sequence_exposure_scale(
        first_frame.color_rgba,
        args.pre_exposure,
        cameras_resolved[0].pre_exposure,
    )
    conventions["sequence_exposure_scale"] = round(float(seq_exp_scale), 8)
    hdr_mode = str(args.hdr_compress)
    hdr_knee = float(args.hdr_knee)
    hdr_inv_eps = float(args.hdr_inv_eps)
    if hdr_mode != "none" and (not math.isfinite(hdr_knee) or hdr_knee <= 0.0):
        print(f"error: --hdr-knee must be > 0 (got {hdr_knee})", file=sys.stderr)
        return 2

    def _run_one(
        lf: LoadedFrame,
        cam: CameraFrame,
        prev_encoded_cam: Optional[CameraFrame],
        motion_mode: str,  # "bwd", "rev_to_next", "zero"
        reset: bool,
        prev_luma_smooth: Optional[np.ndarray],
        prev_fp16_scale: Optional[float],
    ) -> Tuple[Dict[str, Any], np.ndarray, float, Optional[np.ndarray]]:
        nonlocal cos_cache, cos_cache_key
        t_prep0 = time.perf_counter()

        # Depth -> Metal NDC [0, 1].
        is_ray_len = False
        if lf.depth_raw is not None:
            is_ray_len = (
                lf.depth_pass_name is not None
                and lf.depth_pass_name.strip().lower() == "denoising depth"
                and (cam.follow_reflections is True)
            )
            if is_ray_len and cam.camera_type == "PERSP":
                key = (
                    float(cam.view_to_clip[0, 0]),
                    float(cam.view_to_clip[1, 1]),
                    float(cam.view_to_clip[0, 2]),
                    float(cam.view_to_clip[1, 2]),
                )
                if cos_cache is None or cos_cache_key != key:
                    cos_cache = compute_ray_cos_theta(in_w, in_h, cam.view_to_clip)
                    cos_cache_key = key
            depth_ndc, sky_mask = linear_depth_to_ndc(
                lf.depth_raw, cam, bool(args.depth_reversed), is_ray_len, cos_cache
            )
        else:
            depth_ndc = None
            sky_mask = np.zeros((in_h, in_w), dtype=bool)

        # Normals -> signed unit float32 in target_space.
        if lf.normal_raw is not None:
            norm_xyz, zero_norm_mask = prepare_normals(
                lf.normal_raw, lf.normal_is_cycles_cam, args.normal_space, cam.world_to_view
            )
        else:
            norm_xyz = None
            zero_norm_mask = np.zeros((in_h, in_w), dtype=bool)

        # Prefer world-space Normal magnitude for volume detection (Cycles Denoising Normal writes (0,0,-1)).
        if lf.world_normal_raw is not None:
            wn_mag = np.linalg.norm(
                np.nan_to_num(lf.world_normal_raw, nan=0.0, posinf=0.0, neginf=0.0), axis=-1
            )
            vol_zero_norm = wn_mag < 0.05
        else:
            vol_zero_norm = zero_norm_mask

        # Motion selection (all represented in Cycles Y-up pixel coords; mv_scale flips Y).
        if motion_mode == "zero":
            motion_xy: Optional[np.ndarray] = zero_motion
            has_sky_mv = True
        elif motion_mode == "rev_to_next":
            if lf.motion_fwd_zw is not None:
                # Vector.zw = pos_t - pos_{t+1} => -(zw) = pos_{t+1} - pos_t in Cycles Y-up.
                motion_xy = np.ascontiguousarray(-lf.motion_fwd_zw, dtype=np.float32)
                has_sky_mv = False
            elif lf.motion_bwd_xy is not None:
                motion_xy = np.ascontiguousarray(-lf.motion_bwd_xy, dtype=np.float32)
                has_sky_mv = lf.motion_bwd_has_sky
            else:
                motion_xy = zero_motion
                has_sky_mv = False
        else:
            motion_xy = lf.motion_bwd_xy
            has_sky_mv = lf.motion_bwd_has_sky

        # Optional analytical camera reprojection for zero-motion normal-less static volumes (clouds/fog).
        vol_reproj_mask: Optional[np.ndarray] = None
        if (
            args.volume_motion_reproj == "auto"
            and (not reset)
            and motion_mode != "zero"
            and prev_encoded_cam is not None
        ):
            motion_xy, vol_reproj_mask = reproject_zero_motion_volumes(
                motion_cycles_xy=motion_xy,
                depth_raw=lf.depth_raw,
                sky_mask=sky_mask,
                vol_zero_norm=vol_zero_norm,
                curr_cam=cam,
                prev_cam=prev_encoded_cam,
                is_ray_length=is_ray_len,
                cos_theta_cache=cos_cache,
            )

        # Exposure scaling + optional invertible soft HDR highlight compression.
        hdr_comp_px = 0
        hdr_inv_clamp_px = 0
        if hdr_mode != "none":
            exp_scale = float(seq_exp_scale)
            raw_rgb = lf.color_rgba[:, :, :3]
            safe_rgb = np.where(np.isfinite(raw_rgb), np.maximum(raw_rgb, np.float32(0.0)), np.float32(0.0))
            exposed_rgb = safe_rgb * np.float32(exp_scale)
            comp_rgb, hdr_comp_px = hdr_compress_forward(exposed_rgb, hdr_mode, hdr_knee)
            color_in = np.empty_like(lf.color_rgba, dtype=np.float32)
            color_in[:, :, :3] = comp_rgb
            color_in[:, :, 3] = np.nan_to_num(lf.color_rgba[:, :, 3], nan=1.0, posinf=1.0, neginf=0.0)
            # Color is already in exposed, softly-compressed [0, K) space: pass scale=1.0 and
            # preExposure=1.0 so MTLFXTemporalDenoisedScaler does NOT divide by preExposure and
            # re-overflow FP16 on bright physical-sky sun glints.
            mfx_in_scale = 1.0
            scaler_pre_exp = max(1e-4, float(args.pre_exposure_bias))
            fp16_scale = exp_scale
        else:
            fp16_scale = compute_smooth_fp16_scale(
                lf.color_rgba,
                None if reset else prev_fp16_scale,
                args.pre_exposure,
                cam.pre_exposure,
            )
            mfx_in_scale = float(fp16_scale)
            scaler_pre_exp = fp16_scale * max(1e-4, float(args.pre_exposure_bias))
            color_in = lf.color_rgba

        # Reactive mask (evaluated on exposed/compressed color so luminance thresholds stay calibrated).
        react_arr: Optional[np.ndarray] = None
        if enable_reactive:
            auto_react, curr_luma_smooth = compute_auto_reactive_mask(
                color_rgba=color_in,
                sky_mask=sky_mask,
                zero_normal_mask=vol_zero_norm,
                diffuse_albedo=lf.diffuse_albedo,
                specular_albedo=lf.specular_albedo,
                has_sky_motion=has_sky_mv,
                prev_luma_smooth=None if reset else prev_luma_smooth,
                motion_cycles_xy=motion_xy,
                motion_scale_x=mv_scale_x,
                motion_scale_y=mv_scale_y,
                strength=float(args.reactive_strength),
                emit_luma_thresh=float(args.emit_luma_thresh),
                spike_log_thresh=float(args.spike_log_thresh),
                depth_raw=lf.depth_raw,
                vol_reproj_mask=vol_reproj_mask,
            )
            if lf.reactive_explicit is not None:
                exp_r = np.clip(np.nan_to_num(lf.reactive_explicit, nan=0.0), 0.0, 1.0)
                react_arr = np.ascontiguousarray(np.maximum(auto_react, exp_r), dtype=np.float32)
            else:
                react_arr = auto_react
        else:
            rgb = np.maximum(np.nan_to_num(color_in[:, :, :3], nan=0.0, posinf=FP16_MAX, neginf=0.0), 0.0)
            curr_luma_smooth = _box_blur_3x3(
                0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
            )

        diff_alb_in = lf.diffuse_albedo
        spec_alb_in = lf.specular_albedo
        if args.clamp_albedo == "on":
            if diff_alb_in is not None:
                diff_alb_in = np.ascontiguousarray(
                    np.clip(np.nan_to_num(diff_alb_in, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0),
                    dtype=np.float32,
                )
            if spec_alb_in is not None:
                spec_alb_in = np.ascontiguousarray(
                    np.clip(np.nan_to_num(spec_alb_in, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0),
                    dtype=np.float32,
                )

        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        fi = MfxFrameInput(
            color_rgba=_f32_ptr(color_in),
            depth_r=_f32_ptr(depth_ndc),
            motion_rg=_f32_ptr(motion_xy),
            diffuse_albedo_rgb=_f32_ptr(diff_alb_in),
            specular_albedo_rgb=_f32_ptr(spec_alb_in),
            normal_xyz=_f32_ptr(norm_xyz),
            roughness_r=_f32_ptr(lf.roughness),
            specular_hit_dist_r=_f32_ptr(lf.specular_hit_dist),
            reactive_mask_r=_f32_ptr(react_arr),
            denoise_strength_r=_f32_ptr(lf.denoise_strength),
            world_to_view_row_major=_f32_ptr(cam.world_to_view),
            view_to_clip_row_major=_f32_ptr(cam.view_to_clip),
            jitter_offset_x=float(cam.jitter_x),
            jitter_offset_y=float(cam.jitter_y),
            motion_vector_scale_x=mv_scale_x,
            motion_vector_scale_y=mv_scale_y,
            input_color_scale=float(mfx_in_scale),
            pre_exposure=float(scaler_pre_exp),
            exposure_value=float(args.exposure),
            depth_reversed=1 if args.depth_reversed else 0,
            reset=1 if reset else 0,
        )
        fo = MfxFrameOutput(output_rgba=_f32_ptr(out_rgba))
        rc = int(mfx_lib.lib.mfx_process_frame(ctx, ctypes.byref(fi), ctypes.byref(fo), err_buf, len(err_buf)))
        if rc != 0:
            raise RuntimeError(
                f"mfx_process_frame failed on frame {lf.frame_number} (rc={rc}): "
                f"{err_buf.value.decode('utf-8', errors='replace')}"
            )

        if hdr_mode != "none":
            inv_rgb, hdr_inv_clamp_px = hdr_compress_inverse(
                out_rgba[:, :, :3], hdr_mode, hdr_knee, eps=hdr_inv_eps
            )
            inv_scale = np.float32(1.0 / float(seq_exp_scale))
            unexp = inv_rgb * inv_scale
            out_rgba[:, :, :3] = np.where(
                np.isfinite(unexp), np.maximum(unexp, np.float32(0.0)), np.float32(0.0)
            )
        else:
            # Ensure non-finite outputs stay sanitized.
            pass

        rec: Dict[str, Any] = {
            "frame": int(lf.frame_number),
            "motion_mode": motion_mode,
            "reset": bool(reset),
            "input_color_scale": round(float(fp16_scale), 6),
            "mfx_input_scale": round(float(mfx_in_scale), 6),
            "pre_exposure": round(float(scaler_pre_exp), 6),
            "hdr_compress": hdr_mode,
            "hdr_knee": float(hdr_knee) if hdr_mode != "none" else 0.0,
            "hdr_compressed_pixels": int(hdr_comp_px),
            "hdr_inv_clamped_pixels": int(hdr_inv_clamp_px),
            "vol_reproj_fraction": round(float(np.mean(vol_reproj_mask)), 5) if vol_reproj_mask is not None else 0.0,
            "prep_ms": round(prep_ms, 3),
            "convert_in_ms": round(float(fo.convert_in_ms), 3),
            "upload_gpu_ms": round(float(fo.upload_gpu_ms), 3),
            "scaler_gpu_ms": round(float(fo.scaler_gpu_ms), 3),
            "readback_gpu_ms": round(float(fo.readback_gpu_ms), 3),
            "total_gpu_ms": round(float(fo.total_gpu_ms), 3),
            "convert_out_ms": round(float(fo.convert_out_ms), 3),
            "mfx_wall_ms": round(float(fo.total_wall_ms), 3),
            "non_finite_input_count": int(fo.non_finite_input_count),
            "clamped_fp16_input_count": int(fo.clamped_fp16_input_count),
            "non_finite_output_count": int(fo.non_finite_output_count),
            "sky_fraction": round(float(np.mean(sky_mask)), 5),
        }
        if react_arr is not None:
            rec["reactive_mean"] = round(float(np.mean(react_arr)), 5)
            rec["reactive_max"] = round(float(np.max(react_arr)), 5)
            rec["reactive_p99"] = round(float(np.percentile(react_arr, 99.0)), 5)
        return rec, curr_luma_smooth, fp16_scale, react_arr

    t_seq0 = time.perf_counter()
    warmup_records: List[Dict[str, Any]] = []
    frame_records: List[Dict[str, Any]] = []
    prev_luma: Optional[np.ndarray] = None
    prev_scale: Optional[float] = None
    prev_cam: Optional[CameraFrame] = None
    prev_encoded_cam: Optional[CameraFrame] = None

    try:
        # 1. Warm-up priming pass (outputs discarded so frame 0 has warm temporal history).
        for wi, fidx in enumerate(warmup_indices):
            lf, lms = _get_frame(fidx, evict=False)
            cam = cameras_resolved[fidx]
            if wi == 0:
                mmode = "zero"
                do_reset = True
            elif eff_warmup_mode == "reverse":
                mmode = "rev_to_next"
                do_reset = False
            else:
                mmode = "zero"
                do_reset = False
            wrec, prev_luma, prev_scale, _ = _run_one(
                lf, cam, None if do_reset else prev_encoded_cam, mmode, do_reset, prev_luma, prev_scale
            )
            prev_encoded_cam = cam
            wrec["warmup_step"] = wi
            wrec["load_ms"] = round(lms, 3)
            warmup_records.append(wrec)
            print(
                f"  [warmup {wi + 1}/{len(warmup_indices)}] frame={lf.frame_number:04d} "
                f"mode={mmode} reset={int(do_reset)} scaler_gpu={wrec['scaler_gpu_ms']:.2f} ms",
                flush=True,
            )

        # 2. Main sequential frame pass.
        for idx, in_path in enumerate(in_files):
            lf, lms = _get_frame(idx, evict=True)
            cam = cameras_resolved[idx]
            if idx == 0 and warmup_indices:
                do_reset = False
                cut_reason = ""
                mmode = "rev_to_next" if eff_warmup_mode == "reverse" else "zero"
            elif idx == 0:
                do_reset = True
                cut_reason = "first_frame"
                mmode = "zero"
            else:
                manual = lf.frame_number in reset_set
                auto_cut, reason = detect_camera_cut(
                    prev_cam, cam, args.auto_cut_angle, args.auto_cut_dist
                )
                do_reset = manual or auto_cut
                cut_reason = "manual_reset" if manual else reason
                mmode = "zero" if do_reset else "bwd"

            frec, prev_luma, prev_scale, react_arr = _run_one(
                lf, cam, None if do_reset else prev_encoded_cam, mmode, do_reset, prev_luma, prev_scale
            )
            prev_cam = cam
            prev_encoded_cam = cam

            # Preserve input alpha at 1:1 unless --use-scaler-alpha is requested.
            write_buf = out_rgba
            if (not args.use_scaler_alpha) and (out_w == in_w and out_h == in_h):
                write_buf[:, :, 3] = np.nan_to_num(lf.color_rgba[:, :, 3], nan=1.0, posinf=1.0, neginf=0.0)

            extra_ch: Optional[Dict[str, np.ndarray]] = None
            if args.copy_vector_pass and lf.vector_raw is not None and out_w == in_w and out_h == in_h:
                extra_ch = {
                    f"Vector.{c}": lf.vector_raw[:, :, ci]
                    for ci, c in enumerate(("X", "Y", "Z", "W")[: lf.vector_raw.shape[-1]])
                }

            t_save0 = time.perf_counter()
            out_exr = out_dir / os.path.basename(in_path)
            save_exr(str(out_exr), write_buf, compression=args.exr_compression, extra_channels=extra_ch)
            if preview_dir is not None:
                png_path = preview_dir / (pathlib.Path(in_path).stem + ".png")
                save_preview_png(str(png_path), write_buf, exposure_ev=float(args.preview_exposure))
            if reactive_dir is not None and react_arr is not None:
                rm_path = reactive_dir / (pathlib.Path(in_path).stem + "_reactive.png")
                save_gray_png(str(rm_path), react_arr)
            save_ms = (time.perf_counter() - t_save0) * 1000.0

            frec["input_path"] = os.path.abspath(in_path)
            frec["output_path"] = str(out_exr)
            frec["load_ms"] = round(lms, 3)
            frec["save_ms"] = round(save_ms, 3)
            if cut_reason:
                frec["reset_reason"] = cut_reason
            frame_records.append(frec)

            extra_tag = f" ({cut_reason})" if cut_reason else ""
            print(
                f"  [{idx + 1:3d}/{len(in_files):3d}] frame={lf.frame_number:04d} "
                f"scaler_gpu={frec['scaler_gpu_ms']:6.2f} ms  "
                f"total_gpu={frec['total_gpu_ms']:6.2f} ms  "
                f"preExp={frec['pre_exposure']:.4g}  "
                f"reset={int(do_reset)}{extra_tag}",
                flush=True,
            )
    finally:
        mfx_lib.lib.mfx_destroy(ctx)

    seq_wall_ms = (time.perf_counter() - t_seq0) * 1000.0
    scaler_vals = [r["scaler_gpu_ms"] for r in frame_records]
    total_gpu_vals = [r["total_gpu_ms"] for r in frame_records]
    summary = {
        "frame_count": len(frame_records),
        "warmup_count": len(warmup_records),
        "warmup_scaler_gpu_ms_sum": round(sum(r["scaler_gpu_ms"] for r in warmup_records), 4),
        "scaler_gpu_ms": _stats_summary(scaler_vals),
        "total_gpu_ms": _stats_summary(total_gpu_vals),
        "load_ms": _stats_summary([r["load_ms"] for r in frame_records]),
        "prep_ms": _stats_summary([r["prep_ms"] for r in frame_records]),
        "save_ms": _stats_summary([r["save_ms"] for r in frame_records]),
        "sequence_wall_ms": round(seq_wall_ms, 3),
        "scaler_fps": round(1000.0 / statistics.fmean(scaler_vals), 2) if scaler_vals and statistics.fmean(scaler_vals) > 0 else None,
        "non_finite_input_total": sum(r["non_finite_input_count"] for r in frame_records),
        "clamped_fp16_input_total": sum(r["clamped_fp16_input_count"] for r in frame_records),
        "non_finite_output_total": sum(r["non_finite_output_count"] for r in frame_records),
    }

    report = {
        "tool": "metalfx_denoise.py",
        "abi_version": mfx_lib.abi_version,
        "dylib": str(mfx_lib.path),
        "input_spec": list(args.input),
        "output_dir": str(out_dir),
        "cameras_json": str(cam_path) if cam_path else None,
        "vector_dir": os.path.abspath(args.vector_dir) if args.vector_dir else None,
        "scaler": info_dict,
        "passes_found": first_frame.passes_found,
        "conventions": conventions,
        "warnings": warnings,
        "summary": summary,
        "warmup_frames": warmup_records,
        "frames": frame_records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    mean_sc = summary["scaler_gpu_ms"]["mean"]
    med_sc = summary["scaler_gpu_ms"]["median"]
    fps_str = f"{summary['scaler_fps']:.1f} fps" if summary["scaler_fps"] is not None else "n/a"
    print(
        f"[metalfx] Done: {len(frame_records)} frames -> {out_dir} | "
        f"scaler_gpu mean={mean_sc:.2f} ms median={med_sc:.2f} ms ({fps_str}) | "
        f"wall={seq_wall_ms / 1000.0:.2f}s | report={report_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
