#!/usr/bin/env python3
"""
Persistent headless Blender Cycles render daemon.

Keeps `.blend` data, depsgraph/evaluated geometry, decoded textures, NanoVDB
grids, MetalRT BLAS/TLAS acceleration structures, compiled Metal PSOs, the GPU
state pool, and OIDN's MPSGraph denoiser warm in unified memory across renders
while streaming live per-sample progress over a Unix domain socket.

Launch inside headless Blender:
  Blender --background --factory-startup --python blender_daemon.py -- \\
      --socket /tmp/blender-daemon.sock [--blend scene.blend] \\
      [--device METAL|METAL+CPU|CPU] [--warm-up] [--no-exec] [--stdout-events]

Protocol:
  Newline-delimited JSON over AF_UNIX SOCK_STREAM (socket mode 0600).
  Request : {"method": "<cmd>", "params": {...}, "id": <optional>}
            ("cmd" is accepted as an alias for "method"; optional "jsonrpc":"2.0")
  Events  : {"event": "progress", "elapsed_s": 1.23, "stats": "...", ...}
            {"event": "render.init"|"render.pre"|"render.post"|"render.complete"|"render.cancel", ...}
  Response: {"ok": true, ...} or {"ok": false, "error": "...", "traceback": "..."}

"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import io
import json
import math
import os
import pathlib
import re
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import bpy  # type: ignore
except ImportError as _bpy_err:
    bpy = None  # type: ignore
    _BPY_IMPORT_ERROR = _bpy_err
else:
    _BPY_IMPORT_ERROR = None

try:
    from mathutils import Euler, Vector  # type: ignore
except ImportError:
    Euler = None  # type: ignore
    Vector = None  # type: ignore


DEFAULT_SOCKET = "/tmp/blender-daemon.sock"
DEFAULT_DEVICE = "METAL"
DEFAULT_PROGRESS_INTERVAL = 0.5
MAX_REQUEST_BYTES = 16 * 1024 * 1024
VALID_DEVICES = ("METAL", "METAL+CPU", "CPU")
VALID_FORMATS = ("PNG", "OPEN_EXR", "JPEG", "WEBP")
VALID_METALRT = ("AUTO", "ON", "OFF")

# Cycles / Blender background render_stats parsers
_SAMPLE_FRAC_RE = re.compile(r"\bSample\s+(\d+)\s*/\s*(\d+)\b")
_SAMPLE_SINGLE_RE = re.compile(r"\bSample\s+(\d+)\b")
_REMAINING_RE = re.compile(r"\bRemaining:([0-9:.]+)")
_TIME_RE = re.compile(r"\bTime:([0-9:.]+)")
_MEM_RE = re.compile(r"\bMem:([0-9,]+(?:\.[0-9]+)?)\s*([KMGTP]?i?B|[KMGT])\b")
_PEAK_RE = re.compile(r"\bPeak[: ]\s*([0-9,]+(?:\.[0-9]+)?)\s*([KMGTP]?i?B|[KMGT])\b")
_INSTANT_PHASE_RE = re.compile(
    r"(Denoising|Finished|Loading render kernels|Compiling render kernels)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers: JSON sanitization, memory stats, stats line parsing
# ---------------------------------------------------------------------------

def sanitize_json(obj: Any, fallback_repr: bool = False) -> Any:
    """Recursively convert values into strict RFC 8259 JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, pathlib.Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v, fallback_repr=fallback_repr) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v, fallback_repr=fallback_repr) for v in obj]
    if isinstance(obj, set):
        return [sanitize_json(v, fallback_repr=fallback_repr) for v in sorted(obj, key=repr)]
    # Handle mathutils Vector / Euler / Color / Matrix cleanly when available
    if Vector is not None and isinstance(obj, Vector):
        return [sanitize_json(float(x)) for x in obj]
    if Euler is not None and isinstance(obj, Euler):
        return [sanitize_json(float(x)) for x in obj]
    if fallback_repr:
        return repr(obj)
    return obj


def encode_ndjson(payload: Dict[str, Any], fallback_repr: bool = False) -> bytes:
    """Serialize a dict as a single UTF-8 JSON line terminated by LF."""
    safe = sanitize_json(payload, fallback_repr=fallback_repr)
    return (json.dumps(safe, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _parse_size_to_mb(val_str: str, unit: str) -> float:
    val = float(val_str.replace(",", ""))
    u = unit.strip().upper()
    if u in ("B", "BYTES"):
        return val / (1024.0 * 1024.0)
    if u in ("K", "KB", "KIB"):
        return val / 1024.0
    if u in ("M", "MB", "MIB"):
        return val
    if u in ("G", "GB", "GIB"):
        return val * 1024.0
    if u in ("T", "TB", "TIB"):
        return val * 1024.0 * 1024.0
    return val


def _parse_hms_to_seconds(text: str) -> Optional[float]:
    parts = text.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 1:
            return float(parts[0])
    except ValueError:
        return None
    return None


def parse_render_stats(stats_line: str) -> Dict[str, Any]:
    """Extract structured progress fields from a Blender/Cycles render_stats line."""
    parsed: Dict[str, Any] = {}
    mf = _SAMPLE_FRAC_RE.search(stats_line)
    if mf:
        parsed["sample"] = int(mf.group(1))
        parsed["total_samples"] = int(mf.group(2))
    else:
        ms = _SAMPLE_SINGLE_RE.search(stats_line)
        if ms:
            parsed["sample"] = int(ms.group(1))

    mr = _REMAINING_RE.search(stats_line)
    if mr:
        parsed["remaining"] = mr.group(1)
        rem_s = _parse_hms_to_seconds(mr.group(1))
        if rem_s is not None:
            parsed["remaining_s"] = round(rem_s, 3)

    mt = _TIME_RE.search(stats_line)
    if mt:
        parsed["blender_time"] = mt.group(1)

    mm = _MEM_RE.search(stats_line)
    if mm:
        parsed["mem_mb"] = round(_parse_size_to_mb(mm.group(1), mm.group(2)), 2)

    mp = _PEAK_RE.search(stats_line)
    if mp:
        parsed["peak_mb"] = round(_parse_size_to_mb(mp.group(1), mp.group(2)), 2)

    return parsed


def get_peak_rss_mib() -> float:
    """Return process peak RSS in MiB (macOS ru_maxrss is bytes; Linux is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def get_rss_mib() -> float:
    """Return current resident set size in MiB, falling back to peak RSS."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r", encoding="ascii") as fh:
                rss_pages = int(fh.read().split()[1])
            return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        if out:
            return round(int(out) / 1024.0, 2)
    except Exception:
        pass
    return get_peak_rss_mib()


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _build_hash_str() -> str:
    bh = _safe_getattr(bpy.app, "build_hash", b"")
    if isinstance(bh, bytes):
        return bh.decode("ascii", errors="replace")
    return str(bh)


def _check_socket_path_length(sock_path: str) -> None:
    limit = 104 if sys.platform == "darwin" else 108
    raw = os.fsencode(sock_path)
    if len(raw) >= limit:
        raise ValueError(
            f"Unix socket path too long ({len(raw)} bytes >= {limit} limit on {sys.platform}): {sock_path}"
        )


def _prepare_unix_socket(sock_path: str) -> Tuple[socket.socket, Tuple[int, int]]:
    """Bind AF_UNIX stream socket with 0600 permissions, safely unlinking stale sockets."""
    _check_socket_path_length(sock_path)
    parent = os.path.dirname(os.path.abspath(sock_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    if os.path.lexists(sock_path):
        st = os.lstat(sock_path)
        if not stat.S_ISSOCK(st.st_mode):
            raise RuntimeError(
                f"Refusing to remove existing non-socket path: {sock_path}"
            )
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(sock_path)
        except (ConnectionRefusedError, FileNotFoundError):
            os.unlink(sock_path)
        except OSError:
            # Timeout or EAGAIN means a live process is bound and busy.
            raise RuntimeError(
                f"Another daemon appears to be listening on {sock_path}"
            )
        else:
            raise RuntimeError(
                f"Another daemon is already listening on {sock_path}"
            )
        finally:
            probe.close()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        srv.bind(sock_path)
    finally:
        os.umask(old_umask)

    os.chmod(sock_path, 0o600)
    srv.listen(8)
    srv.settimeout(0.25)
    st_bound = os.lstat(sock_path)
    return srv, (st_bound.st_dev, st_bound.st_ino)


def _unlink_owned_socket(sock_path: str, sock_id: Optional[Tuple[int, int]]) -> None:
    if not sock_path or sock_id is None:
        return
    try:
        st = os.lstat(sock_path)
        if (st.st_dev, st.st_ino) == sock_id and stat.S_ISSOCK(st.st_mode):
            os.unlink(sock_path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _enum_items(rna_obj: Any, prop_name: str) -> List[str]:
    try:
        prop = rna_obj.bl_rna.properties[prop_name]
        return [item.identifier for item in prop.enum_items]
    except Exception:
        return []


def _infer_format(out_path: str, explicit_format: Optional[str] = None) -> str:
    if explicit_format is not None:
        fmt = str(explicit_format).strip().upper()
        if fmt == "EXR":
            fmt = "OPEN_EXR"
        elif fmt == "JPG":
            fmt = "JPEG"
        if fmt not in VALID_FORMATS:
            raise ValueError(f"Unsupported format {explicit_format!r}; expected one of {VALID_FORMATS}")
        return fmt
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".exr":
        return "OPEN_EXR"
    if ext in (".jpg", ".jpeg"):
        return "JPEG"
    if ext == ".webp":
        return "WEBP"
    return "PNG"


# ---------------------------------------------------------------------------
# Blender Cycles device & image format helpers (Blender 5.4 compatible)
# ---------------------------------------------------------------------------

def configure_cycles_device(
    scene: Any,
    req_device: str,
    metalrt: Optional[str] = None,
    use_persistent_data: bool = True,
) -> List[Dict[str, Any]]:
    """
    Configure Cycles compute device and persistent data for the active scene.

    Follows Blender 5.4's refresh_devices() / get_devices_for_type('METAL')
    convention (matching bench.py), explicitly disabling every device first so
    CPU is never left checked unless METAL+CPU was requested.
    """
    req = str(req_device).strip().upper()
    if req not in VALID_DEVICES:
        raise ValueError(f"Unsupported device {req!r}; expected one of {VALID_DEVICES}")

    if "cycles" not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module="cycles")

    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = bool(use_persistent_data)

    cprefs = bpy.context.preferences.addons["cycles"].preferences
    device_report: List[Dict[str, Any]] = []

    if req == "CPU":
        scene.cycles.device = "CPU"
        cprefs.compute_device_type = "NONE"
        try:
            for d in cprefs.devices:
                d.use = (d.type == "CPU")
        except Exception:
            pass
        return [{"type": "CPU", "name": "CPU", "use": True}]

    use_cpu = req.endswith("+CPU")
    gpu_type = req.split("+")[0]  # "METAL"
    scene.cycles.device = "GPU"
    cprefs.compute_device_type = gpu_type

    # Blender 5.x prefers refresh_devices() / get_devices_for_type()
    if hasattr(cprefs, "refresh_devices"):
        cprefs.refresh_devices()
    elif hasattr(cprefs, "get_devices"):
        cprefs.get_devices()

    if hasattr(cprefs, "get_devices_for_type"):
        dev_list = list(cprefs.get_devices_for_type(gpu_type))
    else:
        dev_list = list(cprefs.devices)

    # First explicitly uncheck every device to prevent accidental hybrid CPU+GPU
    for d in cprefs.devices:
        d.use = False

    gpu_enabled = 0
    cpu_seen = False
    for d in dev_list:
        if d.type == gpu_type:
            d.use = True
            gpu_enabled += 1
        elif d.type == "CPU":
            d.use = bool(use_cpu)
            cpu_seen = True
        else:
            d.use = False
        device_report.append({"type": d.type, "name": d.name, "use": bool(d.use)})

    # If METAL+CPU was requested and get_devices_for_type didn't include CPU, check cprefs.devices
    if use_cpu and not cpu_seen:
        for d in cprefs.devices:
            if d.type == "CPU":
                d.use = True
                device_report.append({"type": d.type, "name": d.name, "use": True})

    if gpu_enabled == 0:
        raise RuntimeError(
            f"No Cycles compute devices of type {gpu_type!r} found! Devices: {device_report}"
        )

    if metalrt:
        mrt = str(metalrt).strip().upper()
        if mrt not in VALID_METALRT:
            raise ValueError(f"Unsupported metalrt {metalrt!r}; expected one of {VALID_METALRT}")
        if hasattr(cprefs, "metalrt"):
            cprefs.metalrt = mrt

    return device_report


def snapshot_image_settings(img_settings: Any) -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    for attr in (
        "media_type",
        "file_format",
        "color_mode",
        "color_depth",
        "exr_codec",
        "compression",
        "quality",
        "color_management",
        "views_format",
    ):
        if hasattr(img_settings, attr):
            snap[attr] = getattr(img_settings, attr)
    return snap


def restore_image_settings(img_settings: Any, snap: Dict[str, Any]) -> None:
    # Order matters in Blender 5.4: media_type before file_format before format-specific enums
    for attr in (
        "media_type",
        "file_format",
        "color_mode",
        "color_depth",
        "exr_codec",
        "compression",
        "quality",
        "color_management",
        "views_format",
    ):
        if attr in snap and hasattr(img_settings, attr):
            try:
                setattr(img_settings, attr, snap[attr])
            except Exception:
                pass


def apply_image_format(
    img_settings: Any,
    fmt: str,
    color_depth: Optional[str] = None,
    exr_codec: Optional[str] = None,
    compression: Optional[int] = None,
    quality: Optional[int] = None,
    follow_scene_cm: bool = True,
) -> None:
    """Configure Blender 5.4 ImageFormatSettings (including media_type='IMAGE')."""
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = "IMAGE"
    if follow_scene_cm and hasattr(img_settings, "color_management"):
        img_settings.color_management = "FOLLOW_SCENE"

    img_settings.file_format = fmt
    if fmt == "OPEN_EXR":
        img_settings.color_mode = "RGBA"
        depth = str(color_depth) if color_depth is not None else "32"
        if depth not in ("16", "32"):
            raise ValueError(f"OPEN_EXR color_depth must be '16' or '32', got {depth!r}")
        img_settings.color_depth = depth
        if hasattr(img_settings, "exr_codec"):
            img_settings.exr_codec = str(exr_codec).upper() if exr_codec else "ZIP"
    elif fmt == "PNG":
        img_settings.color_mode = "RGBA"
        depth = str(color_depth) if color_depth is not None else "8"
        if depth not in ("8", "16"):
            raise ValueError(f"PNG color_depth must be '8' or '16', got {depth!r}")
        img_settings.color_depth = depth
        if hasattr(img_settings, "compression"):
            img_settings.compression = int(15 if compression is None else compression)
    elif fmt == "JPEG":
        img_settings.color_mode = "RGB"
        if hasattr(img_settings, "quality"):
            img_settings.quality = max(0, min(100, int(90 if quality is None else quality)))
    elif fmt == "WEBP":
        img_settings.color_mode = "RGBA"
        if hasattr(img_settings, "quality"):
            img_settings.quality = max(0, min(100, int(90 if quality is None else quality)))
    else:
        raise ValueError(f"Unsupported format {fmt!r}")


def snapshot_view_settings(vs: Any) -> Dict[str, Any]:
    return {
        "view_transform": str(vs.view_transform),
        "look": str(vs.look),
        "exposure": float(vs.exposure),
        "gamma": float(vs.gamma),
    }


def apply_view_settings(vs: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    # Set view_transform before look (OCIO looks can depend on view_transform)
    if params.get("view_transform") is not None:
        vt = str(params["view_transform"])
        try:
            vs.view_transform = vt
        except TypeError as exc:
            avail = _enum_items(vs, "view_transform")
            raise ValueError(f"Invalid view_transform {vt!r}; available: {avail}") from exc
    if params.get("look") is not None:
        lk = str(params["look"])
        try:
            vs.look = lk
        except TypeError as exc:
            avail = _enum_items(vs, "look")
            raise ValueError(f"Invalid look {lk!r}; available: {avail}") from exc
    if params.get("exposure") is not None:
        vs.exposure = float(params["exposure"])
    if params.get("gamma") is not None:
        vs.gamma = float(params["gamma"])
    return snapshot_view_settings(vs)


def _apply_border(render: Any, border: Any) -> None:
    if border is False or border is None:
        render.use_border = False
        return
    if isinstance(border, (list, tuple)) and len(border) == 4:
        min_x, min_y, max_x, max_y = (float(v) for v in border)
        crop = None
    elif isinstance(border, dict):
        min_x = float(border.get("min_x", 0.0))
        min_y = float(border.get("min_y", 0.0))
        max_x = float(border.get("max_x", 1.0))
        max_y = float(border.get("max_y", 1.0))
        crop = border.get("crop")
    else:
        raise ValueError(
            "border must be false/null, [min_x, min_y, max_x, max_y], or {min_x, min_y, max_x, max_y, crop?}"
        )
    if not (0.0 <= min_x < max_x <= 1.0 and 0.0 <= min_y < max_y <= 1.0):
        raise ValueError(
            f"border coordinates must satisfy 0 <= min < max <= 1, got ({min_x}, {min_y})..({max_x}, {max_y})"
        )
    render.use_border = True
    render.border_min_x = min_x
    render.border_min_y = min_y
    render.border_max_x = max_x
    render.border_max_y = max_y
    if crop is not None:
        render.use_crop_to_border = bool(crop)


def _scene_summary(scene: Any) -> Dict[str, Any]:
    r = scene.render
    cs = scene.cycles
    vs = scene.view_settings
    cameras = [obj.name for obj in bpy.data.objects if obj.type == "CAMERA"]
    active_cam = scene.camera.name if scene.camera is not None else None
    eff_w = max(1, int(r.resolution_x * r.resolution_percentage // 100))
    eff_h = max(1, int(r.resolution_y * r.resolution_percentage // 100))
    return {
        "scene": scene.name,
        "cameras": cameras,
        "active_camera": active_cam,
        "frame": int(scene.frame_current),
        "subframe": round(float(_safe_getattr(scene, "frame_subframe", 0.0) or 0.0), 6),
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "res_x": int(r.resolution_x),
        "res_y": int(r.resolution_y),
        "res_pct": int(r.resolution_percentage),
        "effective_res": [eff_w, eff_h],
        "samples": int(_safe_getattr(cs, "samples", 0) or 0),
        "time_limit": float(_safe_getattr(cs, "time_limit", 0.0) or 0.0),
        "use_adaptive_sampling": bool(_safe_getattr(cs, "use_adaptive_sampling", False)),
        "adaptive_threshold": float(_safe_getattr(cs, "adaptive_threshold", 0.0) or 0.0),
        "use_denoising": bool(_safe_getattr(cs, "use_denoising", False)),
        "denoiser": str(_safe_getattr(cs, "denoiser", "")),
        "use_motion_blur": bool(_safe_getattr(r, "use_motion_blur", False)),
        "use_border": bool(_safe_getattr(r, "use_border", False)),
        "persistent_data": bool(_safe_getattr(r, "use_persistent_data", False)),
        "exposure": float(vs.exposure),
        "gamma": float(vs.gamma),
        "look": str(vs.look),
        "view_transform": str(vs.view_transform),
    }


def _camera_summary(cam: Any) -> Dict[str, Any]:
    mode = str(cam.rotation_mode)
    if mode == "QUATERNION":
        euler = cam.rotation_quaternion.to_euler("XYZ")
    elif mode == "AXIS_ANGLE":
        from mathutils import Matrix  # type: ignore
        aa = cam.rotation_axis_angle
        euler = Matrix.Rotation(aa[0], 3, (aa[1], aa[2], aa[3])).to_euler("XYZ")
    else:
        euler = cam.rotation_euler
    rot_rad = [round(float(euler.x), 6), round(float(euler.y), 6), round(float(euler.z), 6)]
    rot_deg = [round(math.degrees(x), 4) for x in rot_rad]
    return {
        "name": cam.name,
        "location": [round(float(c), 6) for c in cam.location],
        "rotation_euler": rot_rad,
        "rotation_euler_deg": rot_deg,
        "rotation_mode": mode,
        "lens": round(float(cam.data.lens), 4),
        "sensor_width": round(float(cam.data.sensor_width), 4),
        "clip_start": float(cam.data.clip_start),
        "clip_end": float(cam.data.clip_end),
    }


# ---------------------------------------------------------------------------
# Per-render progress tracker (thread-safe for compositor worker threads)
# ---------------------------------------------------------------------------

class _RenderTracker:
    def __init__(
        self,
        emit_fn: Callable[[Dict[str, Any]], None],
        req_id: Any,
        tag: Optional[str],
        interval_s: float,
        is_warm: bool = False,
    ) -> None:
        self.emit_fn = emit_fn
        self.req_id = req_id
        self.tag = tag
        self.interval_s = max(0.0, float(interval_s))
        self.is_warm = is_warm
        self.t_start = time.perf_counter()
        self.last_emit_t = 0.0
        self.last_stats = ""
        self.to_first_sample_s: Optional[float] = None
        self.peak_cycles_mb: Optional[float] = None
        self.last_sample: Optional[int] = None
        self.cancelled = False
        self._lock = threading.Lock()

    def _base_event(self, event_name: str, now: float) -> Dict[str, Any]:
        ev: Dict[str, Any] = {
            "event": event_name,
            "elapsed_s": round(now - self.t_start, 4),
        }
        if self.req_id is not None:
            ev["id"] = self.req_id
        if self.tag is not None:
            ev["tag"] = self.tag
        if self.is_warm:
            ev["warm"] = True
        return ev

    def on_lifecycle(self, name: str) -> None:
        now = time.perf_counter()
        with self._lock:
            if name == "render.cancel":
                self.cancelled = True
            ev = self._base_event(name, now)
            self.emit_fn(ev)

    def on_stats(self, raw_stats: str) -> None:
        if not isinstance(raw_stats, str):
            return
        line = raw_stats.strip()
        if not line:
            return
        now = time.perf_counter()
        parsed = parse_render_stats(line)
        with self._lock:
            if "peak_mb" in parsed:
                pm = parsed["peak_mb"]
                if self.peak_cycles_mb is None or pm > self.peak_cycles_mb:
                    self.peak_cycles_mb = pm

            is_first_sample = False
            is_final_sample = False
            sample = parsed.get("sample")
            total = parsed.get("total_samples")
            if sample is not None and sample >= 1 and self.to_first_sample_s is None:
                self.to_first_sample_s = round(now - self.t_start, 6)
                is_first_sample = True
            if sample is not None and total is not None and sample == total and sample != self.last_sample:
                is_final_sample = True
            if sample is not None:
                self.last_sample = sample

            if line == self.last_stats and not is_first_sample and not is_final_sample:
                return

            elapsed_since_last = now - self.last_emit_t
            force = (
                self.last_emit_t == 0.0
                or is_first_sample
                or is_final_sample
                or bool(_INSTANT_PHASE_RE.search(line))
            )
            if not force and elapsed_since_last < self.interval_s:
                return

            self.last_stats = line
            self.last_emit_t = now
            ev = self._base_event("progress", now)
            ev["stats"] = line
            ev.update(parsed)
            self.emit_fn(ev)


# ---------------------------------------------------------------------------
# Persistent global tracker reference for bpy.app.handlers.persistent
# ---------------------------------------------------------------------------

_ACTIVE_TRACKER_LOCK = threading.Lock()
_ACTIVE_TRACKER: Optional[_RenderTracker] = None


def _get_tracker() -> Optional[_RenderTracker]:
    with _ACTIVE_TRACKER_LOCK:
        return _ACTIVE_TRACKER


def _set_tracker(tracker: Optional[_RenderTracker]) -> None:
    global _ACTIVE_TRACKER
    with _ACTIVE_TRACKER_LOCK:
        _ACTIVE_TRACKER = tracker


def _register_handlers() -> List[Tuple[Any, Any]]:
    """Register persistent bpy.app.handlers callbacks once (survives open_mainfile)."""
    registered: List[Tuple[Any, Any]] = []

    @bpy.app.handlers.persistent
    def _on_render_init(scene: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            tr.on_lifecycle("render.init")

    @bpy.app.handlers.persistent
    def _on_render_pre(scene: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            tr.on_lifecycle("render.pre")

    @bpy.app.handlers.persistent
    def _on_render_post(scene: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            tr.on_lifecycle("render.post")

    @bpy.app.handlers.persistent
    def _on_render_complete(scene: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            tr.on_lifecycle("render.complete")

    @bpy.app.handlers.persistent
    def _on_render_cancel(scene: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            tr.on_lifecycle("render.cancel")

    @bpy.app.handlers.persistent
    def _on_render_stats(stats_str: Any, *_extra: Any) -> None:
        tr = _get_tracker()
        if tr is not None:
            if isinstance(stats_str, str):
                tr.on_stats(stats_str)
            else:
                for item in _extra:
                    if isinstance(item, str):
                        tr.on_stats(item)
                        break

    pairs = (
        ("render_init", _on_render_init),
        ("render_pre", _on_render_pre),
        ("render_post", _on_render_post),
        ("render_complete", _on_render_complete),
        ("render_cancel", _on_render_cancel),
        ("render_stats", _on_render_stats),
    )
    for attr, fn in pairs:
        hlist = getattr(bpy.app.handlers, attr, None)
        if hlist is not None:
            hlist.append(fn)
            registered.append((attr, fn))
    return registered


def _ensure_handlers(registered: List[Tuple[Any, Any]]) -> None:
    for attr, fn in registered:
        hlist = getattr(bpy.app.handlers, attr, None)
        if hlist is not None and fn not in hlist:
            hlist.append(fn)


def _unregister_handlers(registered: List[Tuple[Any, Any]]) -> None:
    for attr, fn in registered:
        hlist = getattr(bpy.app.handlers, attr, None)
        if hlist is not None:
            while fn in hlist:
                hlist.remove(fn)


# ---------------------------------------------------------------------------
# Render daemon core
# ---------------------------------------------------------------------------

class BlenderDaemon:
    def __init__(
        self,
        socket_path: str,
        device: str = DEFAULT_DEVICE,
        metalrt: Optional[str] = None,
        allow_exec: bool = True,
        stdout_events: bool = False,
        progress_interval: float = DEFAULT_PROGRESS_INTERVAL,
        cache_dir: Optional[str] = None,
        initial_blend: Optional[str] = None,
    ) -> None:
        self.socket_path = os.path.abspath(os.path.expanduser(socket_path))
        self.device = device.strip().upper()
        self.metalrt = metalrt.strip().upper() if metalrt else None
        self.allow_exec = bool(allow_exec)
        self.stdout_events = bool(stdout_events)
        self.progress_interval = max(0.05, float(progress_interval))
        self.start_time = time.monotonic()
        self.loaded_blend: Optional[str] = None
        self.devices: List[Dict[str, Any]] = []
        self.busy = False
        self.render_count = 0
        self.warmed = False
        self.has_render_result = False
        self.cached_exr_path: Optional[str] = None
        self.cached_exr_owned = False
        self.last_render: Optional[Dict[str, Any]] = None
        self.shutdown_requested = False

        if cache_dir:
            base_cache = os.path.abspath(os.path.expanduser(cache_dir))
            os.makedirs(base_cache, exist_ok=True)
            self.temp_dir = tempfile.mkdtemp(prefix="blender-daemon-", dir=base_cache)
        else:
            self.temp_dir = tempfile.mkdtemp(prefix="blender-daemon-")

        self._server_sock: Optional[socket.socket] = None
        self._sock_id: Optional[Tuple[int, int]] = None
        self._handlers = _register_handlers()
        self._cleaned_up = False

        # Handle initial .blend (either via --blend or Blender positional argument)
        if initial_blend:
            self._open_blend(initial_blend, device=self.device, use_persistent_data=True)
        else:
            existing = bpy.data.filepath or ""
            self.loaded_blend = os.path.abspath(existing) if existing else None
            self.devices = configure_cycles_device(
                bpy.context.scene,
                self.device,
                metalrt=self.metalrt,
                use_persistent_data=True,
            )

    def _log(self, msg: str) -> None:
        print(f"[blender-daemon pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)

    def _drop_owned_cached_exr(self) -> None:
        if self.cached_exr_owned and self.cached_exr_path:
            try:
                if os.path.isfile(self.cached_exr_path):
                    os.unlink(self.cached_exr_path)
            except OSError:
                pass
        self.cached_exr_path = None
        self.cached_exr_owned = False

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        _set_tracker(None)
        try:
            _unregister_handlers(self._handlers)
        except Exception:
            pass
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        _unlink_owned_socket(self.socket_path, self._sock_id)
        self._drop_owned_cached_exr()
        if self.temp_dir and os.path.isdir(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _open_blend(
        self,
        blend: str,
        device: Optional[str] = None,
        use_persistent_data: bool = True,
    ) -> float:
        blend_path = os.path.abspath(os.path.expanduser(str(blend)))
        if not os.path.isfile(blend_path):
            raise FileNotFoundError(f".blend file not found: {blend_path}")
        target_device = (str(device).strip().upper() if device else self.device)
        if target_device not in VALID_DEVICES:
            raise ValueError(f"Unsupported device {target_device!r}; expected one of {VALID_DEVICES}")

        t0 = time.perf_counter()
        self._drop_owned_cached_exr()
        self.has_render_result = False
        self.warmed = False
        bpy.ops.wm.open_mainfile(filepath=blend_path)
        _ensure_handlers(self._handlers)
        self.device = target_device
        self.devices = configure_cycles_device(
            bpy.context.scene,
            self.device,
            metalrt=self.metalrt,
            use_persistent_data=bool(use_persistent_data),
        )
        self.loaded_blend = blend_path
        return time.perf_counter() - t0

    # ---- Command handlers ----

    def cmd_ping(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        return {
            "ok": True,
            "pid": os.getpid(),
            "blender_version": bpy.app.version_string,
            "build_hash": _build_hash_str(),
            "loaded_blend": self.loaded_blend,
            "scene": bpy.context.scene.name,
            "device": self.device,
            "uptime_s": round(time.monotonic() - self.start_time, 3),
        }

    def cmd_status(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        scene = bpy.context.scene
        summary = _scene_summary(scene)
        exr_exists = bool(self.cached_exr_path and os.path.isfile(self.cached_exr_path))
        exr_bytes = os.path.getsize(self.cached_exr_path) if exr_exists and self.cached_exr_path else None
        return {
            "ok": True,
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - self.start_time, 3),
            "blender_version": bpy.app.version_string,
            "build_hash": _build_hash_str(),
            "loaded_blend": self.loaded_blend,
            "camera": summary["active_camera"],
            **summary,
            "device": self.device,
            "devices": self.devices,
            "metalrt": self.metalrt,
            "busy": self.busy,
            "warmed": self.warmed,
            "render_count": self.render_count,
            "rss_mib": get_rss_mib(),
            "peak_rss_mib": get_peak_rss_mib(),
            "cached_exr": self.cached_exr_path if exr_exists else None,
            "cached_exr_bytes": exr_bytes,
            "has_render_result": self.has_render_result,
            "allow_exec": self.allow_exec,
            "last_render": self.last_render,
        }

    def cmd_load(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        blend = params.get("blend")
        if not blend:
            raise ValueError("load requires 'blend' path")
        device = params.get("device")
        use_pd = True if params.get("use_persistent_data") is None else bool(params["use_persistent_data"])
        load_s = self._open_blend(blend, device=device, use_persistent_data=use_pd)
        summary = _scene_summary(bpy.context.scene)
        return {
            "ok": True,
            "blend": self.loaded_blend,
            "load_s": round(load_s, 6),
            "device": self.device,
            "devices": self.devices,
            **summary,
            "rss_mib": get_rss_mib(),
            "peak_rss_mib": get_peak_rss_mib(),
        }

    def cmd_warm(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        scene = bpy.context.scene
        r = scene.render
        cs = scene.cycles

        samples = max(1, int(params.get("samples", 1)))
        res_scale = float(params.get("res_scale", 0.125))
        res_pct_override = params.get("res_pct")
        resolutions = params.get("resolutions")
        denoise = True if params.get("denoise") is None else bool(params["denoise"])
        interval_s = float(params.get("progress_interval_s", self.progress_interval))

        if res_scale <= 0.0:
            raise ValueError(f"res_scale must be > 0, got {res_scale}")

        # Build list of warm passes: (res_x, res_y, res_pct)
        orig_rx = int(r.resolution_x)
        orig_ry = int(r.resolution_y)
        orig_pct = int(r.resolution_percentage)
        orig_samples = int(cs.samples)
        orig_time_limit = float(_safe_getattr(cs, "time_limit", 0.0) or 0.0)
        orig_denoise = bool(_safe_getattr(cs, "use_denoising", False))
        orig_use_border = bool(r.use_border)
        orig_bmin_x = float(r.border_min_x)
        orig_bmin_y = float(r.border_min_y)
        orig_bmax_x = float(r.border_max_x)
        orig_bmax_y = float(r.border_max_y)
        orig_crop = bool(r.use_crop_to_border)

        warm_targets: List[Tuple[int, int, int]] = []
        if resolutions:
            if not isinstance(resolutions, list):
                raise ValueError("resolutions must be a list of [w, h] pairs or percentage ints")
            for entry in resolutions:
                if isinstance(entry, (list, tuple)) and len(entry) == 2:
                    warm_targets.append((max(1, int(entry[0])), max(1, int(entry[1])), 100))
                elif isinstance(entry, (int, float)):
                    warm_targets.append((orig_rx, orig_ry, max(1, int(round(entry)))))
                else:
                    raise ValueError(f"Invalid resolutions entry: {entry!r}")
        elif res_pct_override is not None:
            warm_targets.append((orig_rx, orig_ry, max(1, int(res_pct_override))))
        else:
            scaled_pct = max(1, int(round(orig_pct * res_scale)))
            warm_targets.append((orig_rx, orig_ry, scaled_pct))

        t0 = time.perf_counter()
        pass_results: List[Dict[str, Any]] = []
        self.busy = True
        try:
            cs.samples = samples
            if hasattr(cs, "time_limit"):
                cs.time_limit = 0.0
            if hasattr(cs, "use_denoising"):
                cs.use_denoising = denoise
            r.use_border = False

            for idx, (wx, wy, wpct) in enumerate(warm_targets):
                r.resolution_x = wx
                r.resolution_y = wy
                r.resolution_percentage = wpct
                eff = [max(1, wx * wpct // 100), max(1, wy * wpct // 100)]

                tracker = _RenderTracker(
                    emit_fn=emit,
                    req_id=req_id,
                    tag=f"warm[{idx}]" if len(warm_targets) > 1 else "warm",
                    interval_s=interval_s,
                    is_warm=True,
                )
                _set_tracker(tracker)
                tp0 = time.perf_counter()
                try:
                    bpy.ops.render.render(write_still=False)
                finally:
                    _set_tracker(None)
                tp1 = time.perf_counter()
                # Render Result now contains the throwaway warm image (keep cached EXR intact!)
                self.has_render_result = False
                pass_results.append({
                    "effective_res": eff,
                    "samples": samples,
                    "denoise": denoise,
                    "seconds": round(tp1 - tp0, 6),
                    "to_first_sample_s": tracker.to_first_sample_s,
                    "peak_cycles_mb": tracker.peak_cycles_mb,
                })
            self.warmed = True
        finally:
            r.resolution_x = orig_rx
            r.resolution_y = orig_ry
            r.resolution_percentage = orig_pct
            cs.samples = orig_samples
            if hasattr(cs, "time_limit"):
                cs.time_limit = orig_time_limit
            if hasattr(cs, "use_denoising"):
                cs.use_denoising = orig_denoise
            r.use_border = orig_use_border
            r.border_min_x = orig_bmin_x
            r.border_min_y = orig_bmin_y
            r.border_max_x = orig_bmax_x
            r.border_max_y = orig_bmax_y
            r.use_crop_to_border = orig_crop
            self.busy = False

        warm_s = time.perf_counter() - t0
        return {
            "ok": True,
            "warm_s": round(warm_s, 6),
            "passes": pass_results,
            "rss_mib": get_rss_mib(),
            "peak_rss_mib": get_peak_rss_mib(),
        }

    def cmd_set_frame(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        if "frame" not in params or params["frame"] is None:
            raise ValueError("set_frame requires 'frame'")
        frame = int(params["frame"])
        subframe = float(params.get("subframe", 0.0))
        scene = bpy.context.scene
        scene.frame_set(frame, subframe=subframe)
        return {
            "ok": True,
            "frame": int(scene.frame_current),
            "subframe": round(float(_safe_getattr(scene, "frame_subframe", 0.0) or 0.0), 6),
        }

    def cmd_set_camera(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        scene = bpy.context.scene
        name = params.get("name")
        if name is not None:
            obj = bpy.data.objects.get(str(name))
            if obj is None:
                avail = [o.name for o in bpy.data.objects if o.type == "CAMERA"]
                raise ValueError(f"Camera {name!r} not found; available: {avail}")
            if obj.type != "CAMERA":
                raise ValueError(f"Object {name!r} is type {obj.type!r}, not 'CAMERA'")
            scene.camera = obj

        cam = scene.camera
        if cam is None:
            raise ValueError("Scene has no active camera; pass 'name' to select one")

        if params.get("location") is not None:
            loc = params["location"]
            if not isinstance(loc, (list, tuple)) or len(loc) != 3:
                raise ValueError("location must be a 3-element [x, y, z] list")
            cam.location = Vector((float(loc[0]), float(loc[1]), float(loc[2])))

        if params.get("rotation_euler") is not None:
            rot = params["rotation_euler"]
            if not isinstance(rot, (list, tuple)) or len(rot) != 3:
                raise ValueError("rotation_euler must be a 3-element [rx, ry, rz] list")
            vals = [float(v) for v in rot]
            if params.get("rotation_degrees"):
                vals = [math.radians(v) for v in vals]
            mode = str(cam.rotation_mode)
            if mode == "QUATERNION":
                cam.rotation_quaternion = Euler(vals, "XYZ").to_quaternion()
            elif mode == "AXIS_ANGLE":
                q = Euler(vals, "XYZ").to_quaternion()
                axis, angle = q.to_axis_angle()
                cam.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
            else:
                cam.rotation_euler = Euler(vals, mode)

        if params.get("look_at") is not None:
            tgt = params["look_at"]
            if not isinstance(tgt, (list, tuple)) or len(tgt) != 3:
                raise ValueError("look_at must be a 3-element [x, y, z] list")
            target = Vector((float(tgt[0]), float(tgt[1]), float(tgt[2])))
            direction = target - cam.location
            if direction.length < 1e-8:
                raise ValueError("look_at target coincides with camera location")
            up_axis = str(params.get("up", "Y")).upper()
            if up_axis not in ("X", "Y", "Z"):
                raise ValueError(f"Invalid up axis {up_axis!r}; expected 'X', 'Y', or 'Z'")
            rot_quat = direction.to_track_quat("-Z", up_axis)
            mode = str(cam.rotation_mode)
            if mode == "QUATERNION":
                cam.rotation_quaternion = rot_quat
            elif mode == "AXIS_ANGLE":
                axis, angle = rot_quat.to_axis_angle()
                cam.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
            else:
                cam.rotation_euler = rot_quat.to_euler(mode)

        if params.get("lens") is not None:
            lens = float(params["lens"])
            if lens <= 0.0:
                raise ValueError(f"lens must be > 0, got {lens}")
            cam.data.lens = lens
        if params.get("sensor_width") is not None:
            cam.data.sensor_width = float(params["sensor_width"])
        if params.get("clip_start") is not None:
            cam.data.clip_start = float(params["clip_start"])
        if params.get("clip_end") is not None:
            cam.data.clip_end = float(params["clip_end"])

        cam.update_tag()
        cam.data.update_tag()
        return {"ok": True, **_camera_summary(cam)}

    def cmd_set_exposure(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        vs = bpy.context.scene.view_settings
        updated = apply_view_settings(vs, params)
        return {"ok": True, **updated}

    def cmd_set_render(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        """Update persistent render knobs that do NOT recreate the Cycles session."""
        scene = bpy.context.scene
        r = scene.render
        cs = scene.cycles

        if params.get("samples") is not None:
            n = max(1, int(params["samples"]))
            cs.samples = n
        if params.get("time_limit") is not None and hasattr(cs, "time_limit"):
            cs.time_limit = max(0.0, float(params["time_limit"]))
        if params.get("res_x") is not None:
            r.resolution_x = max(1, int(params["res_x"]))
        if params.get("res_y") is not None:
            r.resolution_y = max(1, int(params["res_y"]))
        if params.get("res_pct") is not None:
            r.resolution_percentage = max(1, int(params["res_pct"]))
        if params.get("denoise") is not None and hasattr(cs, "use_denoising"):
            cs.use_denoising = bool(params["denoise"])
        if params.get("denoiser") is not None and hasattr(cs, "denoiser"):
            dn = str(params["denoiser"])
            try:
                cs.denoiser = dn
            except TypeError as exc:
                avail = _enum_items(cs, "denoiser")
                raise ValueError(f"Invalid denoiser {dn!r}; available: {avail}") from exc
        if params.get("motion_blur") is not None:
            r.use_motion_blur = bool(params["motion_blur"])
        if params.get("adaptive_sampling") is not None and hasattr(cs, "use_adaptive_sampling"):
            cs.use_adaptive_sampling = bool(params["adaptive_sampling"])
        if params.get("adaptive_threshold") is not None and hasattr(cs, "adaptive_threshold"):
            thr = max(0.0, float(params["adaptive_threshold"]))
            cs.adaptive_threshold = thr
            if "adaptive_sampling" not in params and thr > 0.0 and hasattr(cs, "use_adaptive_sampling"):
                cs.use_adaptive_sampling = True
        if "border" in params:
            _apply_border(r, params["border"])

        eff_w = max(1, int(r.resolution_x * r.resolution_percentage // 100))
        eff_h = max(1, int(r.resolution_y * r.resolution_percentage // 100))
        return {
            "ok": True,
            "samples": int(cs.samples),
            "time_limit": float(_safe_getattr(cs, "time_limit", 0.0) or 0.0),
            "res_x": int(r.resolution_x),
            "res_y": int(r.resolution_y),
            "res_pct": int(r.resolution_percentage),
            "effective_res": [eff_w, eff_h],
            "denoise": bool(_safe_getattr(cs, "use_denoising", False)),
            "denoiser": str(_safe_getattr(cs, "denoiser", "")),
            "motion_blur": bool(r.use_motion_blur),
            "adaptive_sampling": bool(_safe_getattr(cs, "use_adaptive_sampling", False)),
            "adaptive_threshold": float(_safe_getattr(cs, "adaptive_threshold", 0.0) or 0.0),
            "use_border": bool(r.use_border),
            "border": (
                {
                    "min_x": float(r.border_min_x),
                    "min_y": float(r.border_min_y),
                    "max_x": float(r.border_max_x),
                    "max_y": float(r.border_max_y),
                    "crop": bool(r.use_crop_to_border),
                }
                if r.use_border
                else None
            ),
        }

    def cmd_render(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        scene = bpy.context.scene
        r = scene.render
        cs = scene.cycles
        vs = scene.view_settings

        raw_out = params.get("out_path") if params.get("out_path") is not None else params.get("out")
        out_path = os.path.abspath(os.path.expanduser(str(raw_out))) if raw_out else None
        raw_prev = params.get("preview_png")
        preview_png = os.path.abspath(os.path.expanduser(str(raw_prev))) if raw_prev else None
        keep_float_exr = True if params.get("keep_float_exr") is None else bool(params["keep_float_exr"])

        if out_path is None and preview_png is None and not keep_float_exr:
            raise ValueError("render requires 'out_path' (or 'preview_png' / keep_float_exr=true)")

        fmt = _infer_format(out_path, params.get("format")) if out_path else None
        color_depth = params.get("color_depth")
        exr_codec = params.get("exr_codec")
        compression = params.get("compression")
        quality = params.get("quality")
        tag = params.get("tag")
        interval_s = float(params.get("progress_interval_s", self.progress_interval))

        # Validate camera override before mutating anything
        cam_override = None
        if params.get("camera") is not None:
            cname = str(params["camera"])
            cam_override = bpy.data.objects.get(cname)
            if cam_override is None:
                avail = [o.name for o in bpy.data.objects if o.type == "CAMERA"]
                raise ValueError(f"Camera {cname!r} not found; available: {avail}")
            if cam_override.type != "CAMERA":
                raise ValueError(f"Object {cname!r} is type {cam_override.type!r}, not 'CAMERA'")
        elif scene.camera is None:
            raise ValueError("Scene has no active camera; set one with set_camera or pass 'camera'")

        # Track ONLY mutated fields so we avoid unnecessary depsgraph / inventory B tags on restore
        t_total_start = time.perf_counter()
        restore_frame: Optional[Tuple[int, float]] = None
        restore_camera: Optional[Any] = None
        restore_camera_set = False
        restore_samples: Optional[int] = None
        restore_time_limit: Optional[float] = None
        restore_rx: Optional[int] = None
        restore_ry: Optional[int] = None
        restore_pct: Optional[int] = None
        restore_denoise: Optional[bool] = None
        restore_mblur: Optional[bool] = None
        restore_adaptive_thr: Optional[float] = None
        restore_adaptive_on: Optional[bool] = None
        restore_border: Optional[Tuple[bool, float, float, float, float, bool]] = None
        restore_vs: Optional[Dict[str, Any]] = None

        img_snap = snapshot_image_settings(r.image_settings)
        orig_filepath = str(r.filepath)
        orig_use_ext = bool(r.use_file_extension)
        orig_use_overwrite = bool(r.use_overwrite)

        self.busy = True
        try:
            if params.get("frame") is not None or params.get("subframe") is not None:
                orig_f = int(scene.frame_current)
                orig_sf = float(_safe_getattr(scene, "frame_subframe", 0.0) or 0.0)
                new_f = int(params["frame"]) if params.get("frame") is not None else orig_f
                new_sf = float(params["subframe"]) if params.get("subframe") is not None else orig_sf
                if new_f != orig_f or abs(new_sf - orig_sf) > 1e-9:
                    restore_frame = (orig_f, orig_sf)
                    scene.frame_set(new_f, subframe=new_sf)

            if cam_override is not None and cam_override != scene.camera:
                restore_camera = scene.camera
                restore_camera_set = True
                scene.camera = cam_override

            if params.get("samples") is not None:
                new_s = max(1, int(params["samples"]))
                if int(cs.samples) != new_s:
                    restore_samples = int(cs.samples)
                    cs.samples = new_s
                if hasattr(cs, "time_limit") and float(cs.time_limit) > 0.0 and params.get("time_limit") is None:
                    restore_time_limit = float(cs.time_limit)
                    cs.time_limit = 0.0

            if params.get("time_limit") is not None and hasattr(cs, "time_limit"):
                new_tl = max(0.0, float(params["time_limit"]))
                if abs(float(cs.time_limit) - new_tl) > 1e-9:
                    if restore_time_limit is None:
                        restore_time_limit = float(cs.time_limit)
                    cs.time_limit = new_tl

            if params.get("res_x") is not None:
                new_rx = max(1, int(params["res_x"]))
                if int(r.resolution_x) != new_rx:
                    restore_rx = int(r.resolution_x)
                    r.resolution_x = new_rx

            if params.get("res_y") is not None:
                new_ry = max(1, int(params["res_y"]))
                if int(r.resolution_y) != new_ry:
                    restore_ry = int(r.resolution_y)
                    r.resolution_y = new_ry

            if params.get("res_pct") is not None:
                new_pct = max(1, int(params["res_pct"]))
                if int(r.resolution_percentage) != new_pct:
                    restore_pct = int(r.resolution_percentage)
                    r.resolution_percentage = new_pct

            if params.get("denoise") is not None and hasattr(cs, "use_denoising"):
                new_dn = bool(params["denoise"])
                if bool(cs.use_denoising) != new_dn:
                    restore_denoise = bool(cs.use_denoising)
                    cs.use_denoising = new_dn

            if params.get("motion_blur") is not None:
                new_mb = bool(params["motion_blur"])
                if bool(r.use_motion_blur) != new_mb:
                    restore_mblur = bool(r.use_motion_blur)
                    r.use_motion_blur = new_mb

            if params.get("adaptive_threshold") is not None and hasattr(cs, "adaptive_threshold"):
                new_at = max(0.0, float(params["adaptive_threshold"]))
                if abs(float(cs.adaptive_threshold) - new_at) > 1e-9:
                    restore_adaptive_thr = float(cs.adaptive_threshold)
                    cs.adaptive_threshold = new_at
                if new_at > 0.0 and hasattr(cs, "use_adaptive_sampling") and not bool(cs.use_adaptive_sampling):
                    restore_adaptive_on = False
                    cs.use_adaptive_sampling = True

            if "border" in params:
                restore_border = (
                    bool(r.use_border),
                    float(r.border_min_x),
                    float(r.border_min_y),
                    float(r.border_max_x),
                    float(r.border_max_y),
                    bool(r.use_crop_to_border),
                )
                _apply_border(r, params["border"])

            if any(params.get(k) is not None for k in ("exposure", "gamma", "look", "view_transform")):
                restore_vs = snapshot_view_settings(vs)
                apply_view_settings(vs, params)

            eff_frame = int(scene.frame_current)
            eff_cam = scene.camera.name if scene.camera is not None else None
            eff_res = [
                max(1, int(r.resolution_x * r.resolution_percentage // 100)),
                max(1, int(r.resolution_y * r.resolution_percentage // 100)),
            ]
            eff_samples = int(cs.samples)
            eff_vs = snapshot_view_settings(vs)

            r.use_file_extension = False
            r.use_overwrite = True

            tracker = _RenderTracker(
                emit_fn=emit,
                req_id=req_id,
                tag=str(tag) if tag is not None else None,
                interval_s=interval_s,
                is_warm=False,
            )
            _set_tracker(tracker)
            t_render_start = time.perf_counter()
            try:
                bpy.ops.render.render(write_still=False)
            finally:
                _set_tracker(None)
            t_render_end = time.perf_counter()
            render_s = t_render_end - t_render_start

            if tracker.cancelled:
                raise RuntimeError("Render was cancelled")

            rr = bpy.data.images.get("Render Result")
            if rr is None:
                raise RuntimeError("Blender 'Render Result' image not available after render")
            self.has_render_result = True

            # Save requested outputs separately from render_s timing
            t_save_start = time.perf_counter()
            out_bytes: Optional[int] = None
            out_save_s = 0.0
            exr_cache_save_s = 0.0
            preview_save_s = 0.0
            preview_bytes: Optional[int] = None

            if out_path and fmt:
                out_dir = os.path.dirname(out_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                apply_image_format(
                    r.image_settings,
                    fmt,
                    color_depth=color_depth,
                    exr_codec=exr_codec,
                    compression=compression,
                    quality=quality,
                    follow_scene_cm=True,
                )
                r.filepath = out_path
                t_o0 = time.perf_counter()
                rr.save_render(out_path, scene=scene)
                out_save_s = time.perf_counter() - t_o0
                if not os.path.isfile(out_path):
                    raise RuntimeError(f"save_render did not create expected output file: {out_path}")
                out_bytes = os.path.getsize(out_path)

            # Update cached raw linear 32-bit float EXR for zero-render retone
            is_primary_float32_exr = (
                out_path is not None
                and fmt == "OPEN_EXR"
                and (color_depth is None or str(color_depth) == "32")
            )
            if is_primary_float32_exr and out_path is not None:
                if self.cached_exr_owned:
                    self._drop_owned_cached_exr()
                self.cached_exr_path = out_path
                self.cached_exr_owned = False
            elif keep_float_exr:
                cache_path = os.path.join(self.temp_dir, "last_render.exr")
                tmp_path = os.path.join(self.temp_dir, "last_render.tmp.exr")
                apply_image_format(
                    r.image_settings,
                    "OPEN_EXR",
                    color_depth="32",
                    exr_codec="ZIP",
                    follow_scene_cm=True,
                )
                r.filepath = tmp_path
                t_e0 = time.perf_counter()
                rr.save_render(tmp_path, scene=scene)
                if os.path.isfile(tmp_path):
                    os.replace(tmp_path, cache_path)
                    self.cached_exr_path = cache_path
                    self.cached_exr_owned = True
                exr_cache_save_s = time.perf_counter() - t_e0
            else:
                self._drop_owned_cached_exr()

            if preview_png:
                prev_dir = os.path.dirname(preview_png)
                if prev_dir:
                    os.makedirs(prev_dir, exist_ok=True)
                apply_image_format(
                    r.image_settings,
                    "PNG",
                    color_depth="8",
                    compression=15,
                    follow_scene_cm=True,
                )
                r.filepath = preview_png
                t_p0 = time.perf_counter()
                rr.save_render(preview_png, scene=scene)
                preview_save_s = time.perf_counter() - t_p0
                if not os.path.isfile(preview_png):
                    raise RuntimeError(f"save_render did not create preview PNG: {preview_png}")
                preview_bytes = os.path.getsize(preview_png)

            save_s = time.perf_counter() - t_save_start
            self.render_count += 1
        finally:
            restore_image_settings(r.image_settings, img_snap)
            r.filepath = orig_filepath
            r.use_file_extension = orig_use_ext
            r.use_overwrite = orig_use_overwrite

            if restore_vs is not None:
                apply_view_settings(vs, restore_vs)
            if restore_border is not None:
                r.use_border, r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y, r.use_crop_to_border = restore_border
            if restore_adaptive_on is not None and hasattr(cs, "use_adaptive_sampling"):
                cs.use_adaptive_sampling = restore_adaptive_on
            if restore_adaptive_thr is not None and hasattr(cs, "adaptive_threshold"):
                cs.adaptive_threshold = restore_adaptive_thr
            if restore_mblur is not None:
                r.use_motion_blur = restore_mblur
            if restore_denoise is not None and hasattr(cs, "use_denoising"):
                cs.use_denoising = restore_denoise
            if restore_pct is not None:
                r.resolution_percentage = restore_pct
            if restore_ry is not None:
                r.resolution_y = restore_ry
            if restore_rx is not None:
                r.resolution_x = restore_rx
            if restore_time_limit is not None and hasattr(cs, "time_limit"):
                cs.time_limit = restore_time_limit
            if restore_samples is not None:
                cs.samples = restore_samples
            if restore_camera_set:
                scene.camera = restore_camera
            if restore_frame is not None:
                scene.frame_set(restore_frame[0], subframe=restore_frame[1])
            self.busy = False

        total_s = time.perf_counter() - t_total_start
        rss_mib = get_rss_mib()
        peak_rss_mib = get_peak_rss_mib()

        result: Dict[str, Any] = {
            "ok": True,
            "out_path": out_path,
            "format": fmt,
            "bytes": out_bytes,
            "preview_png": preview_png,
            "preview_bytes": preview_bytes,
            "cached_exr": self.cached_exr_path,
            "total_s": round(total_s, 6),
            "render_s": round(render_s, 6),
            "save_s": round(save_s, 6),
            "out_save_s": round(out_save_s, 6),
            "exr_cache_save_s": round(exr_cache_save_s, 6),
            "preview_save_s": round(preview_save_s, 6),
            "to_first_sample_s": tracker.to_first_sample_s,
            "frame": eff_frame,
            "camera": eff_cam,
            "effective_res": eff_res,
            "samples": eff_samples,
            "view_settings": eff_vs,
            "peak_cycles_mb": tracker.peak_cycles_mb,
            "rss_mib": rss_mib,
            "peak_rss_mib": peak_rss_mib,
            "render_count": self.render_count,
        }
        if tag is not None:
            result["tag"] = str(tag)
        self.last_render = {
            "out_path": out_path,
            "format": fmt,
            "total_s": result["total_s"],
            "render_s": result["render_s"],
            "save_s": result["save_s"],
            "to_first_sample_s": result["to_first_sample_s"],
            "effective_res": eff_res,
            "samples": eff_samples,
            "frame": eff_frame,
            "peak_cycles_mb": tracker.peak_cycles_mb,
        }
        return result

    def cmd_retone(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        """Zero-render color-management re-save from cached linear float EXR (or Render Result)."""
        raw_out = params.get("out_path") if params.get("out_path") is not None else params.get("out")
        if not raw_out:
            raise ValueError("retone requires 'out_path'")
        out_path = os.path.abspath(os.path.expanduser(str(raw_out)))
        fmt = _infer_format(out_path, params.get("format"))
        color_depth = params.get("color_depth")
        exr_codec = params.get("exr_codec")
        compression = params.get("compression")
        quality = params.get("quality")
        persist_vs = bool(params.get("apply", False))

        raw_src = params.get("source_exr")
        source_path: Optional[str] = None
        if raw_src is not None:
            source_path = os.path.abspath(os.path.expanduser(str(raw_src)))
            if not os.path.isfile(source_path):
                raise FileNotFoundError(f"source_exr not found: {source_path}")
        elif self.cached_exr_path and os.path.isfile(self.cached_exr_path):
            source_path = self.cached_exr_path

        scene = bpy.context.scene
        r = scene.render
        vs = scene.view_settings
        vs_snap = snapshot_view_settings(vs)
        img_snap = snapshot_image_settings(r.image_settings)
        orig_filepath = str(r.filepath)
        orig_use_ext = bool(r.use_file_extension)
        orig_use_overwrite = bool(r.use_overwrite)

        loaded_img = None
        t0 = time.perf_counter()
        self.busy = True
        try:
            applied_vs = apply_view_settings(vs, params)
            apply_image_format(
                r.image_settings,
                fmt,
                color_depth=color_depth,
                exr_codec=exr_codec,
                compression=compression,
                quality=quality,
                follow_scene_cm=True,
            )
            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            r.use_file_extension = False
            r.use_overwrite = True
            r.filepath = out_path

            if source_path is not None:
                loaded_img = bpy.data.images.load(source_path, check_existing=False)
                target_img = loaded_img
                source_label = source_path
            elif self.has_render_result and bpy.data.images.get("Render Result") is not None:
                target_img = bpy.data.images.get("Render Result")
                source_label = "Render Result"
            else:
                raise RuntimeError(
                    "No cached linear float EXR or in-memory Render Result available; run 'render' first or pass 'source_exr'"
                )

            target_img.save_render(out_path, scene=scene)
            if not os.path.isfile(out_path):
                raise RuntimeError(f"retone save_render did not create file: {out_path}")
            out_bytes = os.path.getsize(out_path)
        finally:
            if loaded_img is not None:
                try:
                    bpy.data.images.remove(loaded_img)
                except Exception:
                    pass
            restore_image_settings(r.image_settings, img_snap)
            r.filepath = orig_filepath
            r.use_file_extension = orig_use_ext
            r.use_overwrite = orig_use_overwrite
            if not persist_vs:
                apply_view_settings(vs, vs_snap)
            self.busy = False

        retone_s = time.perf_counter() - t0
        return {
            "ok": True,
            "out_path": out_path,
            "source": source_label,
            "format": fmt,
            "bytes": out_bytes,
            "retone_s": round(retone_s, 6),
            "applied": persist_vs,
            **applied_vs,
            "rss_mib": get_rss_mib(),
        }

    def cmd_exec_py(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        if not self.allow_exec:
            raise PermissionError("exec_py is disabled (daemon was started with --no-exec)")
        code = params.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("exec_py requires non-empty string 'code'")

        ns: Dict[str, Any] = {
            "__builtins__": __builtins__,
            "bpy": bpy,
            "scene": bpy.context.scene,
            "C": bpy.context,
            "D": bpy.data,
            "result": None,
        }
        if Vector is not None:
            ns["Vector"] = Vector
        if Euler is not None:
            ns["Euler"] = Euler

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        t0 = time.perf_counter()
        self.busy = True
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(compile(code, "<daemon-exec_py>", "exec"), ns, ns)
        finally:
            self.busy = False
        elapsed_s = time.perf_counter() - t0

        return {
            "ok": True,
            "result": sanitize_json(ns.get("result"), fallback_repr=True),
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "elapsed_s": round(elapsed_s, 6),
        }

    def cmd_shutdown(self, params: Dict[str, Any], emit: Callable[[Dict[str, Any]], None], req_id: Any) -> Dict[str, Any]:
        self.shutdown_requested = True
        return {
            "ok": True,
            "message": "shutting down",
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - self.start_time, 3),
            "render_count": self.render_count,
        }

    # ---- Dispatch & socket server ----

    def dispatch(
        self,
        raw_req: Any,
        emit: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        req_id = raw_req.get("id") if isinstance(raw_req, dict) else None
        try:
            if not isinstance(raw_req, dict):
                raise ValueError("Request must be a JSON object")
            method = raw_req.get("method")
            if method is None:
                method = raw_req.get("cmd")
            if not isinstance(method, str) or not method.strip():
                raise ValueError("Request must include string 'method' (or 'cmd')")
            method = method.strip()

            if "params" in raw_req and raw_req["params"] is not None:
                params = raw_req["params"]
                if not isinstance(params, dict):
                    raise ValueError("'params' must be a JSON object")
            else:
                params = {
                    k: v
                    for k, v in raw_req.items()
                    if k not in ("jsonrpc", "id", "method", "cmd", "params")
                }

            handlers: Dict[str, Callable[..., Dict[str, Any]]] = {
                "ping": self.cmd_ping,
                "hello": self.cmd_ping,
                "status": self.cmd_status,
                "stats": self.cmd_status,
                "load": self.cmd_load,
                "warm": self.cmd_warm,
                "set_frame": self.cmd_set_frame,
                "frame": self.cmd_set_frame,
                "set_camera": self.cmd_set_camera,
                "set_exposure": self.cmd_set_exposure,
                "set_render": self.cmd_set_render,
                "render": self.cmd_render,
                "retone": self.cmd_retone,
                "exec_py": self.cmd_exec_py,
                "shutdown": self.cmd_shutdown,
            }
            fn = handlers.get(method)
            if fn is None:
                raise ValueError(
                    f"Unknown method {method!r}; supported: {sorted(set(handlers.keys()))}"
                )

            resp = fn(params, emit, req_id)
            if req_id is not None:
                resp["id"] = req_id
            return resp
        except Exception as exc:
            err_resp: Dict[str, Any] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            if req_id is not None:
                err_resp["id"] = req_id
            return err_resp

    def _handle_connection(self, conn: socket.socket) -> None:
        write_lock = threading.Lock()
        client_alive = True

        def send_line(payload: Dict[str, Any], fallback_repr: bool = False) -> None:
            nonlocal client_alive
            data = encode_ndjson(payload, fallback_repr=fallback_repr)
            if self.stdout_events and "event" in payload:
                try:
                    sys.stdout.write(data.decode("utf-8"))
                    sys.stdout.flush()
                except Exception:
                    pass
            with write_lock:
                if not client_alive:
                    return
                try:
                    conn.sendall(data)
                except OSError:
                    client_alive = False

        buf = bytearray()
        conn.settimeout(None)
        while not self.shutdown_requested:
            try:
                chunk = conn.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > MAX_REQUEST_BYTES and b"\n" not in buf:
                send_line({
                    "ok": False,
                    "error": f"Request line exceeds maximum length ({MAX_REQUEST_BYTES} bytes)",
                    "traceback": "",
                })
                break

            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line_bytes = bytes(buf[:nl])
                del buf[: nl + 1]
                line_str = line_bytes.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue
                try:
                    req_obj = json.loads(line_str)
                except json.JSONDecodeError as exc:
                    send_line({
                        "ok": False,
                        "error": f"Invalid JSON: {exc}",
                        "traceback": traceback.format_exc(),
                    })
                    continue

                resp = self.dispatch(req_obj, send_line)
                send_line(resp, fallback_repr=True)
                if self.shutdown_requested or not client_alive:
                    break

        # Handle trailing request without final newline when client shuts down write side
        if buf and not self.shutdown_requested and client_alive:
            line_str = bytes(buf).decode("utf-8", errors="replace").strip()
            if line_str:
                try:
                    req_obj = json.loads(line_str)
                except json.JSONDecodeError as exc:
                    send_line({
                        "ok": False,
                        "error": f"Invalid JSON: {exc}",
                        "traceback": traceback.format_exc(),
                    })
                else:
                    resp = self.dispatch(req_obj, send_line)
                    send_line(resp, fallback_repr=True)

    def serve_forever(self) -> None:
        self._server_sock, self._sock_id = _prepare_unix_socket(self.socket_path)
        atexit.register(self.cleanup)

        def _handle_sigterm(signum: int, frame: Any) -> None:
            self.shutdown_requested = True

        signal.signal(signal.SIGTERM, _handle_sigterm)

        self._log(
            f"listening on {self.socket_path} (mode 0600) | device={self.device} "
            f"| blend={self.loaded_blend or '<default>'} | allow_exec={self.allow_exec} "
            f"| blender={bpy.app.version_string}"
        )

        try:
            while not self.shutdown_requested:
                try:
                    conn, _addr = self._server_sock.accept()
                except socket.timeout:
                    continue
                except InterruptedError:
                    continue
                except OSError as exc:
                    if self.shutdown_requested:
                        break
                    self._log(f"accept error: {exc}")
                    continue

                try:
                    self._handle_connection(conn)
                except Exception as exc:
                    self._log(f"unhandled connection error: {exc}\n{traceback.format_exc()}")
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
        finally:
            self._log("shutting down cleanly")
            self.cleanup()


# ---------------------------------------------------------------------------
# CLI entrypoint (reads arguments after `--` when launched by Blender)
# ---------------------------------------------------------------------------

def _extract_script_argv(argv: Sequence[str]) -> List[str]:
    if "--" in argv:
        idx = argv.index("--")
        return list(argv[idx + 1 :])
    return list(argv[1:])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="blender_daemon.py",
        description="Persistent headless Blender Cycles render daemon (JSON-RPC over Unix socket).",
    )
    p.add_argument(
        "--socket",
        default=os.environ.get("BLENDER_DAEMON_SOCKET", DEFAULT_SOCKET),
        help=f"Unix domain socket path (default: {DEFAULT_SOCKET})",
    )
    p.add_argument(
        "--blend",
        default=None,
        help="Optional .blend file to open on startup (or pass positionally to Blender)",
    )
    p.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        choices=list(VALID_DEVICES),
        help=f"Cycles compute device mode (default: {DEFAULT_DEVICE})",
    )
    p.add_argument(
        "--metalrt",
        default=None,
        choices=list(VALID_METALRT),
        help="Optional MetalRT preference override (AUTO|ON|OFF)",
    )
    p.add_argument(
        "--warm-up",
        action="store_true",
        dest="warm_up",
        help="Accepted so Cycles MetalDeviceKernels::is_benchmark_warmup() blocks on kernel specialization",
    )
    exec_grp = p.add_mutually_exclusive_group()
    exec_grp.add_argument(
        "--allow-exec",
        action="store_true",
        dest="allow_exec",
        default=True,
        help="Allow exec_py RPC command (default: enabled for local 0600 Unix socket)",
    )
    exec_grp.add_argument(
        "--no-exec",
        action="store_false",
        dest="allow_exec",
        help="Disable exec_py RPC command for locked-down operation",
    )
    p.add_argument(
        "--stdout-events",
        action="store_true",
        help="Also mirror streamed JSON progress/lifecycle events to daemon stdout",
    )
    p.add_argument(
        "--progress-interval",
        type=float,
        default=DEFAULT_PROGRESS_INTERVAL,
        help=f"Minimum seconds between throttled render_stats events (default: {DEFAULT_PROGRESS_INTERVAL})",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for daemon's temporary cached linear float EXR (default: system temp dir)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(_extract_script_argv(sys.argv if argv is None else argv))
    if bpy is None:
        print(
            "Error: blender_daemon.py must be executed inside Blender:\n"
            "  Blender --background --factory-startup --python blender_daemon.py -- --socket /tmp/blender-daemon.sock\n"
            f"(import bpy failed: {_BPY_IMPORT_ERROR})",
            file=sys.stderr,
        )
        return 2

    daemon = BlenderDaemon(
        socket_path=args.socket,
        device=args.device,
        metalrt=args.metalrt,
        allow_exec=args.allow_exec,
        stdout_events=args.stdout_events,
        progress_interval=args.progress_interval,
        cache_dir=args.cache_dir,
        initial_blend=args.blend,
    )
    daemon.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
