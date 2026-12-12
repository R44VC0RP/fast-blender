#!/usr/bin/env python3
"""Scene-agnostic multi-frame bidirectional motion-vector temporal denoiser.

Targets 2.5x-4x animation rendering speedup by letting 32-48 spp sequences match
or beat 144-256 spp single-frame OIDN with lower temporal flicker.

Auto-reexecs into Blender 5.4's bundled Python 3.13 when invoked under a Python
that lacks numpy or OpenImageIO.

Verified Blender 5.4 Cycles Vector pass sign convention:
  - intern/cycles/kernel/camera/camera.h:659-662 (Cycles raster, Y-up):
      Vector.xy = motion_pre - motion_center   (t-1 minus t)
      Vector.zw = motion_center - motion_post  (t minus t+1)
  - source/blender/imbuf/intern/openexr/openexr_api.cpp:732-736,1279-1280:
      OpenEXR written top-down (negative ystride), so row = H - 1 - y_cycles.
  - Therefore in OpenImageIO top-down pixel coordinates (col=x, row=y):
      to_prev(x, y) = (+Vector.x, -Vector.y)   => sample frame t-1 at (x + vx, y - vy)
      to_next(x, y) = (-Vector.z, +Vector.w)   => sample frame t+1 at (x - vz, y + vw)
"""

from __future__ import annotations

import os
import sys

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_BLENDER = Path(os.environ.get(
    "FAST_BLENDER_SUPER", _ROOT / "build/custom/bin/Blender.app/Contents/MacOS/Blender"
))
_RESOURCES = _BLENDER.parents[1] / "Resources"
BLENDER_PYTHON = os.environ.get(
    "FAST_BLENDER_PYTHON", str(_RESOURCES / "5.4/python/bin/python3.13")
)
DEFAULT_OIDN_LIBS = (
    str(_RESOURCES / "lib/libOpenImageDenoise.dylib"),
    str(_ROOT / "build/blender/lib/macos_arm64/openimagedenoise/lib/libOpenImageDenoise.dylib"),
)


def _maybe_reexec_blender_python() -> None:
    if os.environ.get("_TEMPORAL_DENOISE_REEXEC") == "1":
        return
    try:
        import numpy  # noqa: F401
        import OpenImageIO  # noqa: F401
        return
    except ImportError:
        if os.path.isfile(BLENDER_PYTHON) and os.path.realpath(sys.executable) != os.path.realpath(BLENDER_PYTHON):
            env = os.environ.copy()
            env["_TEMPORAL_DENOISE_REEXEC"] = "1"
            os.execve(BLENDER_PYTHON, [BLENDER_PYTHON, *sys.argv], env)
        raise


_maybe_reexec_blender_python()

import argparse
import ctypes
import glob
import json
import math
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import OpenImageIO as oiio


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_METAL_LIB = SCRIPT_DIR / "libtemporal_warp.dylib"
DEFAULT_METALLIB = SCRIPT_DIR / "temporal_warp.metallib"
DEFAULT_METAL_SRC = SCRIPT_DIR / "temporal_warp.metal"


# ---------------------------------------------------------------------------
# Natural frame sorting & sequence discovery
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"(\d+)")


def _natural_key(path: str) -> tuple:
    name = os.path.basename(path)
    return tuple(int(tok) if tok.isdigit() else tok.lower() for tok in _NUM_RE.split(name))


def _extract_frame_number(path: str, fallback_idx: int) -> int:
    stem = Path(path).stem
    nums = _NUM_RE.findall(stem)
    return int(nums[-1]) if nums else fallback_idx


def discover_exr_files(specs: list[str]) -> list[str]:
    files: list[str] = []
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            found = sorted(
                (str(x) for x in p.iterdir() if x.is_file() and x.suffix.lower() == ".exr"),
                key=_natural_key,
            )
            files.extend(found)
        elif "%" in spec and any(c in spec for c in "diux"):
            # Convert printf pattern like frame_%04d.exr into glob frame_*.exr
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
    # Deduplicate preserving order.
    seen: set[str] = set()
    uniq: list[str] = []
    for f in files:
        rf = os.path.abspath(f)
        if rf not in seen:
            seen.add(rf)
            uniq.append(f)
    return uniq


# ---------------------------------------------------------------------------
# Multi-layer / multi-part OpenEXR I/O via OpenImageIO
# ---------------------------------------------------------------------------

_NEXT_FRAME_UID = 1
_FRAME_UID_LOCK = threading.Lock()


def _alloc_frame_uid() -> int:
    global _NEXT_FRAME_UID
    with _FRAME_UID_LOCK:
        uid = _NEXT_FRAME_UID
        _NEXT_FRAME_UID += 1
        return uid


@dataclass
class FrameData:
    path: str
    frame_number: int
    width: int
    height: int
    color: np.ndarray                         # (H, W, 4) float32 contiguous
    vector: Optional[np.ndarray] = None       # (H, W, 4) float32 contiguous
    bwd_motion: Optional[np.ndarray] = None   # (H, W, 3) float32 contiguous
    depth: Optional[np.ndarray] = None        # (H, W)    float32 contiguous
    albedo_demod: Optional[np.ndarray] = None # (H, W, 3) float32 contiguous (diff + optional spec)
    albedo_oidn: Optional[np.ndarray] = None  # (H, W, 3) float32 contiguous (diffuse albedo for OIDN)
    normal: Optional[np.ndarray] = None       # (H, W, 3) float32 contiguous
    normal_oidn: Optional[np.ndarray] = None      # (H, W, 3) float32 contiguous (camera-space denoising normal)
    obj_id: Optional[np.ndarray] = None           # (H, W)    float32 contiguous
    roughness: Optional[np.ndarray] = None        # (H, W)    float32 contiguous (Cycles Denoising Roughness)
    specular_albedo: Optional[np.ndarray] = None  # (H, W, 3) float32 contiguous (Cycles Denoising Specular Albedo)
    passes_found: dict[str, str] = field(default_factory=dict)
    uid: int = 0


def _read_all_exr_channels(path: str) -> tuple[int, int, dict[str, np.ndarray]]:
    """Read all float32 channels across every subimage/part of an OpenEXR file."""
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise RuntimeError(f"OpenImageIO failed to open '{path}': {oiio.geterror()}")
    channels: dict[str, np.ndarray] = {}
    width = height = 0
    try:
        sub_idx = 0
        while True:
            spec = inp.spec()
            if sub_idx == 0:
                width, height = int(spec.width), int(spec.height)
            elif int(spec.width) != width or int(spec.height) != height:
                # Skip mismatched thumbnail/auxiliary parts.
                sub_idx += 1
                if not inp.seek_subimage(sub_idx, 0):
                    break
                continue

            pixels = inp.read_image(format="float")
            if pixels is None:
                raise RuntimeError(f"Failed reading subimage {sub_idx} of '{path}': {oiio.geterror()}")
            arr = np.asarray(pixels, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[:, :, None]

            part_name = ""
            if hasattr(spec, "get_string_attribute"):
                part_name = spec.get_string_attribute("oiio:subimagename", "") or spec.get_string_attribute("name", "")

            for ci, cname in enumerate(spec.channelnames):
                plane = np.ascontiguousarray(arr[:, :, ci])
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
    channels: dict[str, np.ndarray],
    preferred_layer: Optional[str] = None,
) -> tuple[str, dict[str, dict[str, np.ndarray]]]:
    """Group OpenEXR channel names into {pass_name_lower: {chan_upper: array}}.

    Handles Blender 5.4 conventions:
      - 'ViewLayer.Combined.R' -> layer='ViewLayer', pass='Combined', chan='R'
      - 'ViewLayer.Denoising Albedo.R' -> layer='ViewLayer', pass='Denoising Albedo', chan='R'
      - 'Vector.X' -> layer='', pass='Vector', chan='X'
      - 'R', 'G', 'B', 'A' -> layer='', pass='__flat__', chan='R'
      - 'Z' -> layer='', pass='Depth', chan='Z'
    """
    by_layer: dict[str, dict[str, dict[str, np.ndarray]]] = {}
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

    non_empty_layers = [k for k in by_layer.keys() if k]
    chosen_layer = ""
    if preferred_layer:
        for k in by_layer.keys():
            if k.lower() == preferred_layer.lower():
                chosen_layer = k
                break
        if not chosen_layer and preferred_layer in by_layer:
            chosen_layer = preferred_layer
    elif non_empty_layers:
        # Prefer standard ViewLayer/RenderLayer if multiple exist.
        for cand in ("ViewLayer", "RenderLayer", "View Layer"):
            if cand in by_layer:
                chosen_layer = cand
                break
        if not chosen_layer:
            chosen_layer = non_empty_layers[0]

    merged: dict[str, dict[str, np.ndarray]] = {}
    if "" in by_layer:
        for pname, cmap in by_layer[""].items():
            merged[pname] = dict(cmap)
    if chosen_layer and chosen_layer in by_layer:
        for pname, cmap in by_layer[chosen_layer].items():
            merged[pname] = dict(cmap)
    return chosen_layer, merged


def _pick_pass(
    passes: dict[str, dict[str, np.ndarray]],
    candidates: tuple[str, ...],
    chan_sets: tuple[tuple[str, ...], ...],
    fill_missing_last: Optional[float] = None,
) -> tuple[Optional[str], Optional[np.ndarray]]:
    for cand in candidates:
        key = cand.strip().lower()
        if key not in passes:
            continue
        cmap = passes[key]
        for cset in chan_sets:
            if all(c in cmap for c in cset):
                if len(cset) == 1:
                    return cand, np.ascontiguousarray(cmap[cset[0]], dtype=np.float32)
                return cand, np.ascontiguousarray(np.stack([cmap[c] for c in cset], axis=-1), dtype=np.float32)
            if fill_missing_last is not None and len(cset) == 4 and all(c in cmap for c in cset[:3]):
                ref = cmap[cset[0]]
                alpha = np.full_like(ref, fill_missing_last, dtype=np.float32)
                return cand, np.ascontiguousarray(
                    np.stack([cmap[cset[0]], cmap[cset[1]], cmap[cset[2]], alpha], axis=-1),
                    dtype=np.float32,
                )
        # Single-channel fallback if a pass has exactly 1 arbitrarily named channel.
        if len(chan_sets[0]) == 1 and len(cmap) == 1:
            only_plane = next(iter(cmap.values()))
            return cand, np.ascontiguousarray(only_plane, dtype=np.float32)
    return None, None


class _LazyExrReader:
    """Selective multi-part OpenEXR reader that skips unused subimages and avoids split/restack."""

    def __init__(self, path: str, preferred_layer: Optional[str] = None) -> None:
        self.path = path
        self.inp = oiio.ImageInput.open(path)
        if self.inp is None:
            raise RuntimeError(f"OpenImageIO failed to open '{path}': {oiio.geterror()}")
        self.width = 0
        self.height = 0
        self._sub_nch: dict[int, int] = {}
        self._sub_cache: dict[int, np.ndarray] = {}
        self._cur_sub = 0
        ch_meta: dict[str, tuple[int, int]] = {}
        try:
            sub_idx = 0
            while True:
                spec = self.inp.spec()
                if sub_idx == 0:
                    self.width, self.height = int(spec.width), int(spec.height)
                elif int(spec.width) != self.width or int(spec.height) != self.height:
                    sub_idx += 1
                    if not self.inp.seek_subimage(sub_idx, 0):
                        break
                    self._cur_sub = sub_idx
                    continue
                self._sub_nch[sub_idx] = int(spec.nchannels)
                part_name = ""
                if hasattr(spec, "get_string_attribute"):
                    part_name = spec.get_string_attribute("oiio:subimagename", "") or spec.get_string_attribute("name", "")
                for ci, cname in enumerate(spec.channelnames):
                    ref = (sub_idx, ci)
                    ch_meta[cname] = ref
                    if part_name and "." not in cname:
                        ch_meta[f"{part_name}.{cname}"] = ref
                sub_idx += 1
                if not self.inp.seek_subimage(sub_idx, 0):
                    break
                self._cur_sub = sub_idx
        except Exception:
            self.inp.close()
            raise
        self.chosen_layer, self.passes = _index_passes(ch_meta, preferred_layer=preferred_layer)  # type: ignore[arg-type]

    def close(self) -> None:
        if self.inp is not None:
            self.inp.close()
            self.inp = None

    def __enter__(self) -> "_LazyExrReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _read_sub(self, sub_idx: int) -> np.ndarray:
        cached = self._sub_cache.get(sub_idx)
        if cached is not None:
            return cached
        if self._cur_sub != sub_idx:
            if not self.inp.seek_subimage(sub_idx, 0):
                raise RuntimeError(f"Failed seeking subimage {sub_idx} of '{self.path}': {oiio.geterror()}")
            self._cur_sub = sub_idx
        pixels = self.inp.read_image(format="float")
        if pixels is None:
            raise RuntimeError(f"Failed reading subimage {sub_idx} of '{self.path}': {oiio.geterror()}")
        arr = np.asarray(pixels, dtype=np.float32)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        self._sub_cache[sub_idx] = arr
        return arr

    def pick_spec(
        self,
        candidates: tuple[str, ...],
        chan_sets: tuple[tuple[str, ...], ...],
        fill_missing_last: Optional[float] = None,
    ) -> Optional[tuple[str, tuple[tuple[int, int], ...], Optional[float]]]:
        for cand in candidates:
            key = cand.strip().lower()
            if key not in self.passes:
                continue
            cmap = self.passes[key]
            for cset in chan_sets:
                if all(c in cmap for c in cset):
                    return cand, tuple(cmap[c] for c in cset), None  # type: ignore[misc]
                if fill_missing_last is not None and len(cset) == 4 and all(c in cmap for c in cset[:3]):
                    return cand, tuple(cmap[c] for c in cset[:3]), fill_missing_last  # type: ignore[misc]
            if len(chan_sets[0]) == 1 and len(cmap) == 1:
                only_ref = next(iter(cmap.values()))
                return cand, (only_ref,), None  # type: ignore[misc]
        return None

    def load_spec(
        self,
        spec: Optional[tuple[str, tuple[tuple[int, int], ...], Optional[float]]],
    ) -> tuple[Optional[str], Optional[np.ndarray]]:
        if spec is None:
            return None, None
        cand, refs, fill_last = spec
        k = len(refs)
        sub0 = refs[0][0]
        # Zero-copy fast path: single subimage with channels already in exact interleaved order.
        if fill_last is None and all(s == sub0 for s, _ in refs):
            nch = self._sub_nch[sub0]
            if k == nch and all(ci == idx for idx, (_, ci) in enumerate(refs)):
                arr = self._read_sub(sub0)
                if k == 1:
                    return cand, arr[:, :, 0] if arr.ndim == 3 else arr
                return cand, arr
        if k == 1 and fill_last is None:
            arr = self._read_sub(sub0)
            plane = arr[:, :, refs[0][1]] if arr.ndim == 3 else arr
            return cand, np.ascontiguousarray(plane, dtype=np.float32)
        out_c = k + (1 if fill_last is not None else 0)
        out = np.empty((self.height, self.width, out_c), dtype=np.float32)
        for oi, (si, ci) in enumerate(refs):
            arr = self._read_sub(si)
            out[:, :, oi] = arr[:, :, ci] if arr.ndim == 3 else arr
        if fill_last is not None:
            out[:, :, k] = np.float32(fill_last)
        return cand, out


def load_frame(
    path: str,
    frame_number: int,
    mode: str,
    color_pass_override: Optional[str] = None,
    view_layer: Optional[str] = None,
    vector_path: Optional[str] = None,
    normal_pass_pref: str = "auto",
    include_specular_albedo: bool = True,
) -> FrameData:
    with _LazyExrReader(path, preferred_layer=view_layer) as r_main:
        w, h = r_main.width, r_main.height
        r_vec_ctx = _LazyExrReader(vector_path, preferred_layer=view_layer) if vector_path is not None else None
        try:
            r_vec = r_vec_ctx if r_vec_ctx is not None else r_main
            if r_vec is not r_main and (r_vec.width != w or r_vec.height != h):
                raise ValueError(
                    f"Resolution mismatch between beauty '{path}' ({w}x{h}) "
                    f"and companion vector EXR '{vector_path}' ({r_vec.width}x{r_vec.height})"
                )

            found: dict[str, str] = {}
            if r_main.chosen_layer:
                found["view_layer"] = r_main.chosen_layer

            if color_pass_override:
                color_cands = (color_pass_override,)
            elif mode == "pre-oidn":
                color_cands = ("Noisy Image", "Combined", "Image", "__flat__", "Beauty", "RGBA")
            else:
                color_cands = ("Combined", "Image", "__flat__", "Beauty", "RGBA", "Noisy Image")

            def _pick_pair(primary: _LazyExrReader, secondary: _LazyExrReader, cands, csets, fill_last=None):
                sp = primary.pick_spec(cands, csets, fill_missing_last=fill_last)
                if sp is not None:
                    return primary, sp
                if secondary is not primary:
                    sp = secondary.pick_spec(cands, csets, fill_missing_last=fill_last)
                    if sp is not None:
                        return secondary, sp
                return primary, None

            c_spec = r_main.pick_spec(
                color_cands,
                (("R", "G", "B", "A"), ("RED", "GREEN", "BLUE", "ALPHA")),
                fill_missing_last=1.0,
            )
            if c_spec is None:
                avail = sorted(r_main.passes.keys())
                raise KeyError(
                    f"Could not locate color pass (tried {color_cands}) in '{path}'. Available passes: {avail}"
                )

            v_rdr, v_spec = _pick_pair(r_vec, r_main, ("Vector", "Motion", "Velocity"), (("X", "Y", "Z", "W"), ("R", "G", "B", "A")))
            bm_rdr, bm_spec = _pick_pair(r_vec, r_main, ("Denoising Backward Motion",), (("X", "Y", "Z"), ("R", "G", "B")))
            d_rdr, d_spec = _pick_pair(r_vec, r_main, ("Depth", "Denoising Depth", "Z", "Mist"), (("Z",), ("V",), ("X",), ("Y",), ("R",)))
            a_rdr, a_spec = _pick_pair(r_main, r_vec, ("Denoising Albedo", "DiffCol", "Diffuse Color", "Albedo"), (("R", "G", "B"), ("X", "Y", "Z")))
            s_rdr, s_spec = _pick_pair(r_main, r_vec, ("Denoising Specular Albedo",), (("R", "G", "B"), ("X", "Y", "Z")))
            r_rdr, r_spec = _pick_pair(r_main, r_vec, ("Denoising Roughness", "Roughness"), (("X",), ("V",), ("R",), ("Z",)))
            norm_cands = ("Normal", "Denoising Normal") if normal_pass_pref == "world" else ("Denoising Normal", "Normal")
            norm_chans = (("X", "Y", "Z"), ("R", "G", "B"))
            n_rdr, n_spec = _pick_pair(r_main, r_vec, norm_cands, norm_chans)
            no_spec = r_main.pick_spec(("Denoising Normal", "Normal"), norm_chans)
            i_rdr, i_spec = _pick_pair(r_vec, r_main, ("Object Index", "IndexOB", "ObjectID"), (("X",), ("V",), ("R",), ("Z",)))

            # Read selected subimages in ascending subimage order to keep EXR seeks sequential.
            for rdr, specs in (
                (r_main, [sp for rr, sp in (
                    (r_main, c_spec), (v_rdr, v_spec), (bm_rdr, bm_spec), (d_rdr, d_spec),
                    (a_rdr, a_spec), (s_rdr, s_spec), (r_rdr, r_spec), (n_rdr, n_spec),
                    (r_main, no_spec), (i_rdr, i_spec),
                ) if rr is r_main and sp is not None]),
                (r_vec, [sp for rr, sp in (
                    (v_rdr, v_spec), (bm_rdr, bm_spec), (d_rdr, d_spec),
                    (a_rdr, a_spec), (s_rdr, s_spec), (r_rdr, r_spec), (n_rdr, n_spec),
                    (i_rdr, i_spec),
                ) if rr is r_vec and r_vec is not r_main and sp is not None]),
            ):
                needed_subs = sorted({si for _, refs, _ in specs for si, _ in refs})
                for si in needed_subs:
                    rdr._read_sub(si)

            cname, color = r_main.load_spec(c_spec)
            assert color is not None
            found["color"] = cname or ""

            vname, vector = v_rdr.load_spec(v_spec)
            if vector is not None:
                from_vecdir = r_vec is not r_main and vname is not None and vname.strip().lower() in r_vec.passes
                found["vector"] = f"{vname}{'@vecdir' if from_vecdir else ''}"

            bmname, bwd_motion = bm_rdr.load_spec(bm_spec)
            if bwd_motion is not None:
                found["bwd_motion"] = bmname or ""

            dname, depth = d_rdr.load_spec(d_spec)
            if depth is not None:
                found["depth"] = dname or ""

            aname, alb_diff = a_rdr.load_spec(a_spec)
            sname, alb_spec = s_rdr.load_spec(s_spec)
            if alb_spec is not None:
                found["specular_albedo"] = sname or ""
            albedo_oidn = alb_diff
            albedo_demod = alb_diff
            if alb_diff is not None:
                found["albedo"] = aname or ""
                if include_specular_albedo and alb_spec is not None:
                    albedo_demod = np.maximum(alb_diff, np.float32(0.0))
                    albedo_demod += np.maximum(alb_spec, np.float32(0.0))
                    np.clip(albedo_demod, np.float32(0.0), np.float32(1.0), out=albedo_demod)

            rname, roughness = r_rdr.load_spec(r_spec)
            if roughness is not None:
                found["roughness"] = rname or ""

            nname, normal = n_rdr.load_spec(n_spec)
            if normal is not None:
                found["normal"] = nname or ""
            if n_rdr is r_main and no_spec is not None and n_spec is not None and no_spec[1] == n_spec[1]:
                normal_oidn = normal
            else:
                _, normal_oidn = r_main.load_spec(no_spec)

            iname, obj_id = i_rdr.load_spec(i_spec)
            if obj_id is not None:
                found["obj_id"] = iname or ""
        finally:
            if r_vec_ctx is not None:
                r_vec_ctx.close()

    return FrameData(
        path=path,
        frame_number=frame_number,
        width=w,
        height=h,
        color=color,
        vector=vector,
        bwd_motion=bwd_motion,
        depth=depth,
        albedo_demod=albedo_demod,
        albedo_oidn=albedo_oidn,
        normal=normal,
        normal_oidn=normal_oidn,
        obj_id=obj_id,
        roughness=roughness,
        specular_albedo=alb_spec,
        passes_found=found,
        uid=_alloc_frame_uid(),
    )


def save_exr(
    path: str,
    rgba: np.ndarray,
    compression: str = "zip",
    diagnostics: Optional[dict[str, np.ndarray]] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w, c = rgba.shape
    assert c == 4
    ch_names = ["R", "G", "B", "A"]
    if diagnostics:
        ch_names.extend(diagnostics.keys())
        stacked = np.empty((h, w, 4 + len(diagnostics)), dtype=np.float32)
        stacked[:, :, :4] = rgba
        for idx, arr in enumerate(diagnostics.values()):
            stacked[:, :, 4 + idx] = arr
    else:
        stacked = np.ascontiguousarray(rgba, dtype=np.float32)
    spec = oiio.ImageSpec(w, h, len(ch_names), "float")
    spec.channelnames = tuple(ch_names)
    spec.attribute("compression", compression)
    spec.attribute("Software", "temporal_denoise.py (Cycles Metal bench)")
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"OpenImageIO failed creating '{path}': {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"OpenImageIO failed opening '{path}': {out.geterror()}")
        if not out.write_image(stacked):
            raise RuntimeError(f"OpenImageIO failed writing '{path}': {out.geterror()}")
    finally:
        out.close()


def save_preview_png(path: str, rgba: np.ndarray, exposure: float = 0.0) -> None:
    """Write a clean ACES-filmic sRGB 8-bit PNG preview (purely for visual inspection)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rgb = np.maximum(np.nan_to_num(rgba[:, :, :3], nan=0.0, posinf=65504.0, neginf=0.0), 0.0)
    if exposure != 0.0:
        rgb = rgb * float(2.0 ** exposure)
    # Narkowicz 2015 ACES fitted curve for clean HDR preview tone mapping.
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((rgb * (a * rgb + b)) / (rgb * (c * rgb + d) + e), 0.0, 1.0)
    # Standard sRGB transfer function.
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055)
    alpha = np.clip(np.nan_to_num(rgba[:, :, 3:4], nan=1.0), 0.0, 1.0)
    u8 = np.ascontiguousarray(np.round(np.concatenate([srgb, alpha], axis=-1) * 255.0).astype(np.uint8))
    h, w, _ = u8.shape
    spec = oiio.ImageSpec(w, h, 4, "uint8")
    spec.channelnames = ("R", "G", "B", "A")
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise RuntimeError(f"OpenImageIO failed creating preview '{path}': {oiio.geterror()}")
    try:
        if not out.open(path, spec):
            raise RuntimeError(f"OpenImageIO failed opening preview '{path}': {out.geterror()}")
        if not out.write_image(u8):
            raise RuntimeError(f"OpenImageIO failed writing preview '{path}': {out.geterror()}")
    finally:
        out.close()


# ---------------------------------------------------------------------------
# Lightweight coarse-to-fine pyramid Lucas-Kanade optical-flow fallback
# ---------------------------------------------------------------------------

def _box_blur_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur using cumulative sums (zero external deps)."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    p = np.pad(img, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.cumsum(np.pad(p, ((1, 0), (0, 0)), mode="constant"), axis=0)
    v = (cs[k:, :] - cs[:-k, :]) / float(k)
    cs2 = np.cumsum(np.pad(v, ((0, 0), (1, 0)), mode="constant"), axis=1)
    return (cs2[:, k:] - cs2[:, :-k]) / float(k)


def _bilinear_sample_2d(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape
    u_c = np.clip(u, 0.0, w - 1.0)
    v_c = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(u_c).astype(np.int32)
    y0 = np.floor(v_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u_c - x0).astype(np.float32)
    fy = (v_c - y0).astype(np.float32)
    return (
        img[y0, x0] * ((1.0 - fx) * (1.0 - fy))
        + img[y0, x1] * (fx * (1.0 - fy))
        + img[y1, x0] * ((1.0 - fx) * fy)
        + img[y1, x1] * (fx * fy)
    )


def _downsample_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    nh, nw = max(h // 2, 1), max(w // 2, 1)
    trimmed = img[: nh * 2, : nw * 2]
    if trimmed.shape[0] < 2 or trimmed.shape[1] < 2:
        return img[:nh, :nw].copy()
    return 0.25 * (trimmed[0::2, 0::2] + trimmed[0::2, 1::2] + trimmed[1::2, 0::2] + trimmed[1::2, 1::2])


def _upsample_to(img: np.ndarray, th: int, tw: int) -> np.ndarray:
    sh, sw = img.shape
    yy = (np.arange(th, dtype=np.float32) + 0.5) * (sh / float(th)) - 0.5
    xx = (np.arange(tw, dtype=np.float32) + 0.5) * (sw / float(tw)) - 0.5
    u, v = np.meshgrid(xx, yy)
    return _bilinear_sample_2d(img, u, v)


def _guide_luma(frame: FrameData) -> np.ndarray:
    """Log-luminance guide image (blends albedo when available for noise immunity)."""
    c = np.maximum(np.nan_to_num(frame.color[:, :, :3], nan=0.0, posinf=1e4, neginf=0.0), 0.0)
    lc = np.log1p(0.2126 * c[:, :, 0] + 0.7152 * c[:, :, 1] + 0.0722 * c[:, :, 2])
    lc = _box_blur_2d(lc.astype(np.float32), 1)
    if frame.albedo_demod is not None:
        a = np.maximum(np.nan_to_num(frame.albedo_demod, nan=0.0), 0.0)
        la = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
        return (0.5 * lc + 0.5 * la).astype(np.float32)
    return lc.astype(np.float32)


def estimate_optical_flow_lk(
    src_luma: np.ndarray,
    dst_luma: np.ndarray,
    levels: int = 4,
    win_radius: int = 3,
    iters: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse-to-fine pyramid Lucas-Kanade displacement (dx, dy) from src -> dst (top-down px)."""
    pyr_s = [src_luma]
    pyr_d = [dst_luma]
    for _ in range(levels - 1):
        if min(pyr_s[-1].shape) < 16:
            break
        pyr_s.append(_downsample_2x(pyr_s[-1]))
        pyr_d.append(_downsample_2x(pyr_d[-1]))

    u = np.zeros_like(pyr_s[-1], dtype=np.float32)
    v = np.zeros_like(pyr_s[-1], dtype=np.float32)
    reg = 1e-4

    for lvl in range(len(pyr_s) - 1, -1, -1):
        isrc = pyr_s[lvl]
        idst = pyr_d[lvl]
        h, w = isrc.shape
        if lvl < len(pyr_s) - 1:
            scale_x = w / float(u.shape[1])
            scale_y = h / float(u.shape[0])
            u = _upsample_to(u, h, w) * scale_x
            v = _upsample_to(v, h, w) * scale_y

        gx = np.zeros_like(isrc)
        gy = np.zeros_like(isrc)
        gx[:, 1:-1] = 0.5 * (isrc[:, 2:] - isrc[:, :-2])
        gy[1:-1, :] = 0.5 * (isrc[2:, :] - isrc[:-2, :])

        ixx = _box_blur_2d(gx * gx, win_radius) + reg
        iyy = _box_blur_2d(gy * gy, win_radius) + reg
        ixy = _box_blur_2d(gx * gy, win_radius)
        det = ixx * iyy - ixy * ixy
        inv_det = np.where(det > 1e-8, 1.0 / np.maximum(det, 1e-8), 0.0)

        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        for _ in range(iters):
            warped = _bilinear_sample_2d(idst, xx + u, yy + v)
            it = warped - isrc
            ixt = _box_blur_2d(gx * it, win_radius)
            iyt = _box_blur_2d(gy * it, win_radius)
            du = -(iyy * ixt - ixy * iyt) * inv_det
            dv = -(ixx * iyt - ixy * ixt) * inv_det
            # Step clamp keeps solver stable in noisy regions.
            du = np.clip(du, -4.0, 4.0)
            dv = np.clip(dv, -4.0, 4.0)
            u += du
            v += dv
        u = np.clip(u, -w * 0.25, w * 0.25)
        v = np.clip(v, -h * 0.25, h * 0.25)
    return u.astype(np.float32), v.astype(np.float32)


def synthesize_blender_vector_pass(
    cur: FrameData,
    prev_f: Optional[FrameData],
    next_f: Optional[FrameData],
    convention: str = "blender",
) -> np.ndarray:
    """Build a 4-channel Vector pass via optical flow in requested sign convention."""
    h, w = cur.height, cur.width
    vec = np.zeros((h, w, 4), dtype=np.float32)
    lc = _guide_luma(cur)
    if prev_f is not None:
        dx, dy = estimate_optical_flow_lk(lc, _guide_luma(prev_f))
        if convention == "blender":
            vec[:, :, 0] = dx
            vec[:, :, 1] = -dy
        else:
            vec[:, :, 0] = dx
            vec[:, :, 1] = dy
    if next_f is not None:
        dx, dy = estimate_optical_flow_lk(lc, _guide_luma(next_f))
        if convention == "blender":
            vec[:, :, 2] = -dx
            vec[:, :, 3] = dy
        else:
            vec[:, :, 2] = dx
            vec[:, :, 3] = dy
    return np.ascontiguousarray(vec, dtype=np.float32)


# ---------------------------------------------------------------------------
# Pure NumPy reference implementation (exact mathematical parity with Metal)
# ---------------------------------------------------------------------------

def _calc_luma(rgb: np.ndarray) -> np.ndarray:
    return np.maximum(
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2],
        0.0,
    ).astype(np.float32)


def _safe_arr(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
    return np.where(np.isfinite(arr), arr, np.float32(fill)).astype(np.float32, copy=False)


def _rgb_to_ycocg(c: np.ndarray) -> np.ndarray:
    co = c[..., 0] - c[..., 2]
    t = c[..., 2] + 0.5 * co
    cg = c[..., 1] - t
    y = t + 0.5 * cg
    return np.stack([y, co, cg], axis=-1)


def _ycocg_to_rgb(ycc: np.ndarray) -> np.ndarray:
    t = ycc[..., 0] - 0.5 * ycc[..., 2]
    g = ycc[..., 2] + t
    b = t - 0.5 * ycc[..., 1]
    r = b + ycc[..., 1]
    return np.stack([r, g, b], axis=-1)


def _log_compress(c: np.ndarray, knee: float) -> np.ndarray:
    inv_k = np.float32(1.0 / max(knee, 1e-4))
    return np.copysign(np.log1p(np.abs(c) * inv_k), c).astype(np.float32)


def _log_decompress(c: np.ndarray, knee: float) -> np.ndarray:
    k = np.float32(max(knee, 1e-4))
    return np.copysign(k * np.expm1(np.minimum(np.abs(c), np.float32(16.0))), c).astype(np.float32)


def _tonemap_fwd(c: np.ndarray, mode: int, knee: float) -> np.ndarray:
    k = np.float32(max(knee, 1e-4))
    if mode == 1:  # reinhard
        l = _calc_luma(c)[..., None]
        return c / (np.float32(1.0) + l / k)
    if mode == 2:  # log
        return _log_compress(c, knee)
    return c


def _tonemap_inv(c: np.ndarray, mode: int, knee: float) -> np.ndarray:
    k = np.float32(max(knee, 1e-4))
    if mode == 1:  # reinhard
        l = _calc_luma(c)[..., None]
        return c / np.maximum(np.float32(1.0) - l / k, np.float32(1e-5))
    if mode == 2:  # log
        return _log_decompress(c, knee)
    return c


def _smoothstep01(t: np.ndarray) -> np.ndarray:
    u = np.clip(t, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    return (u * u * (np.float32(3.0) - np.float32(2.0) * u)).astype(np.float32)


def _karis_weight(c: np.ndarray, knee: float) -> np.ndarray:
    k = np.float32(max(knee, 1e-4))
    return (np.float32(1.0) / (np.float32(1.0) + _calc_luma(c) / k)).astype(np.float32)


def _firefly_huber_weight(c: np.ndarray, l_mu: np.ndarray, knee: float) -> np.ndarray:
    """Unbiased extreme-firefly damper matching Metal firefly_huber_weight()."""
    l = _calc_luma(c)
    thresh = np.maximum(
        np.float32(max(knee, 1e-4) * 8.0),
        np.float32(12.0) * np.maximum(l_mu, np.float32(0.25)),
    )
    denom = np.maximum(thresh, np.float32(1.0))
    return np.where(l <= thresh, np.float32(1.0), np.float32(1.0) / (np.float32(1.0) + np.maximum(l - thresh, np.float32(0.0)) / denom)).astype(np.float32)


def _box_blur_2d_f64(img: np.ndarray, radius: int) -> np.ndarray:
    """Float64 separable box blur using cumulative sums (prevents float32 drift on HDR frames)."""
    h, w = img.shape
    if radius <= 0 or h == 0 or w == 0:
        return img.astype(np.float64, copy=False)
    ry = min(radius, max(h - 1, 0))
    rx = min(radius, max(w - 1, 0))
    arr = np.asarray(img, dtype=np.float64)
    if ry > 0:
        ky = 2 * ry + 1
        py = np.pad(arr, ((ry, ry), (0, 0)), mode="reflect")
        csy = np.cumsum(np.pad(py, ((1, 0), (0, 0)), mode="constant"), axis=0)
        arr = (csy[ky:, :] - csy[:-ky, :]) / float(ky)
    if rx > 0:
        kx = 2 * rx + 1
        px = np.pad(arr, ((0, 0), (rx, rx)), mode="reflect")
        csx = np.cumsum(np.pad(px, ((0, 0), (1, 0)), mode="constant"), axis=1)
        arr = (csx[:, kx:] - csx[:, :-kx]) / float(kx)
    return arr


def _apply_local_energy_preserve(
    out_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    blur_radius: int = 16,
    ratio_min: float = 0.92,
    ratio_max: float = 1.12,
) -> tuple[np.ndarray, dict[str, float]]:
    """Low-frequency local luminance renormalization against an unbiased reference frame.

    Uses a 2-pass separable float64 box blur (effective ~4*r+1 quasi-Gaussian support;
    r=16 => 65x65) with achromatic scaling so hue/saturation stay exact and per-pixel MC
    noise is not reintroduced. Excludes stochastic single-pixel HDR super-fireflies.
    """
    neutral = {"ratio_mean": 1.0, "ratio_min": 1.0, "ratio_max": 1.0}
    r_use = int(max(blur_radius, 0))
    if r_use <= 0 or out_rgb.size == 0:
        return out_rgb, neutral

    fin = np.all(np.isfinite(ref_rgb), axis=-1) & np.all(np.isfinite(out_rgb), axis=-1)
    l_ref = _calc_luma(np.maximum(_safe_arr(ref_rgb, 0.0), np.float32(0.0)))
    l_out = _calc_luma(np.maximum(_safe_arr(out_rgb, 0.0), np.float32(0.0)))

    # Exclude extreme stochastic fireflies from ratio estimation (never blocks real HDR emitters
    # where l_ref and l_out agree, nor dim high-variance volumetric haze).
    is_ff = (l_ref > np.float32(1e4)) | (
        (l_ref > np.float32(32.0)) & (l_ref > np.float32(12.0) * np.maximum(l_out, np.float32(0.1)))
    )
    valid_mask = fin & (~is_ff)
    if not np.any(valid_mask):
        return out_rgb, neutral

    pos = l_out[valid_mask & (l_out > np.float32(1e-4))]
    if pos.size == 0:
        return out_rgb, neutral
    scale = float(np.median(pos))
    eps = max(1e-5, min(2e-3, 0.005 * scale))

    v_f64 = valid_mask.astype(np.float64)
    # Two-pass separable box blur => smooth tent/quasi-Gaussian kernel without axis box artifacts.
    e_ref = _box_blur_2d_f64(_box_blur_2d_f64(l_ref.astype(np.float64) * v_f64, r_use), r_use)
    e_out = _box_blur_2d_f64(_box_blur_2d_f64(l_out.astype(np.float64) * v_f64, r_use), r_use)
    w_val = _box_blur_2d_f64(_box_blur_2d_f64(v_f64, r_use), r_use)

    inv_w = 1.0 / np.maximum(w_val, 1e-6)
    mu_ref = np.maximum(e_ref * inv_w, 0.0)
    mu_out = np.maximum(e_out * inv_w, 0.0)

    r_raw = (mu_ref + eps) / (mu_out + eps)
    r_clamped = np.clip(r_raw, float(ratio_min), float(ratio_max))
    conf = np.clip(w_val, 0.0, 1.0) * (mu_out / (mu_out + eps))
    ratio = (1.0 + conf * (r_clamped - 1.0)).astype(np.float32)

    scaled = np.where(np.isfinite(out_rgb), out_rgb * ratio[..., None], out_rgb).astype(np.float32)
    stats = {
        "ratio_mean": float(np.mean(ratio)),
        "ratio_min": float(np.min(ratio)),
        "ratio_max": float(np.max(ratio)),
    }
    return scaled, stats


def _is_sky_depth(z: np.ndarray) -> np.ndarray:
    return (~np.isfinite(z)) | (z <= 0.0) | (z >= 1e9)


def _sample_bilinear_nd(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    ix = np.floor(u).astype(np.int32)
    iy = np.floor(v).astype(np.int32)
    fx = (u - ix).astype(np.float32)
    fy = (v - iy).astype(np.float32)
    x0 = np.clip(ix, 0, w - 1)
    x1 = np.clip(ix + 1, 0, w - 1)
    y0 = np.clip(iy, 0, h - 1)
    y1 = np.clip(iy + 1, 0, h - 1)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    if arr.ndim == 3:
        w00 = w00[..., None]
        w10 = w10[..., None]
        w01 = w01[..., None]
        w11 = w11[..., None]
    return arr[y0, x0] * w00 + arr[y0, x1] * w10 + arr[y1, x0] * w01 + arr[y1, x1] * w11


def _sample_catmull_rom_clamped(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """4x4 Catmull-Rom bicubic strictly clamped to the inner 2x2 min/max footprint."""
    h, w = arr.shape[:2]
    ix = np.floor(u).astype(np.int32)
    iy = np.floor(v).astype(np.int32)
    fx = (u - ix).astype(np.float32)
    fy = (v - iy).astype(np.float32)

    fx2 = fx * fx
    fx3 = fx2 * fx
    wx = (
        (-0.5 * fx + fx2 - 0.5 * fx3)[..., None],
        (1.0 - 2.5 * fx2 + 1.5 * fx3)[..., None],
        (0.5 * fx + 2.0 * fx2 - 1.5 * fx3)[..., None],
        (-0.5 * fx2 + 0.5 * fx3)[..., None],
    )
    fy2 = fy * fy
    fy3 = fy2 * fy
    wy = (
        (-0.5 * fy + fy2 - 0.5 * fy3)[..., None],
        (1.0 - 2.5 * fy2 + 1.5 * fy3)[..., None],
        (0.5 * fy + 2.0 * fy2 - 1.5 * fy3)[..., None],
        (-0.5 * fy2 + 0.5 * fy3)[..., None],
    )

    xs = [np.clip(ix + i - 1, 0, w - 1) for i in range(4)]
    ys = [np.clip(iy + j - 1, 0, h - 1) for j in range(4)]

    out = np.zeros((h, w, arr.shape[2]), dtype=np.float32)
    c00 = arr[ys[1], xs[1]]
    c10 = arr[ys[1], xs[2]]
    c01 = arr[ys[2], xs[1]]
    c11 = arr[ys[2], xs[2]]
    min2 = np.minimum(np.minimum(c00, c10), np.minimum(c01, c11))
    max2 = np.maximum(np.maximum(c00, c10), np.maximum(c01, c11))

    for j in range(4):
        yj = ys[j]
        row = (
            arr[yj, xs[0]] * wx[0]
            + arr[yj, xs[1]] * wx[1]
            + arr[yj, xs[2]] * wx[2]
            + arr[yj, xs[3]] * wx[3]
        )
        out += row * wy[j]
    return np.clip(out, min2, max2)


def _decode_motion_field(
    vec: np.ndarray,
    direction: int,
    convention: int,
    scale: float,
) -> np.ndarray:
    if convention == 0:  # blender top-down EXR
        if direction < 0:
            mv = np.stack([vec[..., 0], -vec[..., 1]], axis=-1)
        else:
            mv = np.stack([-vec[..., 2], vec[..., 3]], axis=-1)
    else:  # raw direct pixel deltas
        if direction < 0:
            mv = vec[..., :2]
        else:
            mv = vec[..., 2:4]
    mv = np.where(np.isfinite(mv), mv, np.float32(0.0)).astype(np.float32)
    return mv * np.float32(scale)


@dataclass
class DenoiseConfig:
    mode: str = "hybrid"
    radius: int = 2
    vector_convention: int = 0   # 0=blender, 1=raw
    vector_scale: float = 1.0
    interp_mode: int = 0         # 0=catmull-rom, 1=bilinear
    tonemap_mode: int = 1        # 0=none, 1=reinhard, 2=log, 3=karis
    tonemap_knee: float = 1.0
    stat_knee: float = 1.0
    demodulate: bool = True
    demod_eps: float = 0.05
    temporal_sigma: float = 2.0
    fb_abs_thresh: float = 1.25
    fb_rel_thresh: float = 0.03
    normal_power: float = 8.0
    depth_thresh: float = 0.05
    albedo_thresh: float = 0.20
    gamma: float = 1.5
    sky_gamma: float = 1.0
    variance_reject: bool = True
    use_obj_id: bool = True
    sky_weight: float = 0.25
    volume_weight: float = 0.35
    reject_eps: float = 1e-4
    # V4 energy-preservation, glossy/streak, and smooth-SSS controls:
    energy_preserve: bool = True
    oidn_energy_preserve: bool = True
    energy_blur_radius: int = 16
    energy_ratio_min: float = 0.92
    energy_ratio_max: float = 1.12
    oidn_energy_ratio_min: float = 0.94
    oidn_energy_ratio_max: float = 1.08
    firefly_gamma: float = 6.0
    gloss_protect: bool = True
    gloss_rough_thresh: float = 0.25
    gloss_gamma: float = 1.0
    gloss_weight_cut: float = 0.70
    rough_thresh: float = 0.18
    streak_speed_thresh: float = 4.0
    streak_contrast: float = 2.5
    smooth_sss_protect: bool = True
    sss_smooth_weight: float = 0.55


def _demod_frame_rgba(frame: FrameData, do_demod: bool, eps: float) -> np.ndarray:
    rgba = np.empty_like(frame.color, dtype=np.float32)
    rgb = _safe_arr(frame.color[:, :, :3], 0.0)
    if do_demod and frame.albedo_demod is not None:
        denom = np.maximum(_safe_arr(frame.albedo_demod, 0.0), 0.0) + np.float32(eps)
        rgba[:, :, :3] = rgb / denom
    else:
        rgba[:, :, :3] = rgb
    rgba[:, :, 3] = _safe_arr(frame.color[:, :, 3], 1.0)
    return rgba


def _compute_center_aux_masks(
    fc: FrameData,
    pclass: np.ndarray,
    has_depth: bool,
    has_albedo: bool,
    has_normal: bool,
    has_roughness: bool,
    has_spec_luma: bool,
    cfg: DenoiseConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gloss_t [0..1] and smooth_surf [0..1] matching Metal init_center_accum."""
    h, w = fc.height, fc.width
    is_surf = pclass == 0
    is_pre_oidn = cfg.mode == "pre-oidn"

    gloss_t = np.zeros((h, w), dtype=np.float32)
    if cfg.gloss_protect and has_roughness and fc.roughness is not None:
        rt = np.clip(_safe_arr(fc.roughness, 1.0), np.float32(0.0), np.float32(1.0))
        r_fac = _smoothstep01(
            (np.float32(cfg.gloss_rough_thresh) - rt) / np.float32(max(cfg.gloss_rough_thresh, 1e-3))
        )
        if has_spec_luma and fc.specular_albedo is not None:
            sl = _calc_luma(np.maximum(_safe_arr(fc.specular_albedo, 0.0), np.float32(0.0)))
            s_fac = np.clip((sl - np.float32(0.015)) / np.float32(0.085), np.float32(0.0), np.float32(1.0))
        else:
            s_fac = np.ones((h, w), dtype=np.float32)
        gloss_t = np.where(is_surf, r_fac * s_fac, np.float32(0.0)).astype(np.float32)

    smooth_surf = np.zeros((h, w), dtype=np.float32)
    if cfg.smooth_sss_protect and is_pre_oidn and (has_albedo or has_normal):
        if has_roughness and fc.roughness is not None:
            rt = np.clip(_safe_arr(fc.roughness, 1.0), np.float32(0.0), np.float32(1.0))
            r_smooth = np.clip((rt - np.float32(0.30)) / np.float32(0.20), np.float32(0.0), np.float32(1.0))
        else:
            r_smooth = np.ones((h, w), dtype=np.float32)

        f_alb = np.ones((h, w), dtype=np.float32)
        if has_albedo and fc.albedo_demod is not None:
            ac = np.maximum(_safe_arr(fc.albedo_demod, 0.0), np.float32(0.0))
            alc = _calc_luma(ac) + np.float32(0.15)
            ap = np.pad(ac, ((1, 1), (1, 1), (0, 0)), mode="edge")
            ag = np.zeros((h, w), dtype=np.float32)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                an = ap[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w, :]
                ag = np.maximum(ag, np.linalg.norm(an - ac, axis=-1) / alc)
            f_alb = np.clip((np.float32(0.10) - ag) / np.float32(0.06), np.float32(0.0), np.float32(1.0))

        f_nrm = np.ones((h, w), dtype=np.float32)
        if has_normal and fc.normal is not None:
            nc = _safe_arr(fc.normal, 0.0)
            lnc = np.linalg.norm(nc, axis=-1)
            ncu = nc / np.maximum(lnc[..., None], np.float32(1e-8))
            npad = np.pad(nc, ((1, 1), (1, 1), (0, 0)), mode="edge")
            nd = np.ones((h, w), dtype=np.float32)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nn = npad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w, :]
                lnn = np.linalg.norm(nn, axis=-1)
                nnu = nn / np.maximum(lnn[..., None], np.float32(1e-8))
                d = np.where(lnn > 1e-3, np.sum(nnu * ncu, axis=-1), np.float32(0.0))
                nd = np.minimum(nd, d)
            f_nrm = np.where(
                lnc > 1e-3,
                np.clip((nd - np.float32(0.85)) / np.float32(0.10), np.float32(0.0), np.float32(1.0)),
                np.float32(0.0),
            )

        f_z = np.ones((h, w), dtype=np.float32)
        if has_depth and fc.depth is not None:
            zc = fc.depth
            zdenom = np.maximum(zc, np.float32(1e-3))
            zpad = np.pad(zc, ((1, 1), (1, 1)), mode="edge")
            zg = np.zeros((h, w), dtype=np.float32)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                zn = zpad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                dz = np.where(_is_sky_depth(zn), np.float32(1.0), np.abs(zn - zc) / zdenom)
                zg = np.maximum(zg, dz)
            f_z = np.clip((np.float32(0.05) - zg) / np.float32(0.03), np.float32(0.0), np.float32(1.0))

        smooth_surf = np.where(is_surf, r_smooth * f_alb * f_nrm * f_z, np.float32(0.0)).astype(np.float32)

    return gloss_t, smooth_surf


def numpy_denoise_frame(
    window: list[FrameData],
    center_idx: int,
    cfg: DenoiseConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    t0 = time.perf_counter()
    fc = window[center_idx]
    h, w = fc.height, fc.width
    total_neighbors = len(window) - 1
    is_pre_oidn = cfg.mode == "pre-oidn"
    unbias_pre = cfg.energy_preserve and is_pre_oidn

    has_vector = all(f.vector is not None for f in window)
    has_bwd = all(f.bwd_motion is not None for f in window)
    has_depth = all(f.depth is not None for f in window)
    has_albedo = all(f.albedo_demod is not None for f in window)
    has_normal = all(f.normal is not None for f in window)
    has_obj_id = all(f.obj_id is not None for f in window)
    has_roughness = all(f.roughness is not None for f in window)
    has_spec_luma = fc.specular_albedo is not None
    do_demod = cfg.demodulate and has_albedo

    c0_rgba = _demod_frame_rgba(fc, do_demod, cfg.demod_eps)
    c0_rgb = c0_rgba[:, :, :3]
    c0_a = c0_rgba[:, :, 3]
    l0 = _calc_luma(c0_rgb)

    # 3x3 spatial mean & std in log-compressed YCoCg + 3x3 mean linear demodulated luma.
    ycc0 = _rgb_to_ycocg(_log_compress(c0_rgb, cfg.stat_knee))
    ypad = np.pad(ycc0, ((1, 1), (1, 1), (0, 0)), mode="edge")
    lpad = np.pad(l0, ((1, 1), (1, 1)), mode="edge")
    m1 = np.zeros_like(ycc0, dtype=np.float32)
    m2 = np.zeros_like(ycc0, dtype=np.float32)
    l_sum = np.zeros_like(l0, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            sl = ypad[dy : dy + h, dx : dx + w, :]
            m1 += sl
            m2 += sl * sl
            l_sum += lpad[dy : dy + h, dx : dx + w]
    mu = m1 / np.float32(9.0)
    sig = np.maximum(np.sqrt(np.maximum(m2 / np.float32(9.0) - mu * mu, 0.0)), np.float32(1e-4))
    l_mu = l_sum / np.float32(9.0)

    # Pixel classification: 0=surface, 1=volume/no-normal, 2=sky.
    pclass = np.zeros((h, w), dtype=np.uint8)
    slope_slack = np.zeros((h, w), dtype=np.float32)
    if has_depth:
        zc = fc.depth
        assert zc is not None
        sky_z = _is_sky_depth(zc)
        pclass[sky_z] = 2
        zpad = np.pad(zc, ((1, 1), (1, 1)), mode="edge")
        zl, zr = zpad[1:-1, :-2], zpad[1:-1, 2:]
        zu, zd = zpad[:-2, 1:-1], zpad[2:, 1:-1]
        dl = np.where(_is_sky_depth(zl), np.float32(1e30), np.abs(zc - zl))
        dr = np.where(_is_sky_depth(zr), np.float32(1e30), np.abs(zr - zc))
        du = np.where(_is_sky_depth(zu), np.float32(1e30), np.abs(zc - zu))
        dd = np.where(_is_sky_depth(zd), np.float32(1e30), np.abs(zd - zc))
        dzx = np.minimum(dl, dr)
        dzy = np.minimum(du, dd)
        dzx = np.where(dzx > 1e20, np.float32(0.0), dzx)
        dzy = np.where(dzy > 1e20, np.float32(0.0), dzy)
        slope_slack = np.where(
            sky_z,
            np.float32(0.0),
            np.minimum(np.sqrt(dzx * dzx + dzy * dzy) * np.float32(1.5), np.float32(0.15) * np.maximum(zc, 0.0)),
        )
    if has_normal:
        nt_raw = _safe_arr(fc.normal, 0.0)
        lt = np.linalg.norm(nt_raw, axis=-1)
        no_norm = (pclass < 2) & (lt < 1e-3)
        pclass[no_norm] = 1 if has_depth else 2
    else:
        nt_raw = None
        lt = None

    is_sky_t = pclass == 2
    is_vol_t = pclass == 1
    surf_mask = (~is_sky_t) & (~is_vol_t)

    gloss_t, smooth_surf = _compute_center_aux_masks(
        fc, pclass, has_depth, has_albedo, has_normal, has_roughness, has_spec_luma, cfg
    )
    use_nearest_mask = cfg.smooth_sss_protect and is_pre_oidn and np.any(smooth_surf > 0.5)
    nearest_px = smooth_surf > 0.5

    if cfg.tonemap_mode == 3:  # karis (debiased Huber firefly guard when energy_preserve in pre-oidn)
        w0 = _firefly_huber_weight(c0_rgb, l_mu, cfg.tonemap_knee) if unbias_pre else _karis_weight(c0_rgb, cfg.tonemap_knee)
        accum_rgb = c0_rgb * w0[..., None]
    else:
        w0 = np.ones((h, w), dtype=np.float32)
        accum_rgb = _tonemap_fwd(c0_rgb, cfg.tonemap_mode, cfg.tonemap_knee).copy()

    accum_a = c0_a * w0
    accum_w = w0.copy()
    accum_gw = np.ones((h, w), dtype=np.float32)
    accum_gw2 = np.ones((h, w), dtype=np.float32)
    accum_rej = np.zeros((h, w), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    g_base = np.where(is_sky_t, np.float32(cfg.sky_gamma), np.float32(cfg.gamma))
    g_gloss_lo = np.minimum(g_base, np.float32(cfg.gloss_gamma))
    g_eff = np.where((gloss_t > 0.0) & (~is_sky_t), g_base * (1.0 - gloss_t) + g_gloss_lo * gloss_t, g_base).astype(np.float32)
    if unbias_pre:
        g_hi_clip = np.maximum(np.float32(cfg.firefly_gamma), g_base)
        g_clip = np.where(is_sky_t, np.float32(cfg.sky_gamma), g_hi_clip * (1.0 - gloss_t) + g_gloss_lo * gloss_t).astype(np.float32)
        g_hi_var = np.maximum(g_base * np.float32(1.4), np.float32(3.5))
        g_var = np.where(is_sky_t, np.float32(cfg.sky_gamma), g_hi_var * (1.0 - gloss_t) + g_gloss_lo * gloss_t).astype(np.float32)
    else:
        g_clip = g_eff
        g_var = g_eff
    inv_sig = np.float32(1.0) / np.maximum(sig, np.float32(1e-5))
    bg_cv = sig[:, :, 0] / np.maximum(np.abs(mu[:, :, 0]) + np.float32(0.08), np.float32(0.08))
    # Oriented 1-px bright line/streak mask on center frame (matches Metal is_oriented_bright_streak).
    l_hi = np.float32(0.65) * l0
    l_lo = np.float32(0.35) * l0
    lu, ld = lpad[:-2, 1:-1], lpad[2:, 1:-1]
    ll, lr = lpad[1:-1, :-2], lpad[1:-1, 2:]
    lul, ldr = lpad[:-2, :-2], lpad[2:, 2:]
    lur, ldl = lpad[:-2, 2:], lpad[2:, :-2]
    center_is_streak = (
        ((np.minimum(lu, ld) >= l_hi) & (np.maximum(ll, lr) <= l_lo))
        | ((np.minimum(ll, lr) >= l_hi) & (np.maximum(lu, ld) <= l_lo))
        | ((np.minimum(lul, ldr) >= l_hi) & (np.maximum(lur, ldl) <= l_lo))
        | ((np.minimum(lur, ldl) >= l_hi) & (np.maximum(lul, ldr) <= l_lo))
    )

    at_safe = np.maximum(_safe_arr(fc.albedo_demod, 0.0), 0.0) if has_albedo else None
    rt_safe = np.clip(_safe_arr(fc.roughness, 1.0), np.float32(0.0), np.float32(1.0)) if (has_roughness and fc.roughness is not None) else None
    nt_unit = (nt_raw / np.maximum(lt[..., None], np.float32(1e-8))) if (has_normal and nt_raw is not None and lt is not None) else None
    w_smooth_map = (
        (np.float32(1.0) - smooth_surf + smooth_surf * np.float32(cfg.sss_smooth_weight)).astype(np.float32)
        if (cfg.smooth_sss_protect and is_pre_oidn)
        else np.ones((h, w), dtype=np.float32)
    )

    for direction in (-1, +1):
        u = grid_x.copy()
        v = grid_y.copy()
        fb_norm_max = np.zeros((h, w), dtype=np.float32)
        valid = np.ones((h, w), dtype=bool)
        step = 1
        idx = center_idx + direction
        while 0 <= idx < len(window):
            f_src = window[idx - direction]
            f_dst = window[idx]
            dt = idx - center_idx
            adt = abs(float(dt))

            # --- Chain motion vector ---
            if has_vector:
                mv_field_src = _decode_motion_field(f_src.vector, direction, cfg.vector_convention, cfg.vector_scale)
                if step == 1:
                    mv = mv_field_src
                else:
                    mv = _sample_bilinear_nd(mv_field_src, u, v)

                if direction < 0 and has_bwd and np.any(is_sky_t):
                    bm_src = _safe_arr(f_src.bwd_motion, 0.0)
                    bm = bm_src if step == 1 else _sample_bilinear_nd(bm_src, u, v)
                    sky_mv = (
                        np.stack([bm[..., 0], -bm[..., 1]], axis=-1)
                        if cfg.vector_convention == 0
                        else bm[..., :2]
                    ) * np.float32(cfg.vector_scale)
                    mv = np.where(is_sky_t[..., None], sky_mv, mv)

                nu = u + mv[..., 0]
                nv = v + mv[..., 1]
                inb = (
                    valid
                    & np.isfinite(nu)
                    & np.isfinite(nv)
                    & (nu >= -0.5)
                    & (nv >= -0.5)
                    & (nu <= w - 0.5)
                    & (nv <= h - 0.5)
                )
                u = np.clip(np.where(inb, nu, 0.0), 0.0, w - 1.0).astype(np.float32)
                v = np.clip(np.where(inb, nv, 0.0), 0.0, h - 1.0).astype(np.float32)

                mv_field_ret = _decode_motion_field(f_dst.vector, -direction, cfg.vector_convention, cfg.vector_scale)
                mv_ret = _sample_bilinear_nd(mv_field_ret, u, v)
                fb_err = np.linalg.norm(mv + mv_ret, axis=-1)
                speed = np.maximum(np.linalg.norm(mv, axis=-1), np.linalg.norm(mv_ret, axis=-1))
                sigma_fb = np.maximum(cfg.fb_abs_thresh + cfg.fb_rel_thresh * speed, np.float32(1e-3))
                step_err_norm = np.where(is_sky_t, np.float32(0.0), fb_err / sigma_fb)
                valid = inb & (is_sky_t | (step_err_norm <= 3.5))
                fb_norm_max = np.maximum(fb_norm_max, step_err_norm)
            elif direction < 0 and has_bwd:
                bm_src = _safe_arr(f_src.bwd_motion, 0.0)
                bm = bm_src if step == 1 else _sample_bilinear_nd(bm_src, u, v)
                mv = (
                    np.stack([bm[..., 0], -bm[..., 1]], axis=-1)
                    if cfg.vector_convention == 0
                    else bm[..., :2]
                ) * np.float32(cfg.vector_scale)
                nu = u + mv[..., 0]
                nv = v + mv[..., 1]
                inb = (
                    valid
                    & np.isfinite(nu)
                    & np.isfinite(nv)
                    & (nu >= -0.5)
                    & (nv >= -0.5)
                    & (nu <= w - 0.5)
                    & (nv <= h - 0.5)
                )
                u = np.clip(np.where(inb, nu, 0.0), 0.0, w - 1.0).astype(np.float32)
                v = np.clip(np.where(inb, nv, 0.0), 0.0, h - 1.0).astype(np.float32)
                valid = inb
            elif has_bwd:
                # Only backward denoising motion exists: skip forward neighbors cleanly.
                valid = np.zeros((h, w), dtype=bool)

            # --- 1. Temporal + FB weight ---
            w_dt = np.float32(math.exp(-0.5 * (adt / max(cfg.temporal_sigma, 1e-3)) ** 2))
            w_fb = np.exp(-0.5 * fb_norm_max * fb_norm_max).astype(np.float32)
            active = valid.copy()

            # --- 2. Object ID exact match ---
            if cfg.use_obj_id and has_obj_id:
                nx = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
                ny = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
                id_match = np.abs(np.rint(fc.obj_id) - np.rint(f_dst.obj_id[ny, nx])) <= 0.25
                active &= is_sky_t | id_match

            # --- 3. Depth disocclusion check (sentinel-safe 2x2 corners) ---
            w_depth = np.ones((h, w), dtype=np.float32)
            if has_depth:
                zn = f_dst.depth
                ix = np.floor(u).astype(np.int32)
                iy = np.floor(v).astype(np.int32)
                fx = (u - ix).astype(np.float32)
                fy = (v - iy).astype(np.float32)
                x0, x1 = np.clip(ix, 0, w - 1), np.clip(ix + 1, 0, w - 1)
                y0, y1 = np.clip(iy, 0, h - 1), np.clip(iy + 1, 0, h - 1)
                cw = (
                    (1.0 - fx) * (1.0 - fy),
                    fx * (1.0 - fy),
                    (1.0 - fx) * fy,
                    fx * fy,
                )
                cz = (zn[y0, x0], zn[y0, x1], zn[y1, x0], zn[y1, x1])
                sky_frac = np.zeros((h, w), dtype=np.float32)
                z_sum = np.zeros((h, w), dtype=np.float32)
                z_w = np.zeros((h, w), dtype=np.float32)
                for wk, zk in zip(cw, cz):
                    sk = _is_sky_depth(zk)
                    sky_frac += np.where(sk, wk, np.float32(0.0))
                    z_sum += np.where(sk, np.float32(0.0), zk * wk)
                    z_w += np.where(sk, np.float32(0.0), wk)

                sky_ok = sky_frac >= 0.99
                surf_ok = (sky_frac <= 0.5) & (z_w >= 1e-4)
                active &= np.where(is_sky_t, sky_ok, surf_ok)

                z_src = z_sum / np.maximum(z_w, np.float32(1e-4))
                z_exp = fc.depth.copy()
                used_delta = False
                if dt == -1 and has_bwd:
                    dz_pre = fc.bwd_motion[:, :, 2]
                    fin_dz = np.isfinite(dz_pre)
                    z_exp = np.where(fin_dz, z_exp + np.where(fin_dz, dz_pre, 0.0), z_exp)
                    used_delta = True
                dt_scale = np.float32(1.0 if used_delta else math.sqrt(adt))
                z_tol = np.maximum(
                    cfg.depth_thresh * dt_scale * np.maximum(np.minimum(np.abs(z_exp), z_src), np.float32(1e-3))
                    + slope_slack,
                    np.float32(1e-4),
                )
                dz = np.abs(z_src - z_exp)
                active &= is_sky_t | (dz <= 3.0 * z_tol)
                w_depth = np.where(is_sky_t, np.float32(1.0), np.exp(-0.5 * np.minimum(dz / z_tol, 10.0) ** 2)).astype(np.float32)

            # --- 4. Normal agreement ---
            w_norm = np.ones((h, w), dtype=np.float32)
            if has_normal and nt_unit is not None and lt is not None:
                nn = _sample_bilinear_nd(_safe_arr(f_dst.normal, 0.0), u, v)
                ln = np.linalg.norm(nn, axis=-1)
                both = (lt > 1e-3) & (ln > 1e-3)
                mismatch = (lt > 1e-3) != (ln > 1e-3)
                nn_unit = nn / np.maximum(ln[..., None], np.float32(1e-8))
                d = np.clip(np.sum(nt_unit * nn_unit, axis=-1), 0.0, 1.0)
                active &= is_sky_t | ((~mismatch) & ((~both) | (d >= 0.1)))
                w_norm = np.where(
                    both & (~is_sky_t),
                    np.power(np.maximum(d, np.float32(1e-6)), np.float32(cfg.normal_power)),
                    np.float32(1.0),
                ).astype(np.float32)

            # --- 5. Albedo consistency ---
            w_alb = np.ones((h, w), dtype=np.float32)
            if has_albedo and at_safe is not None:
                an = np.maximum(_sample_bilinear_nd(_safe_arr(f_dst.albedo_demod, 0.0), u, v), 0.0)
                denom = np.maximum(_calc_luma(at_safe), _calc_luma(an)) + np.float32(0.05)
                diff = np.linalg.norm(at_safe - an, axis=-1) / denom
                r = diff / np.float32(max(cfg.albedo_thresh, 1e-3))
                active &= (~surf_mask) | (r <= 3.5)
                w_alb = np.where(surf_mask, np.exp(-0.5 * np.minimum(r, 10.0) ** 2), np.float32(1.0)).astype(np.float32)

            # --- 5b. Roughness boundary consistency ---
            w_rough = np.ones((h, w), dtype=np.float32)
            if cfg.gloss_protect and has_roughness and rt_safe is not None and f_dst.roughness is not None:
                rn = np.clip(_sample_bilinear_nd(_safe_arr(f_dst.roughness, 0.0), u, v), np.float32(0.0), np.float32(1.0))
                dr = np.minimum(np.abs(rt_safe - rn) / np.float32(max(cfg.rough_thresh, 1e-3)), np.float32(10.0))
                w_rough = np.where(surf_mask, np.exp(-0.5 * dr * dr), np.float32(1.0)).astype(np.float32)

            # --- Sample demodulated neighbor color ---
            cn_rgba = _demod_frame_rgba(f_dst, do_demod, cfg.demod_eps)
            if cfg.interp_mode == 0:
                samp = _sample_catmull_rom_clamped(cn_rgba, u, v)
            else:
                samp = _sample_bilinear_nd(cn_rgba, u, v)
            if use_nearest_mask:
                nx = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
                ny = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
                samp = np.where(nearest_px[..., None], cn_rgba[ny, nx], samp)
            c_raw = samp[:, :, :3]
            c_lin = c_raw
            a_src = samp[:, :, 3]
            l_n_raw = _calc_luma(c_raw)

            # --- 6. Variance-guided neighborhood ray clipping in log-YCoCg ---
            ycc_n = _rgb_to_ycocg(_log_compress(c_raw, cfg.stat_knee))
            delta = ycc_n - mu
            raw_sigma = np.max(np.abs(delta) * inv_sig, axis=-1)
            max_rel_clip = raw_sigma / np.maximum(g_clip, np.float32(1e-4))
            clipped_mask = max_rel_clip > 1.0
            if np.any(clipped_mask):
                inv_r = np.where(clipped_mask, np.float32(1.0) / np.maximum(max_rel_clip, np.float32(1.0)), np.float32(1.0))
                ycc_c = mu + delta * inv_r[..., None]
                c_lin = np.where(clipped_mask[..., None], _log_decompress(_ycocg_to_rgb(ycc_c), cfg.stat_knee), c_raw)
            if cfg.variance_reject:
                max_rel_var = raw_sigma / np.maximum(g_var, np.float32(1e-4))
                excess = np.maximum(max_rel_var - np.float32(1.0), np.float32(0.0)) * g_var
                soft = np.maximum(g_var * np.float32(0.75), np.float32(0.5))
                w_var = np.exp(-0.5 * np.minimum(excess / soft, np.float32(10.0)) ** 2).astype(np.float32)
            else:
                w_var = np.ones((h, w), dtype=np.float32)

            # --- 6b. Glossy / puddle specular reflection guard ---
            disp = np.hypot(u - grid_x, v - grid_y).astype(np.float32)
            step_speed = disp / np.float32(max(adt, 1.0))
            w_gloss = np.ones((h, w), dtype=np.float32)
            gloss_active = (gloss_t > 1e-4) & surf_mask
            if np.any(gloss_active):
                l_max = np.maximum(l0, l_n_raw)
                rgb_rel = np.linalg.norm(c_raw - c0_rgb, axis=-1) / (l_max + np.float32(0.08))
                spec_sig_ex = np.maximum(raw_sigma - np.float32(0.6), np.float32(0.0)) / np.float32(0.55)
                spec_rgb_ex = np.maximum(rgb_rel - np.float32(0.35), np.float32(0.0)) / np.float32(0.22)
                spec_ex = np.minimum(np.maximum(spec_sig_ex, spec_rgb_ex) * gloss_t, np.float32(10.0))
                w_spec_col = np.exp(-0.5 * spec_ex * spec_ex).astype(np.float32)
                mot_fac = np.clip(disp / np.float32(2.0), np.float32(0.0), np.float32(1.0))
                w_spec_mot = np.maximum(np.float32(1.0) - gloss_t * np.float32(cfg.gloss_weight_cut) * mot_fac, np.float32(0.0))
                w_gloss = np.where(gloss_active, w_spec_mot * w_spec_col, np.float32(1.0)).astype(np.float32)

            # --- 6c. Thin fast bright/dark streak rejection (rain / sparks) ---
            w_streak = np.ones((h, w), dtype=np.float32)
            if cfg.streak_speed_thresh > 0.0 and cfg.streak_contrast > 1.0:
                sc = np.float32(cfg.streak_contrast)
                ref_hi = np.maximum(l0, l_mu)
                fast = step_speed > np.float32(cfg.streak_speed_thresh)
                if np.any(fast):
                    spd_fac = np.clip(
                        (step_speed - np.float32(cfg.streak_speed_thresh)) / np.float32(max(cfg.streak_speed_thresh, 1.0)),
                        np.float32(0.0),
                        np.float32(1.0),
                    )
                    n_spike = fast & (l_n_raw > sc * ref_hi + np.float32(0.08)) & (raw_sigma > np.float32(1.8))
                    if np.any(n_spike):
                        ratio_n = l_n_raw / np.maximum(ref_hi + np.float32(0.04), np.float32(1e-4))
                        ex_n = np.minimum(np.maximum(ratio_n - sc * np.float32(0.75), np.float32(0.0)) * spd_fac * np.float32(2.0), np.float32(10.0))
                        w_streak = np.where(n_spike, np.minimum(w_streak, np.exp(-0.5 * ex_n * ex_n)), w_streak)
                    c_spike = fast & (l0 > np.float32(1.8) * l_mu + np.float32(0.08)) & (l_n_raw * sc < l0)
                    if np.any(c_spike):
                        ratio_c = l0 / np.maximum(l_n_raw + np.float32(0.04), np.float32(1e-4))
                        ex_c = np.minimum(np.maximum(ratio_c - sc * np.float32(0.75), np.float32(0.0)) * spd_fac * np.float32(2.0), np.float32(10.0))
                        w_streak = np.where(c_spike, np.minimum(w_streak, np.exp(-0.5 * ex_c * ex_c)), w_streak)
                ori_streak = (~is_sky_t) & (l0 > sc * l_n_raw + np.float32(0.08)) & center_is_streak
                if np.any(ori_streak):
                    ratio_o = l0 / np.maximum(l_n_raw + np.float32(0.04), np.float32(1e-4))
                    ex_o = np.minimum(np.maximum(ratio_o - sc * np.float32(0.65), np.float32(0.0)) * np.float32(2.0), np.float32(10.0))
                    w_streak = np.where(ori_streak, np.minimum(w_streak, np.exp(-0.5 * ex_o * ex_o)), w_streak)
                rel_diff = np.abs(l_n_raw - l_mu) / (l_mu + np.float32(0.06))
                trans_streak = (raw_sigma > np.float32(2.2)) & (~is_sky_t) & (rel_diff > np.float32(0.28)) & (bg_cv < np.float32(0.22))
                if np.any(trans_streak):
                    ex_t = np.minimum((raw_sigma - np.float32(2.2)) / np.float32(0.6), np.float32(10.0))
                    w_streak = np.where(trans_streak, np.minimum(w_streak, np.exp(-0.5 * ex_t * ex_t)), w_streak)
                w_streak = w_streak.astype(np.float32)

            # --- 7. Conservative sky, volumetric & smooth-SSS weight ---
            tracked_sky = (direction < 0) and has_bwd
            sky_w = min(max(cfg.sky_weight * 2.0, cfg.sky_weight), 0.75) if tracked_sky else cfg.sky_weight
            w_class = np.where(is_sky_t, np.float32(sky_w), np.where(is_vol_t, np.float32(cfg.volume_weight), np.float32(1.0)))

            w_geom = w_dt * w_fb * w_depth * w_norm * w_alb * w_rough * w_var * w_gloss * w_streak * w_class * w_smooth_map
            keep = active & np.isfinite(w_geom) & (w_geom >= cfg.reject_eps)
            w_geom = np.where(keep, w_geom, np.float32(0.0))
            accum_rej += (~keep).astype(np.float32)

            if cfg.tonemap_mode == 3:  # karis (debiased Huber firefly guard when energy_preserve in pre-oidn)
                wk = _firefly_huber_weight(c_lin, l_mu, cfg.tonemap_knee) if unbias_pre else _karis_weight(c_lin, cfg.tonemap_knee)
                w_acc = w_geom * wk
                c_acc = c_lin * w_acc[..., None]
            else:
                w_acc = w_geom
                c_acc = _tonemap_fwd(c_lin, cfg.tonemap_mode, cfg.tonemap_knee) * w_acc[..., None]

            accum_rgb += c_acc
            accum_a += a_src * w_acc
            accum_w += w_acc
            accum_gw += w_geom
            accum_gw2 += w_geom * w_geom

            idx += direction
            step += 1

    # --- Finalize ---
    good_w = np.isfinite(accum_w) & (accum_w > 1e-8)
    avg = accum_rgb / np.maximum(accum_w[..., None], np.float32(1e-8))
    if cfg.tonemap_mode != 3:
        avg = _tonemap_inv(avg, cfg.tonemap_mode, cfg.tonemap_knee)
    if do_demod and fc.albedo_demod is not None:
        denom = np.maximum(_safe_arr(fc.albedo_demod, 0.0), 0.0) + np.float32(cfg.demod_eps)
        avg = avg * denom
    out_rgb = np.where(good_w[..., None] & np.isfinite(avg), avg, fc.color[:, :, :3])

    t_ep0 = time.perf_counter()
    ep_stats = {"ratio_mean": 1.0, "ratio_min": 1.0, "ratio_max": 1.0}
    if cfg.energy_preserve and total_neighbors > 0:
        out_rgb, ep_stats = _apply_local_energy_preserve(
            out_rgb,
            fc.color[:, :, :3],
            blur_radius=cfg.energy_blur_radius,
            ratio_min=cfg.energy_ratio_min,
            ratio_max=cfg.energy_ratio_max,
        )
    ep_ms = (time.perf_counter() - t_ep0) * 1000.0

    avg_a = accum_a / np.maximum(accum_w, np.float32(1e-8))
    out_a = np.where(good_w & np.isfinite(avg_a), avg_a, fc.color[:, :, 3])
    out_rgba = np.ascontiguousarray(np.concatenate([out_rgb, out_a[..., None]], axis=-1), dtype=np.float32)

    ess = ((accum_gw * accum_gw) / np.maximum(accum_gw2, np.float32(1e-8))).astype(np.float32)
    if total_neighbors > 0:
        meanw = ((accum_gw - 1.0) / np.float32(total_neighbors)).astype(np.float32)
        rej = (accum_rej / np.float32(total_neighbors)).astype(np.float32)
    else:
        meanw = np.zeros((h, w), dtype=np.float32)
        rej = np.zeros((h, w), dtype=np.float32)

    t_m0 = time.perf_counter()
    sky_frac = float(np.mean(is_sky_t))
    vol_frac = float(np.mean(is_vol_t))
    gloss_frac = float(np.mean(gloss_t > 0.1))
    sss_frac = float(np.mean(smooth_surf > 0.5))
    meta_ms = (time.perf_counter() - t_m0) * 1000.0
    wall_ms = (time.perf_counter() - t0) * 1000.0
    extra = {
        "wall_ms": wall_ms,
        "prep_ms": 0.0,
        "upload_ms": 0.0,
        "dispatch_ms": max(0.0, wall_ms - ep_ms - meta_ms),
        "gpu_ms": 0.0,
        "ep_ms": ep_ms,
        "meta_ms": meta_ms,
        "sky_fraction": sky_frac,
        "volume_fraction": vol_frac,
        "gloss_fraction": gloss_frac,
        "smooth_sss_fraction": sss_frac,
        "energy_ratio_mean": ep_stats["ratio_mean"],
        "energy_ratio_min": ep_stats["ratio_min"],
        "energy_ratio_max": ep_stats["ratio_max"],
    }
    return out_rgba, ess, meanw, rej, extra


# ---------------------------------------------------------------------------
# Native Metal compute backend via ctypes (libtemporal_warp.dylib)
# ---------------------------------------------------------------------------

class _CTWParams(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("dt", ctypes.c_int32),
        ("step_index", ctypes.c_int32),
        ("direction", ctypes.c_int32),
        ("vector_convention", ctypes.c_int32),
        ("interp_mode", ctypes.c_int32),
        ("tonemap_mode", ctypes.c_int32),
        ("demodulate", ctypes.c_int32),
        ("variance_reject", ctypes.c_int32),
        ("has_vector", ctypes.c_int32),
        ("has_bwd_motion", ctypes.c_int32),
        ("has_depth", ctypes.c_int32),
        ("has_albedo", ctypes.c_int32),
        ("has_normal", ctypes.c_int32),
        ("has_obj_id", ctypes.c_int32),
        ("use_obj_id", ctypes.c_int32),
        ("total_neighbors", ctypes.c_int32),
        ("has_roughness", ctypes.c_int32),
        ("has_spec_luma", ctypes.c_int32),
        ("energy_preserve", ctypes.c_int32),
        ("is_pre_oidn", ctypes.c_int32),
        ("gloss_protect", ctypes.c_int32),
        ("smooth_sss_protect", ctypes.c_int32),
        ("vector_scale", ctypes.c_float),
        ("demod_eps", ctypes.c_float),
        ("temporal_sigma", ctypes.c_float),
        ("fb_abs_thresh", ctypes.c_float),
        ("fb_rel_thresh", ctypes.c_float),
        ("normal_power", ctypes.c_float),
        ("depth_thresh", ctypes.c_float),
        ("albedo_thresh", ctypes.c_float),
        ("gamma", ctypes.c_float),
        ("sky_gamma", ctypes.c_float),
        ("tonemap_knee", ctypes.c_float),
        ("stat_knee", ctypes.c_float),
        ("sky_weight", ctypes.c_float),
        ("volume_weight", ctypes.c_float),
        ("reject_eps", ctypes.c_float),
        ("firefly_gamma", ctypes.c_float),
        ("gloss_rough_thresh", ctypes.c_float),
        ("gloss_gamma", ctypes.c_float),
        ("gloss_weight_cut", ctypes.c_float),
        ("streak_speed_thresh", ctypes.c_float),
        ("streak_contrast", ctypes.c_float),
        ("sss_smooth_weight", ctypes.c_float),
        ("rough_thresh", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


assert ctypes.sizeof(_CTWParams) == 192, (
    f"_CTWParams size {ctypes.sizeof(_CTWParams)} != 192 (must match temporal_warp.mm / temporal_warp.metal)"
)


class _CTWFramePtrs(ctypes.Structure):
    _fields_ = [
        ("color", ctypes.POINTER(ctypes.c_float)),
        ("vector", ctypes.POINTER(ctypes.c_float)),
        ("bwd_motion", ctypes.POINTER(ctypes.c_float)),
        ("depth", ctypes.POINTER(ctypes.c_float)),
        ("albedo", ctypes.POINTER(ctypes.c_float)),
        ("normal", ctypes.POINTER(ctypes.c_float)),
        ("obj_id", ctypes.POINTER(ctypes.c_float)),
        ("roughness", ctypes.POINTER(ctypes.c_float)),
        ("spec_luma", ctypes.POINTER(ctypes.c_float)),
        ("specular_albedo", ctypes.POINTER(ctypes.c_float)),
        ("frame_uid", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_CTWFramePtrs) == 88, (
    f"_CTWFramePtrs size {ctypes.sizeof(_CTWFramePtrs)} != 88 (must match temporal_warp.mm)"
)


class _CTWFrameSet(ctypes.Structure):
    _fields_ = [
        ("num_frames", ctypes.c_int32),
        ("center_index", ctypes.c_int32),
        ("frames", ctypes.POINTER(_CTWFramePtrs)),
    ]


class _CTWFrameOut(ctypes.Structure):
    _fields_ = [
        ("out_rgba", ctypes.POINTER(ctypes.c_float)),
        ("out_ess", ctypes.POINTER(ctypes.c_float)),
        ("out_meanw", ctypes.POINTER(ctypes.c_float)),
        ("out_rej", ctypes.POINTER(ctypes.c_float)),
        ("gpu_ms", ctypes.c_double),
        ("wall_ms", ctypes.c_double),
        ("upload_ms", ctypes.c_double),
        ("sky_count", ctypes.c_uint32),
        ("vol_count", ctypes.c_uint32),
        ("gloss_count", ctypes.c_uint32),
        ("smooth_sss_count", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_CTWFrameOut) == 72, (
    f"_CTWFrameOut size {ctypes.sizeof(_CTWFrameOut)} != 72 (must match temporal_warp.mm)"
)


class _CTWEnergyStats(ctypes.Structure):
    _fields_ = [
        ("ratio_mean", ctypes.c_double),
        ("ratio_min", ctypes.c_double),
        ("ratio_max", ctypes.c_double),
        ("wall_ms", ctypes.c_double),
        ("applied", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(_CTWEnergyStats) == 40, (
    f"_CTWEnergyStats size {ctypes.sizeof(_CTWEnergyStats)} != 40 (must match temporal_warp.mm)"
)


class _CTWReportStats(ctypes.Structure):
    _fields_ = [
        ("ess_mean", ctypes.c_double),
        ("ess_p10", ctypes.c_double),
        ("ess_p50", ctypes.c_double),
        ("ess_p90", ctypes.c_double),
        ("meanw_mean", ctypes.c_double),
        ("rej_mean", ctypes.c_double),
        ("nan_inf_count", ctypes.c_int64),
    ]


assert ctypes.sizeof(_CTWReportStats) == 56, (
    f"_CTWReportStats size {ctypes.sizeof(_CTWReportStats)} != 56 (must match temporal_warp.mm)"
)


def _f32_ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class MetalWarpBackend:
    def __init__(
        self,
        dylib_path: Path = DEFAULT_METAL_LIB,
        metallib_path: Path = DEFAULT_METALLIB,
        metal_src_path: Path = DEFAULT_METAL_SRC,
    ) -> None:
        if not dylib_path.is_file():
            raise FileNotFoundError(
                f"Metal backend dylib not found at '{dylib_path}'. Run '{SCRIPT_DIR / 'build.sh'}' first."
            )
        self.lib = ctypes.CDLL(str(dylib_path))
        self.lib.tw_is_available.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.lib.tw_is_available.restype = ctypes.c_int
        self.lib.tw_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.tw_create.restype = ctypes.c_void_p
        self.lib.tw_destroy.argtypes = [ctypes.c_void_p]
        self.lib.tw_destroy.restype = None
        self.lib.tw_denoise_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CTWFrameSet),
            ctypes.POINTER(_CTWParams),
            ctypes.POINTER(_CTWFrameOut),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self.lib.tw_denoise_frame.restype = ctypes.c_int
        self.lib.tw_energy_preserve.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(_CTWEnergyStats),
        ]
        self.lib.tw_energy_preserve.restype = ctypes.c_int32
        self.lib.tw_sanitize_rgb.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
        ]
        self.lib.tw_sanitize_rgb.restype = None
        self.lib.tw_frame_stats.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(_CTWReportStats),
        ]
        self.lib.tw_frame_stats.restype = None

        name_buf = ctypes.create_string_buffer(256)
        if not self.lib.tw_is_available(name_buf, 256):
            raise RuntimeError("No Metal GPU device available")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")

        err_buf = ctypes.create_string_buffer(1024)
        self.ctx = self.lib.tw_create(
            str(metallib_path).encode("utf-8") if metallib_path.is_file() else b"",
            str(metal_src_path).encode("utf-8") if metal_src_path.is_file() else b"",
            err_buf,
            1024,
        )
        if not self.ctx:
            raise RuntimeError(f"tw_create failed: {err_buf.value.decode('utf-8', errors='replace')}")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.tw_destroy(self.ctx)
            self.ctx = None

    def __enter__(self) -> "MetalWarpBackend":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def energy_preserve_inplace(
        self,
        out_arr: np.ndarray,
        ref_arr: np.ndarray,
        blur_radius: int = 16,
        ratio_min: float = 0.92,
        ratio_max: float = 1.12,
    ) -> dict[str, float]:
        """In-place GCD-parallel float64 2-pass separable box-blur luminance renormalization.

        Accepts contiguous (H, W, 3) or (H, W, 4) float32 arrays (scales RGB channels only).
        """
        h, w, out_c = out_arr.shape
        ref_c = ref_arr.shape[2]
        assert out_arr.dtype == np.float32 and out_arr.flags.c_contiguous and out_c in (3, 4)
        ref_c_arr = ref_arr if (ref_arr.dtype == np.float32 and ref_arr.flags.c_contiguous) else np.ascontiguousarray(ref_arr, dtype=np.float32)
        st = _CTWEnergyStats(ratio_mean=1.0, ratio_min=1.0, ratio_max=1.0, wall_ms=0.0, applied=0, _pad=0)
        rc = self.lib.tw_energy_preserve(
            self.ctx,
            _f32_ptr(out_arr),
            out_c,
            _f32_ptr(ref_c_arr),
            ref_c,
            w,
            h,
            int(max(blur_radius, 0)),
            float(ratio_min),
            float(ratio_max),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"tw_energy_preserve failed ({rc})")
        return {
            "ratio_mean": float(st.ratio_mean),
            "ratio_min": float(st.ratio_min),
            "ratio_max": float(st.ratio_max),
            "wall_ms": float(st.wall_ms),
        }

    def denoise_frame(
        self,
        window: list[FrameData],
        center_idx: int,
        cfg: DenoiseConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        t_start = time.perf_counter()
        fc = window[center_idx]
        h, w = fc.height, fc.width
        has_vector = int(all(f.vector is not None for f in window))
        has_bwd = int(all(f.bwd_motion is not None for f in window))
        has_depth = int(all(f.depth is not None for f in window))
        has_albedo = int(all(f.albedo_demod is not None for f in window))
        has_normal = int(all(f.normal is not None for f in window))
        has_obj_id = int(all(f.obj_id is not None for f in window))
        has_roughness = int(all(f.roughness is not None for f in window))
        has_spec_luma = int(fc.specular_albedo is not None)
        is_pre_oidn = int(cfg.mode == "pre-oidn")

        def _contig(a: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if a is None:
                return None
            return a if (a.dtype == np.float32 and a.flags.c_contiguous) else np.ascontiguousarray(a, dtype=np.float32)

        n = len(window)
        arr_type = _CTWFramePtrs * n
        fptrs = arr_type()
        keepalive = []
        for i, f in enumerate(window):
            col = _contig(f.color)
            vec = _contig(f.vector) if has_vector else None
            bwd = _contig(f.bwd_motion) if has_bwd else None
            dep = _contig(f.depth) if has_depth else None
            alb = _contig(f.albedo_demod) if has_albedo else None
            nrm = _contig(f.normal) if has_normal else None
            oid = _contig(f.obj_id) if has_obj_id else None
            rgh = _contig(f.roughness) if has_roughness else None
            salb = _contig(f.specular_albedo) if (has_spec_luma and i == center_idx) else None
            keepalive.append((col, vec, bwd, dep, alb, nrm, oid, rgh, salb))
            fptrs[i] = _CTWFramePtrs(
                color=_f32_ptr(col),
                vector=_f32_ptr(vec),
                bwd_motion=_f32_ptr(bwd),
                depth=_f32_ptr(dep),
                albedo=_f32_ptr(alb),
                normal=_f32_ptr(nrm),
                obj_id=_f32_ptr(oid),
                roughness=_f32_ptr(rgh),
                spec_luma=_f32_ptr(None),
                specular_albedo=_f32_ptr(salb),
                frame_uid=int(f.uid),
            )

        fs = _CTWFrameSet(num_frames=n, center_index=center_idx, frames=fptrs)
        params = _CTWParams(
            width=w,
            height=h,
            dt=0,
            step_index=0,
            direction=0,
            vector_convention=cfg.vector_convention,
            interp_mode=cfg.interp_mode,
            tonemap_mode=cfg.tonemap_mode,
            demodulate=int(cfg.demodulate and bool(has_albedo)),
            variance_reject=int(cfg.variance_reject),
            has_vector=has_vector,
            has_bwd_motion=has_bwd,
            has_depth=has_depth,
            has_albedo=has_albedo,
            has_normal=has_normal,
            has_obj_id=has_obj_id,
            use_obj_id=int(cfg.use_obj_id),
            total_neighbors=n - 1,
            has_roughness=has_roughness,
            has_spec_luma=has_spec_luma,
            energy_preserve=int(cfg.energy_preserve),
            is_pre_oidn=is_pre_oidn,
            gloss_protect=int(cfg.gloss_protect),
            smooth_sss_protect=int(cfg.smooth_sss_protect),
            vector_scale=cfg.vector_scale,
            demod_eps=cfg.demod_eps,
            temporal_sigma=cfg.temporal_sigma,
            fb_abs_thresh=cfg.fb_abs_thresh,
            fb_rel_thresh=cfg.fb_rel_thresh,
            normal_power=cfg.normal_power,
            depth_thresh=cfg.depth_thresh,
            albedo_thresh=cfg.albedo_thresh,
            gamma=cfg.gamma,
            sky_gamma=cfg.sky_gamma,
            tonemap_knee=cfg.tonemap_knee,
            stat_knee=cfg.stat_knee,
            sky_weight=cfg.sky_weight,
            volume_weight=cfg.volume_weight,
            reject_eps=cfg.reject_eps,
            firefly_gamma=cfg.firefly_gamma,
            gloss_rough_thresh=cfg.gloss_rough_thresh,
            gloss_gamma=cfg.gloss_gamma,
            gloss_weight_cut=cfg.gloss_weight_cut,
            streak_speed_thresh=cfg.streak_speed_thresh,
            streak_contrast=cfg.streak_contrast,
            sss_smooth_weight=cfg.sss_smooth_weight,
            rough_thresh=cfg.rough_thresh,
            _pad0=0.0,
        )

        out_rgba = np.empty((h, w, 4), dtype=np.float32)
        out_ess = np.empty((h, w), dtype=np.float32)
        out_meanw = np.empty((h, w), dtype=np.float32)
        out_rej = np.empty((h, w), dtype=np.float32)
        cout = _CTWFrameOut(
            out_rgba=_f32_ptr(out_rgba),
            out_ess=_f32_ptr(out_ess),
            out_meanw=_f32_ptr(out_meanw),
            out_rej=_f32_ptr(out_rej),
            gpu_ms=0.0,
            wall_ms=0.0,
            upload_ms=0.0,
            sky_count=0,
            vol_count=0,
            gloss_count=0,
            smooth_sss_count=0,
        )
        err_buf = ctypes.create_string_buffer(1024)
        t_disp0 = time.perf_counter()
        prep_ms = (t_disp0 - t_start) * 1000.0

        rc = self.lib.tw_denoise_frame(
            self.ctx, ctypes.byref(fs), ctypes.byref(params), ctypes.byref(cout), err_buf, 1024
        )
        if rc != 0:
            raise RuntimeError(f"tw_denoise_frame failed ({rc}): {err_buf.value.decode('utf-8', errors='replace')}")

        t_ep0 = time.perf_counter()
        dispatch_ms = (t_ep0 - t_disp0) * 1000.0
        ep_stats = {"ratio_mean": 1.0, "ratio_min": 1.0, "ratio_max": 1.0}
        if cfg.energy_preserve and (n - 1) > 0:
            ep_stats = self.energy_preserve_inplace(
                out_rgba,
                fc.color,
                blur_radius=cfg.energy_blur_radius,
                ratio_min=cfg.energy_ratio_min,
                ratio_max=cfg.energy_ratio_max,
            )
        t_m0 = time.perf_counter()
        ep_ms = (t_m0 - t_ep0) * 1000.0

        inv_npix = 1.0 / float(max(w * h, 1))
        sky_frac = float(cout.sky_count) * inv_npix
        vol_frac = float(cout.vol_count) * inv_npix
        gloss_frac = float(cout.gloss_count) * inv_npix
        sss_frac = float(cout.smooth_sss_count) * inv_npix
        t_end = time.perf_counter()
        meta_ms = (t_end - t_m0) * 1000.0
        wall_ms = (t_end - t_start) * 1000.0

        return out_rgba, out_ess, out_meanw, out_rej, {
            "wall_ms": wall_ms,
            "prep_ms": prep_ms,
            "upload_ms": float(cout.upload_ms),
            "dispatch_ms": dispatch_ms,
            "gpu_ms": float(cout.gpu_ms),
            "ep_ms": ep_ms,
            "meta_ms": meta_ms,
            "sky_fraction": sky_frac,
            "volume_fraction": vol_frac,
            "gloss_fraction": gloss_frac,
            "smooth_sss_fraction": sss_frac,
            "energy_ratio_mean": ep_stats["ratio_mean"],
            "energy_ratio_min": ep_stats["ratio_min"],
            "energy_ratio_max": ep_stats["ratio_max"],
        }


# ---------------------------------------------------------------------------
# OpenImageDenoise 2.5.0 ctypes wrapper (Metal GPU or CPU)
# Verified against lib/macos_arm64/openimagedenoise/include/OpenImageDenoise/oidn.h
# ---------------------------------------------------------------------------

OIDN_DEVICE_TYPE_DEFAULT = 0
OIDN_DEVICE_TYPE_CPU = 1
OIDN_DEVICE_TYPE_METAL = 5

OIDN_FORMAT_FLOAT3 = 3

OIDN_QUALITY_DEFAULT = 0
OIDN_QUALITY_FAST = 4
OIDN_QUALITY_BALANCED = 5
OIDN_QUALITY_HIGH = 6

_QUALITY_MAP = {
    "default": OIDN_QUALITY_DEFAULT,
    "fast": OIDN_QUALITY_FAST,
    "balanced": OIDN_QUALITY_BALANCED,
    "high": OIDN_QUALITY_HIGH,
}


def find_oidn_library(override: Optional[str] = None) -> str:
    if override:
        if not os.path.isfile(override):
            raise FileNotFoundError(f"OIDN library not found: {override}")
        return override
    for cand in DEFAULT_OIDN_LIBS:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"Could not find libOpenImageDenoise.dylib in {DEFAULT_OIDN_LIBS}")


class OIDNDenoiser:
    def __init__(
        self,
        device_mode: str = "auto",
        quality: str = "high",
        prefilter_aux: bool = True,
        lib_path: Optional[str] = None,
        sanitize_fn=None,
    ) -> None:
        self.lib_path = find_oidn_library(lib_path)
        self.lib = ctypes.CDLL(self.lib_path)
        self._bind_api()

        self.quality = _QUALITY_MAP[quality]
        self.prefilter_aux = prefilter_aux
        self._sanitize_fn = sanitize_fn
        self.last_prep_ms = 0.0
        self.device = None
        self.device_type_name = device_mode

        if device_mode == "metal":
            dtype = OIDN_DEVICE_TYPE_METAL
        elif device_mode == "cpu":
            dtype = OIDN_DEVICE_TYPE_CPU
        else:
            # Prefer Metal on Apple Silicon, fallback to default/CPU.
            dtype = OIDN_DEVICE_TYPE_METAL

        dev = self.lib.oidnNewDevice(dtype)
        if not dev and device_mode == "auto":
            self._clear_error(None)
            dtype = OIDN_DEVICE_TYPE_DEFAULT
            dev = self.lib.oidnNewDevice(dtype)
        if not dev:
            msg = self._get_error(None)
            raise RuntimeError(f"oidnNewDevice({dtype}) failed: {msg}")

        self.device = dev
        self.lib.oidnCommitDevice(self.device)
        self._check_error("oidnCommitDevice")
        actual = self.lib.oidnGetDeviceInt(self.device, b"type")
        self.device_type_name = {
            OIDN_DEVICE_TYPE_CPU: "cpu",
            OIDN_DEVICE_TYPE_METAL: "metal",
        }.get(actual, f"type={actual}")

        self._cached_shape: Optional[tuple[int, int, bool, bool]] = None
        self._buf_color = None
        self._buf_albedo = None
        self._buf_normal = None
        self._buf_out = None
        self._flt_main = None
        self._flt_albedo = None
        self._flt_normal = None
        self._c_in: Optional[np.ndarray] = None
        self._a_in: Optional[np.ndarray] = None
        self._n_in: Optional[np.ndarray] = None

    def _bind_api(self) -> None:
        L = self.lib
        L.oidnNewDevice.argtypes = [ctypes.c_int]
        L.oidnNewDevice.restype = ctypes.c_void_p
        L.oidnCommitDevice.argtypes = [ctypes.c_void_p]
        L.oidnCommitDevice.restype = None
        L.oidnReleaseDevice.argtypes = [ctypes.c_void_p]
        L.oidnReleaseDevice.restype = None
        L.oidnGetDeviceInt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.oidnGetDeviceInt.restype = ctypes.c_int
        L.oidnGetDeviceError.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
        L.oidnGetDeviceError.restype = ctypes.c_int

        L.oidnNewBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        L.oidnNewBuffer.restype = ctypes.c_void_p
        L.oidnReleaseBuffer.argtypes = [ctypes.c_void_p]
        L.oidnReleaseBuffer.restype = None
        L.oidnWriteBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        L.oidnWriteBuffer.restype = None
        L.oidnReadBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        L.oidnReadBuffer.restype = None

        L.oidnNewFilter.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.oidnNewFilter.restype = ctypes.c_void_p
        L.oidnReleaseFilter.argtypes = [ctypes.c_void_p]
        L.oidnReleaseFilter.restype = None
        L.oidnSetFilterImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        L.oidnSetFilterImage.restype = None
        L.oidnSetFilterBool.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        L.oidnSetFilterBool.restype = None
        L.oidnSetFilterInt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        L.oidnSetFilterInt.restype = None
        L.oidnCommitFilter.argtypes = [ctypes.c_void_p]
        L.oidnCommitFilter.restype = None
        L.oidnExecuteFilter.argtypes = [ctypes.c_void_p]
        L.oidnExecuteFilter.restype = None
        self._has_async = hasattr(L, "oidnExecuteFilterAsync") and hasattr(L, "oidnSyncDevice")
        if self._has_async:
            L.oidnExecuteFilterAsync.argtypes = [ctypes.c_void_p]
            L.oidnExecuteFilterAsync.restype = None
            L.oidnSyncDevice.argtypes = [ctypes.c_void_p]
            L.oidnSyncDevice.restype = None

    def _get_error(self, dev) -> str:
        msg = ctypes.c_char_p()
        code = self.lib.oidnGetDeviceError(dev, ctypes.byref(msg))
        if code == 0:
            return ""
        text = msg.value.decode("utf-8", errors="replace") if msg.value else "no message"
        return f"OIDNError({code}): {text}"

    def _clear_error(self, dev) -> None:
        self._get_error(dev)

    def _check_error(self, step: str) -> None:
        err = self._get_error(self.device)
        if err:
            raise RuntimeError(f"OIDN {step} failed: {err}")

    def _release_pipeline(self) -> None:
        for attr in ("_flt_main", "_flt_albedo", "_flt_normal"):
            h = getattr(self, attr, None)
            if h:
                self.lib.oidnReleaseFilter(h)
                setattr(self, attr, None)
        for attr in ("_buf_color", "_buf_albedo", "_buf_normal", "_buf_out"):
            h = getattr(self, attr, None)
            if h:
                self.lib.oidnReleaseBuffer(h)
                setattr(self, attr, None)
        self._cached_shape = None

    def _ensure_pipeline(self, h: int, w: int, use_albedo: bool, use_normal: bool) -> None:
        key = (h, w, use_albedo, use_normal)
        if self._cached_shape == key:
            return
        self._release_pipeline()
        nbytes = w * h * 3 * 4
        self._buf_color = self.lib.oidnNewBuffer(self.device, nbytes)
        self._buf_out = self.lib.oidnNewBuffer(self.device, nbytes)
        if use_albedo:
            self._buf_albedo = self.lib.oidnNewBuffer(self.device, nbytes)
        if use_normal:
            self._buf_normal = self.lib.oidnNewBuffer(self.device, nbytes)
        self._check_error("oidnNewBuffer")

        if use_albedo and self.prefilter_aux:
            fa = self.lib.oidnNewFilter(self.device, b"RT")
            self.lib.oidnSetFilterImage(fa, b"albedo", self._buf_albedo, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
            self.lib.oidnSetFilterImage(fa, b"output", self._buf_albedo, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
            self.lib.oidnSetFilterInt(fa, b"quality", self.quality)
            self.lib.oidnCommitFilter(fa)
            self._check_error("oidnCommitFilter(albedo)")
            self._flt_albedo = fa

        if use_normal and self.prefilter_aux:
            fn = self.lib.oidnNewFilter(self.device, b"RT")
            self.lib.oidnSetFilterImage(fn, b"normal", self._buf_normal, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
            self.lib.oidnSetFilterImage(fn, b"output", self._buf_normal, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
            self.lib.oidnSetFilterInt(fn, b"quality", self.quality)
            self.lib.oidnCommitFilter(fn)
            self._check_error("oidnCommitFilter(normal)")
            self._flt_normal = fn

        fm = self.lib.oidnNewFilter(self.device, b"RT")
        self.lib.oidnSetFilterImage(fm, b"color", self._buf_color, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        if use_albedo:
            self.lib.oidnSetFilterImage(fm, b"albedo", self._buf_albedo, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        if use_normal:
            self.lib.oidnSetFilterImage(fm, b"normal", self._buf_normal, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        self.lib.oidnSetFilterImage(fm, b"output", self._buf_out, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0)
        self.lib.oidnSetFilterBool(fm, b"hdr", True)
        self.lib.oidnSetFilterBool(fm, b"srgb", False)
        self.lib.oidnSetFilterBool(fm, b"cleanAux", bool(self.prefilter_aux and (use_albedo or use_normal)))
        self.lib.oidnSetFilterInt(fm, b"quality", self.quality)
        self.lib.oidnCommitFilter(fm)
        self._check_error("oidnCommitFilter(main)")
        self._flt_main = fm
        self._c_in = np.empty((h, w, 3), dtype=np.float32)
        self._a_in = np.empty((h, w, 3), dtype=np.float32) if use_albedo else None
        self._n_in = np.empty((h, w, 3), dtype=np.float32) if use_normal else None
        self._cached_shape = key

    def _prep_buf(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        do_clamp: bool,
        lo: float,
        hi: float,
    ) -> np.ndarray:
        h, w, c = src.shape
        if self._sanitize_fn is not None and src.dtype == np.float32 and src.flags.c_contiguous and c in (3, 4):
            self._sanitize_fn(
                _f32_ptr(src),
                int(c),
                _f32_ptr(dst),
                int(h * w),
                int(do_clamp),
                float(lo),
                float(hi),
            )
            return dst
        view = src[:, :, :3] if c == 4 else src
        np.copyto(dst, view)
        np.nan_to_num(dst, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if do_clamp:
            np.clip(dst, np.float32(lo), np.float32(hi), out=dst)
        return dst

    def denoise(
        self,
        rgb: np.ndarray,
        albedo: Optional[np.ndarray] = None,
        normal: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        h, w, c = rgb.shape
        assert c in (3, 4)
        use_albedo = albedo is not None
        use_normal = normal is not None and use_albedo  # OIDN requires albedo when normal is provided
        self._ensure_pipeline(h, w, use_albedo, use_normal)

        nbytes = w * h * 3 * 4
        assert self._c_in is not None
        tp0 = time.perf_counter()
        c_in = self._prep_buf(rgb, self._c_in, False, 0.0, 0.0)
        a_in = self._prep_buf(albedo, self._a_in, True, 0.0, 1.0) if (use_albedo and albedo is not None and self._a_in is not None) else None
        n_in = self._prep_buf(normal, self._n_in, True, -1.0, 1.0) if (use_normal and normal is not None and self._n_in is not None) else None
        self.last_prep_ms = (time.perf_counter() - tp0) * 1000.0

        self.lib.oidnWriteBuffer(self._buf_color, 0, nbytes, c_in.ctypes.data)
        if a_in is not None:
            self.lib.oidnWriteBuffer(self._buf_albedo, 0, nbytes, a_in.ctypes.data)
        if n_in is not None:
            self.lib.oidnWriteBuffer(self._buf_normal, 0, nbytes, n_in.ctypes.data)

        if self._has_async:
            if a_in is not None and self._flt_albedo:
                self.lib.oidnExecuteFilterAsync(self._flt_albedo)
            if n_in is not None and self._flt_normal:
                self.lib.oidnExecuteFilterAsync(self._flt_normal)
            self.lib.oidnExecuteFilterAsync(self._flt_main)
            self.lib.oidnSyncDevice(self.device)
        else:
            if a_in is not None and self._flt_albedo:
                self.lib.oidnExecuteFilter(self._flt_albedo)
            if n_in is not None and self._flt_normal:
                self.lib.oidnExecuteFilter(self._flt_normal)
            self.lib.oidnExecuteFilter(self._flt_main)
        self._check_error("oidnExecuteFilter")

        out = np.empty((h, w, 3), dtype=np.float32)
        self.lib.oidnReadBuffer(self._buf_out, 0, nbytes, out.ctypes.data)
        self._check_error("oidnReadBuffer")
        ms = (time.perf_counter() - t0) * 1000.0
        return out, ms

    def close(self) -> None:
        self._release_pipeline()
        if getattr(self, "device", None):
            self.lib.oidnReleaseDevice(self.device)
            self.device = None

    def __enter__(self) -> "OIDNDenoiser":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Sliding-window LRU frame cache
# ---------------------------------------------------------------------------

class FrameCache:
    def __init__(self, max_items: int, loader) -> None:
        self.max_items = max(1, max_items)
        self.loader = loader
        self._store: OrderedDict[int, FrameData] = OrderedDict()

    def __contains__(self, idx: int) -> bool:
        return idx in self._store

    def put(self, idx: int, item: FrameData) -> None:
        self._store[idx] = item
        self._store.move_to_end(idx)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def get(self, idx: int) -> tuple[FrameData, float]:
        if idx in self._store:
            self._store.move_to_end(idx)
            return self._store[idx], 0.0
        t0 = time.perf_counter()
        item = self.loader(idx)
        ms = (time.perf_counter() - t0) * 1000.0
        self.put(idx, item)
        return item, ms


# ---------------------------------------------------------------------------
# CLI & main pipeline
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="temporal_denoise.py",
        description=(
            "Scene-agnostic multi-frame bidirectional motion-vector temporal denoiser "
            "for Blender 5.4 Cycles multi-layer 32-bit float OpenEXR sequences."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io_g = p.add_argument_group("Input / Output")
    io_g.add_argument(
        "-i", "--input",
        nargs="+",
        required=True,
        help="Input EXR directory, glob ('frame_*.exr'), printf ('frame_%%04d.exr'), hash ('frame_####.exr'), or file list.",
    )
    io_g.add_argument(
        "-o", "--output",
        required=True,
        help="Output directory for denoised 32-bit float OpenEXR sequence.",
    )
    io_g.add_argument(
        "--vector-dir",
        nargs="+",
        default=None,
        help="Optional companion EXR dir/glob for Vector/Depth/Normal/Object Index (e.g. 1-spp pass for motion-blurred renders).",
    )
    io_g.add_argument(
        "--preview-dir",
        default=None,
        help="Optional output directory for ACES-filmic sRGB 8-bit PNG previews.",
    )
    io_g.add_argument(
        "--preview-exposure",
        type=float,
        default=0.0,
        help="Exposure stop offset applied only to PNG previews.",
    )
    io_g.add_argument(
        "--report",
        default=None,
        help="JSON per-frame & summary report path (default: <output>/temporal_report.json).",
    )
    io_g.add_argument(
        "--compression",
        choices=("zip", "zips", "piz", "none", "rle", "pxr24"),
        default="zip",
        help="Output OpenEXR compression.",
    )
    io_g.add_argument(
        "--write-diagnostics",
        action="store_true",
        help="Include Temporal.ESS, Temporal.Weight, Temporal.Rejected float channels in output EXRs.",
    )
    io_g.add_argument("--view-layer", default=None, help="Select specific Blender view layer in multi-layer EXR.")
    io_g.add_argument("--color-pass", default=None, help="Explicit EXR color pass override (e.g. 'Combined' or 'Noisy Image').")
    io_g.add_argument(
        "--normal-pass",
        choices=("auto", "denoising", "world"),
        default="auto",
        help="Prefer camera-space 'Denoising Normal' (auto/denoising) or world-space 'Normal' (world).",
    )
    io_g.add_argument("--start-frame", type=int, default=None, help="First frame number to write (neighbors outside range still used).")
    io_g.add_argument("--end-frame", type=int, default=None, help="Last frame number to write (neighbors outside range still used).")
    io_g.add_argument("--max-cache", type=int, default=None, help="Sliding-window frame cache size (default: 2*radius + 2).")

    mode_g = p.add_argument_group("Mode & Backend")
    mode_g.add_argument(
        "--mode",
        choices=("hybrid", "pre-oidn"),
        default="hybrid",
        help=(
            "hybrid: temporally filter per-frame OIDN-denoised frames (tighter gamma=1.5, reinhard). "
            "pre-oidn: accumulate raw noisy MC frames (wider gamma=2.5, karis), then optionally run OIDN."
        ),
    )
    mode_g.add_argument(
        "--backend",
        choices=("auto", "metal", "numpy"),
        default="auto",
        help="Compute backend: auto (Metal if libtemporal_warp.dylib is built, else numpy), metal, or numpy.",
    )
    mode_g.add_argument("--radius", type=int, default=2, help="Bidirectional temporal half-window radius (2 => 5 frames [t-2..t+2]).")
    mode_g.add_argument(
        "--interp",
        choices=("catmull-rom", "bilinear"),
        default="catmull-rom",
        help="Subpixel resampling filter (catmull-rom is strictly clamped to 2x2 min/max against ringing).",
    )
    mode_g.add_argument(
        "--vector-convention",
        choices=("blender", "raw"),
        default="blender",
        help="blender: verified Cycles 5.4 top-down EXR (+vx,-vy / -vz,+vw). raw: direct top-down (+vx,+vy / +vz,+vw).",
    )
    mode_g.add_argument("--vector-scale", type=float, default=1.0, help="Global multiplier on motion vector displacement.")
    mode_g.add_argument(
        "--optical-flow-fallback",
        choices=("auto", "off", "force"),
        default="auto",
        help="Estimate bidirectional pyramid Lucas-Kanade flow when Vector pass is absent (auto), never (off), or always (force).",
    )
    mode_g.add_argument(
        "--flow-on-zero",
        action="store_true",
        help="Also trigger optical-flow fallback if Vector pass exists but is identically zero (e.g. motion-blurred EXR).",
    )

    oidn_g = p.add_argument_group("OpenImageDenoise 2.5.0 (ctypes)")
    oidn_g.add_argument(
        "--oidn",
        choices=("auto", "metal", "cpu", "off"),
        default=None,
        help="Run post-temporal OIDN (defaults to 'auto' in pre-oidn mode, 'off' in hybrid mode).",
    )
    oidn_g.add_argument("--oidn-quality", choices=("high", "balanced", "fast"), default="high", help="OIDN RT quality level.")
    oidn_g.add_argument("--oidn-prefilter-aux", dest="oidn_prefilter_aux", action="store_true", default=True, help="Prefilter albedo/normal passes with cleanAux=True.")
    oidn_g.add_argument("--no-oidn-prefilter-aux", dest="oidn_prefilter_aux", action="store_false", help="Skip aux prefiltering (faster).")
    oidn_g.add_argument("--oidn-lib", default=None, help="Explicit path to libOpenImageDenoise.dylib.")

    rej_g = p.add_argument_group("Demodulation & Anti-Ghosting Rejection")
    rej_g.add_argument("--demodulate", dest="demodulate", action="store_true", default=True, help="Demodulate radiance by (albedo + demod_eps) before warping.")
    rej_g.add_argument("--no-demodulate", dest="demodulate", action="store_false", help="Disable albedo demodulation.")
    rej_g.add_argument("--no-specular-albedo", action="store_true", help="Demodulate using diffuse Denoising Albedo only (ignore Denoising Specular Albedo).")
    rej_g.add_argument("--demod-eps", type=float, default=None, help="Additive regularization epsilon for albedo demodulation (default: 0.15 pre-oidn, 0.05 hybrid).")
    rej_g.add_argument("--temporal-sigma", type=float, default=2.0, help="Gaussian temporal distance falloff (frames).")
    rej_g.add_argument("--fb-abs", type=float, default=1.25, help="Forward-backward motion consistency absolute sigma (px).")
    rej_g.add_argument("--fb-rel", type=float, default=0.03, help="Forward-backward consistency relative tolerance (fraction of speed).")
    rej_g.add_argument("--normal-power", type=float, default=8.0, help="Exponent k in dot(n_t, n_src)^k.")
    rej_g.add_argument("--depth-thresh", type=float, default=0.05, help="Relative depth disocclusion sigma.")
    rej_g.add_argument("--albedo-thresh", type=float, default=0.20, help="Relative albedo consistency sigma.")
    rej_g.add_argument("--gamma", type=float, default=None, help="3x3 log-YCoCg variance clamp multiplier (default: 1.5 hybrid, 2.5 pre-oidn).")
    rej_g.add_argument("--sky-gamma", type=float, default=1.0, help="Tighter variance clamp multiplier for sky pixels.")
    rej_g.add_argument("--variance-reject", dest="variance_reject", action="store_true", default=True, help="Softly attenuate weight of samples clipped outside gamma*sigma.")
    rej_g.add_argument("--no-variance-reject", dest="variance_reject", action="store_false", help="Clip to box without extra weight penalty.")
    rej_g.add_argument(
        "--tonemap",
        choices=("auto", "reinhard", "log", "karis", "none"),
        default="auto",
        help="Tone-weighting space during accumulation (auto: reinhard in hybrid, none in pre-oidn when --energy-preserve on else karis).",
    )
    rej_g.add_argument(
        "--energy-preserve",
        choices=("on", "off"),
        default="on",
        help="Debias pre-oidn temporal accumulation (Huber extreme-firefly guard + widened clamp) and apply low-frequency local luminance renormalization [0.92, 1.12].",
    )
    rej_g.add_argument(
        "--oidn-energy-preserve",
        choices=("on", "off"),
        default="on",
        help="Apply tight low-frequency local luminance recovery [0.94, 1.08] after OIDN to remove subtle volumetric haze darkening.",
    )
    rej_g.add_argument(
        "--energy-blur-radius",
        type=int,
        default=16,
        help="Per-pass radius of the 2-pass separable box blur used for local energy renormalization (16 => effective 65x65).",
    )
    rej_g.add_argument(
        "--firefly-gamma",
        type=float,
        default=6.0,
        help="Extreme outlier clamp multiplier (sigma) used for noisy non-glossy pixels when --energy-preserve on in pre-oidn.",
    )
    rej_g.add_argument(
        "--gloss-protect",
        choices=("on", "off"),
        default="on",
        help="Protect low-roughness specular/puddle reflections using Denoising Roughness & Denoising Specular Albedo passes.",
    )
    rej_g.add_argument(
        "--gloss-roughness",
        type=float,
        default=0.25,
        help="Roughness threshold below which specular reflection parallax protection ramps in.",
    )
    rej_g.add_argument(
        "--streak-speed",
        type=float,
        default=4.0,
        help="Motion speed threshold (px/frame) for fast thin bright/dark streak contrast rejection (0 disables streak gate).",
    )
    rej_g.add_argument(
        "--smooth-sss-protect",
        choices=("auto", "on", "off"),
        default="auto",
        help="Use nearest-texel noise-decorrelating resampling & gentle temporal weight on smooth curved matte/SSS surfaces in pre-oidn (auto: on for pre-oidn, off for hybrid).",
    )
    rej_g.add_argument("--tonemap-knee", type=float, default=None, help="Tone compression knee (default: 1.0 reinhard/log, 4.0 karis).")
    rej_g.add_argument("--stat-knee", type=float, default=1.0, help="Log-compression knee for 3x3 YCoCg variance stats.")
    rej_g.add_argument("--sky-weight", type=float, default=0.25, help="Conservative temporal weight cap for untracked sky pixels.")
    rej_g.add_argument("--volume-weight", type=float, default=0.35, help="Conservative temporal weight cap for normal-less volumetric pixels.")
    rej_g.add_argument("--reject-eps", type=float, default=1e-4, help="Weights below this count as rejected/disoccluded.")
    rej_g.add_argument("--no-object-id", action="store_true", help="Disable exact Object Index (IndexOB) rejection.")
    rej_g.add_argument("-q", "--quiet", action="store_true", help="Suppress per-frame progress output.")
    return p


def _match_vector_files(beauty_files: list[str], vector_specs: Optional[list[str]]) -> list[Optional[str]]:
    if not vector_specs:
        return [None] * len(beauty_files)
    vfiles = discover_exr_files(vector_specs)
    if not vfiles:
        raise FileNotFoundError(f"No EXR files matched --vector-dir {vector_specs}")
    by_num = {_extract_frame_number(p, i): p for i, p in enumerate(vfiles)}
    matched: list[Optional[str]] = []
    for i, bf in enumerate(beauty_files):
        fnum = _extract_frame_number(bf, i)
        if fnum in by_num:
            matched.append(by_num[fnum])
        elif len(vfiles) == len(beauty_files):
            matched.append(vfiles[i])
        else:
            raise FileNotFoundError(
                f"No matching companion vector EXR for beauty frame {fnum} ('{bf}')"
            )
    return matched


def run_pipeline(args: argparse.Namespace) -> dict:
    if args.radius < 0:
        raise ValueError("--radius must be >= 0")

    beauty_files = discover_exr_files(args.input)
    if not beauty_files:
        raise FileNotFoundError(f"No input EXR files found for {args.input}")
    vector_files = _match_vector_files(beauty_files, args.vector_dir)
    frame_numbers = [_extract_frame_number(p, i) for i, p in enumerate(beauty_files)]

    # Resolve mode-aware defaults.
    energy_preserve = args.energy_preserve == "on"
    oidn_energy_preserve = args.oidn_energy_preserve == "on"
    gloss_protect = args.gloss_protect == "on"
    if args.smooth_sss_protect == "auto":
        smooth_sss_protect = args.mode == "pre-oidn"
    else:
        smooth_sss_protect = args.smooth_sss_protect == "on"
    demod_eps = args.demod_eps if args.demod_eps is not None else (0.15 if args.mode == "pre-oidn" else 0.05)
    gamma = args.gamma if args.gamma is not None else (1.5 if args.mode == "hybrid" else 2.5)
    tonemap_str = args.tonemap
    if tonemap_str == "auto":
        if args.mode == "hybrid":
            tonemap_str = "reinhard"
        else:
            tonemap_str = "none" if energy_preserve else "karis"
    tonemap_map = {"none": 0, "reinhard": 1, "log": 2, "karis": 3}
    tonemap_mode = tonemap_map[tonemap_str]
    tonemap_knee = (
        args.tonemap_knee
        if args.tonemap_knee is not None
        else (4.0 if tonemap_str == "karis" else 1.0)
    )
    oidn_mode = args.oidn if args.oidn is not None else ("auto" if args.mode == "pre-oidn" else "off")

    cfg = DenoiseConfig(
        mode=args.mode,
        radius=args.radius,
        vector_convention=0 if args.vector_convention == "blender" else 1,
        vector_scale=args.vector_scale,
        interp_mode=0 if args.interp == "catmull-rom" else 1,
        tonemap_mode=tonemap_mode,
        tonemap_knee=tonemap_knee,
        stat_knee=args.stat_knee,
        demodulate=args.demodulate,
        demod_eps=demod_eps,
        temporal_sigma=args.temporal_sigma,
        fb_abs_thresh=args.fb_abs,
        fb_rel_thresh=args.fb_rel,
        normal_power=args.normal_power,
        depth_thresh=args.depth_thresh,
        albedo_thresh=args.albedo_thresh,
        gamma=gamma,
        sky_gamma=args.sky_gamma,
        variance_reject=args.variance_reject,
        use_obj_id=not args.no_object_id,
        sky_weight=args.sky_weight,
        volume_weight=args.volume_weight,
        reject_eps=args.reject_eps,
        energy_preserve=energy_preserve,
        oidn_energy_preserve=oidn_energy_preserve,
        energy_blur_radius=max(0, int(args.energy_blur_radius)),
        firefly_gamma=max(1.0, float(args.firefly_gamma)),
        gloss_protect=gloss_protect,
        gloss_rough_thresh=max(1e-3, float(args.gloss_roughness)),
        streak_speed_thresh=max(0.0, float(args.streak_speed)),
        smooth_sss_protect=smooth_sss_protect,
    )

    # Initialize compute backend.
    metal_backend: Optional[MetalWarpBackend] = None
    active_backend = "numpy"
    if args.backend in ("auto", "metal"):
        try:
            metal_backend = MetalWarpBackend()
            active_backend = f"metal ({metal_backend.device_name})"
        except Exception as exc:
            if args.backend == "metal":
                raise
            if not args.quiet:
                print(f"[temporal_denoise] Metal backend unavailable ({exc}); falling back to numpy.", flush=True)

    # Initialize optional OIDN denoiser.
    oidn: Optional[OIDNDenoiser] = None
    if oidn_mode != "off":
        oidn = OIDNDenoiser(
            device_mode=oidn_mode,
            quality=args.oidn_quality,
            prefilter_aux=args.oidn_prefilter_aux,
            lib_path=args.oidn_lib,
            sanitize_fn=(metal_backend.lib.tw_sanitize_rgb if metal_backend is not None else None),
        )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report) if args.report else (out_dir / "temporal_report.json")
    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    cache_size = args.max_cache if args.max_cache is not None else max(2 * args.radius + 3, 4)

    def _loader(idx: int) -> FrameData:
        return load_frame(
            beauty_files[idx],
            frame_number=frame_numbers[idx],
            mode=args.mode,
            color_pass_override=args.color_pass,
            view_layer=args.view_layer,
            vector_path=vector_files[idx],
            normal_pass_pref=args.normal_pass,
            include_specular_albedo=not args.no_specular_albedo,
        )

    cache = FrameCache(cache_size, _loader)
    flow_cache: OrderedDict[int, np.ndarray] = OrderedDict()
    warned_flow = False

    def _ensure_flow(idx: int, frame: FrameData) -> float:
        nonlocal warned_flow
        if args.optical_flow_fallback == "off" or args.radius == 0:
            return 0.0
        need_flow = False
        if args.optical_flow_fallback == "force":
            need_flow = True
        elif frame.vector is None:
            need_flow = True
        elif args.flow_on_zero and not np.any(np.abs(frame.vector) > 1e-7):
            need_flow = True
        if not need_flow:
            return 0.0
        if idx in flow_cache:
            if frame.vector is not flow_cache[idx]:
                frame.vector = flow_cache[idx]
                frame.uid = _alloc_frame_uid()
            flow_cache.move_to_end(idx)
            return 0.0
        if not warned_flow and not args.quiet:
            print(
                "[temporal_denoise] NOTE: Vector pass absent/zero or --optical-flow-fallback=force; "
                "computing coarse-to-fine pyramid Lucas-Kanade optical flow.",
                flush=True,
            )
            warned_flow = True
        tf0 = time.perf_counter()
        prev_f = cache.get(idx - 1)[0] if idx > 0 else None
        next_f = cache.get(idx + 1)[0] if idx + 1 < len(beauty_files) else None
        vec = synthesize_blender_vector_pass(frame, prev_f, next_f, convention=args.vector_convention)
        flow_cache[idx] = vec
        while len(flow_cache) > cache_size:
            flow_cache.popitem(last=False)
        frame.vector = vec
        frame.uid = _alloc_frame_uid()
        frame.passes_found["vector"] = "optical_flow_lk"
        return (time.perf_counter() - tf0) * 1000.0

    selected_indices = [
        i
        for i, fn in enumerate(frame_numbers)
        if (args.start_frame is None or fn >= args.start_frame)
        and (args.end_frame is None or fn <= args.end_frame)
    ]

    if not args.quiet:
        print(
            f"[temporal_denoise] frames={len(selected_indices)}/{len(beauty_files)} | "
            f"mode={args.mode} | radius={args.radius} (window<={2*args.radius+1}) | "
            f"backend={active_backend} | interp={args.interp} | tonemap={tonemap_str}(knee={tonemap_knee}) | "
            f"gamma={gamma} | demod={cfg.demodulate}(eps={demod_eps}) | "
            f"energy_preserve={args.energy_preserve} | oidn_ep={args.oidn_energy_preserve} | "
            f"gloss_protect={args.gloss_protect} | sss_protect={smooth_sss_protect} | "
            f"oidn={oidn.device_type_name if oidn else 'off'}",
            flush=True,
        )

    per_frame_reports: list[dict] = []
    t_seq_start = time.perf_counter()
    first_passes: dict[str, str] = {}
    resolution = [0, 0]

    prefetch_exec: Optional[ThreadPoolExecutor] = None
    pending: Optional[tuple[int, Future[FrameData]]] = None
    try:
        if metal_backend is not None and args.max_cache is None and len(selected_indices) > 1:
            prefetch_exec = ThreadPoolExecutor(max_workers=1)
        for pos, i in enumerate(selected_indices):
            t_frame_start = time.perf_counter()
            lo = max(0, i - args.radius)
            hi = min(len(beauty_files) - 1, i + args.radius)
            load_ms = 0.0
            flow_ms = 0.0
            if pending is not None:
                p_idx, p_fut = pending
                pending = None
                # Charge only the exposed wait; decoding overlaps the previous frame.
                tp0 = time.perf_counter()
                cache.put(p_idx, p_fut.result())
                load_ms += (time.perf_counter() - tp0) * 1000.0
            window: list[FrameData] = []
            for j in range(lo, hi + 1):
                fd, lms = cache.get(j)
                load_ms += lms
                window.append(fd)
            for j, fd in zip(range(lo, hi + 1), window):
                flow_ms += _ensure_flow(j, fd)
            if prefetch_exec is not None and pos + 1 < len(selected_indices):
                # Only the new right edge needs decoding; optical flow may have read it.
                edge = min(len(beauty_files) - 1, selected_indices[pos + 1] + args.radius)
                if edge not in cache:
                    pending = (edge, prefetch_exec.submit(_loader, edge))

            center_idx = i - lo
            fc = window[center_idx]
            if pos == 0:
                first_passes = dict(fc.passes_found)
                resolution = [fc.width, fc.height]
                if not args.quiet:
                    print(f"[temporal_denoise] resolution={fc.width}x{fc.height} | passes={first_passes}", flush=True)

            if metal_backend is not None:
                out_rgba, ess, meanw, rej, meta = metal_backend.denoise_frame(window, center_idx, cfg)
            else:
                out_rgba, ess, meanw, rej, meta = numpy_denoise_frame(window, center_idx, cfg)

            oidn_ms = 0.0
            oidn_prep_ms = 0.0
            oidn_exec_ms = 0.0
            oidn_ep_ms = 0.0
            oidn_ep_stats = {"ratio_mean": 1.0, "ratio_min": 1.0, "ratio_max": 1.0}
            if oidn is not None:
                t_oidn0 = time.perf_counter()
                denoised_rgb, oidn_exec_ms = oidn.denoise(
                    out_rgba,
                    albedo=fc.albedo_oidn,
                    normal=fc.normal_oidn,
                )
                oidn_prep_ms = oidn.last_prep_ms
                if cfg.oidn_energy_preserve:
                    t_oep = time.perf_counter()
                    ref_rgba = out_rgba if (cfg.energy_preserve and len(window) > 1) else fc.color
                    if metal_backend is not None:
                        oidn_ep_stats = metal_backend.energy_preserve_inplace(
                            denoised_rgb,
                            ref_rgba,
                            blur_radius=cfg.energy_blur_radius,
                            ratio_min=cfg.oidn_energy_ratio_min,
                            ratio_max=cfg.oidn_energy_ratio_max,
                        )
                    else:
                        denoised_rgb, oidn_ep_stats = _apply_local_energy_preserve(
                            denoised_rgb,
                            ref_rgba[:, :, :3],
                            blur_radius=cfg.energy_blur_radius,
                            ratio_min=cfg.oidn_energy_ratio_min,
                            ratio_max=cfg.oidn_energy_ratio_max,
                        )
                    oidn_ep_ms = (time.perf_counter() - t_oep) * 1000.0
                out_rgba[:, :, :3] = denoised_rgb
                oidn_ms = (time.perf_counter() - t_oidn0) * 1000.0

            ts0 = time.perf_counter()
            out_name = os.path.basename(fc.path)
            out_exr = str(out_dir / out_name)
            diags = (
                {
                    "Temporal.ESS": ess,
                    "Temporal.Weight": meanw,
                    "Temporal.Rejected": rej,
                }
                if args.write_diagnostics
                else None
            )
            save_exr(out_exr, out_rgba, compression=args.compression, diagnostics=diags)
            if preview_dir is not None:
                png_path = str(preview_dir / (Path(out_name).stem + ".png"))
                save_preview_png(png_path, out_rgba, exposure=args.preview_exposure)
            save_ms = (time.perf_counter() - ts0) * 1000.0

            tst0 = time.perf_counter()
            if metal_backend is not None and out_rgba.flags.c_contiguous and ess.flags.c_contiguous and meanw.flags.c_contiguous and rej.flags.c_contiguous:
                rst = _CTWReportStats()
                metal_backend.lib.tw_frame_stats(
                    _f32_ptr(out_rgba),
                    _f32_ptr(ess),
                    _f32_ptr(meanw),
                    _f32_ptr(rej),
                    int(ess.size),
                    ctypes.byref(rst),
                )
                ess_mean = float(rst.ess_mean)
                ess_p10, ess_p50, ess_p90 = float(rst.ess_p10), float(rst.ess_p50), float(rst.ess_p90)
                meanw_mean = float(rst.meanw_mean)
                rej_mean = float(rst.rej_mean)
                nan_inf_count = int(rst.nan_inf_count)
            else:
                ess_mean = float(np.mean(ess))
                ess_p10, ess_p50, ess_p90 = [float(x) for x in np.percentile(ess, [10, 50, 90])]
                meanw_mean = float(np.mean(meanw))
                rej_mean = float(np.mean(rej))
                nan_inf_count = int(np.sum(~np.isfinite(out_rgba)))
            stats_ms = (time.perf_counter() - tst0) * 1000.0

            total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            warp_ms_val = float(meta["wall_ms"])
            other_ms = total_ms - (load_ms + flow_ms + warp_ms_val + oidn_ms + save_ms + stats_ms)
            rec = {
                "frame": fc.frame_number,
                "input": fc.path,
                "output": out_exr,
                "window_frames": [f.frame_number for f in window],
                "effective_spp_gain": ess_mean,
                "effective_spp_gain_p10": ess_p10,
                "effective_spp_gain_p50": ess_p50,
                "effective_spp_gain_p90": ess_p90,
                "mean_accepted_neighbor_weight": meanw_mean,
                "disocclusion_rejection_fraction": rej_mean,
                "sky_fraction": float(meta["sky_fraction"]),
                "volume_fraction": float(meta["volume_fraction"]),
                "gloss_fraction": float(meta.get("gloss_fraction", 0.0)),
                "smooth_sss_fraction": float(meta.get("smooth_sss_fraction", 0.0)),
                "energy_ratio_mean": round(float(meta.get("energy_ratio_mean", 1.0)), 6),
                "oidn_energy_ratio_mean": round(float(oidn_ep_stats["ratio_mean"]), 6),
                "load_ms": round(load_ms, 3),
                "flow_ms": round(flow_ms, 3),
                "warp_ms": round(warp_ms_val, 3),
                "warp_prep_ms": round(float(meta.get("prep_ms", 0.0)), 3),
                "warp_upload_ms": round(float(meta.get("upload_ms", 0.0)), 3),
                "warp_dispatch_ms": round(float(meta.get("dispatch_ms", 0.0)), 3),
                "warp_gpu_ms": round(float(meta["gpu_ms"]), 3),
                "warp_ep_ms": round(float(meta.get("ep_ms", 0.0)), 3),
                "warp_meta_ms": round(float(meta.get("meta_ms", 0.0)), 3),
                "oidn_ms": round(oidn_ms, 3),
                "oidn_prep_ms": round(oidn_prep_ms, 3),
                "oidn_exec_ms": round(oidn_exec_ms, 3),
                "oidn_ep_ms": round(oidn_ep_ms, 3),
                "save_ms": round(save_ms, 3),
                "stats_ms": round(stats_ms, 3),
                "other_ms": round(other_ms, 3),
                "total_ms": round(total_ms, 3),
                "nan_inf_count": nan_inf_count,
            }
            per_frame_reports.append(rec)
            if not args.quiet:
                gpu_tag = f" (gpu {rec['warp_gpu_ms']:.1f}ms)" if rec["warp_gpu_ms"] > 0 else ""
                oidn_tag = f" oidn={rec['oidn_ms']:.1f}ms" if oidn is not None else ""
                print(
                    f"  frame {fc.frame_number:>4d} (win={len(window)}): "
                    f"ESS={rec['effective_spp_gain']:.2f}x "
                    f"mean_w={rec['mean_accepted_neighbor_weight']:.3f} "
                    f"rej={rec['disocclusion_rejection_fraction']*100:.1f}% "
                    f"warp={rec['warp_ms']:.1f}ms{gpu_tag}{oidn_tag} "
                    f"total={rec['total_ms']:.1f}ms",
                    flush=True,
                )
    finally:
        if prefetch_exec is not None:
            prefetch_exec.shutdown(wait=True, cancel_futures=True)
        if metal_backend is not None:
            metal_backend.close()
        if oidn is not None:
            oidn.close()

    seq_ms = (time.perf_counter() - t_seq_start) * 1000.0
    summary = {
        "frames_processed": len(per_frame_reports),
        "resolution": resolution,
        "backend": active_backend,
        "mode": args.mode,
        "oidn": oidn.device_type_name if oidn is not None else "off",
        "radius": args.radius,
        "vector_convention": args.vector_convention,
        "interp": args.interp,
        "tonemap": tonemap_str,
        "tonemap_knee": tonemap_knee,
        "gamma": gamma,
        "demodulate": cfg.demodulate,
        "demod_eps": cfg.demod_eps,
        "energy_preserve": cfg.energy_preserve,
        "oidn_energy_preserve": cfg.oidn_energy_preserve,
        "gloss_protect": cfg.gloss_protect,
        "smooth_sss_protect": cfg.smooth_sss_protect,
        "passes_detected": first_passes,
        "mean_effective_spp_gain": (
            float(np.mean([r["effective_spp_gain"] for r in per_frame_reports]))
            if per_frame_reports
            else 0.0
        ),
        "mean_accepted_neighbor_weight": (
            float(np.mean([r["mean_accepted_neighbor_weight"] for r in per_frame_reports]))
            if per_frame_reports
            else 0.0
        ),
        "mean_disocclusion_rejection_fraction": (
            float(np.mean([r["disocclusion_rejection_fraction"] for r in per_frame_reports]))
            if per_frame_reports
            else 0.0
        ),
        "mean_load_ms": (
            round(float(np.mean([r["load_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_warp_ms": (
            round(float(np.mean([r["warp_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_warp_upload_ms": (
            round(float(np.mean([r["warp_upload_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_warp_gpu_ms": (
            round(float(np.mean([r["warp_gpu_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_warp_ep_ms": (
            round(float(np.mean([r["warp_ep_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_oidn_ms": (
            round(float(np.mean([r["oidn_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_oidn_exec_ms": (
            round(float(np.mean([r["oidn_exec_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_oidn_ep_ms": (
            round(float(np.mean([r["oidn_ep_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_save_ms": (
            round(float(np.mean([r["save_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_stats_ms": (
            round(float(np.mean([r["stats_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_other_ms": (
            round(float(np.mean([r["other_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "mean_total_ms": (
            round(float(np.mean([r["total_ms"] for r in per_frame_reports])), 3)
            if per_frame_reports
            else 0.0
        ),
        "sequence_wall_ms": round(seq_ms, 3),
        "total_nan_inf": sum(r["nan_inf_count"] for r in per_frame_reports),
    }
    report = {
        "summary": summary,
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "frames": per_frame_reports,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(
            f"[temporal_denoise] DONE: {summary['frames_processed']} frames in {seq_ms:.1f} ms | "
            f"mean ESS={summary['mean_effective_spp_gain']:.2f}x | "
            f"mean rej={summary['mean_disocclusion_rejection_fraction']*100:.1f}% | "
            f"report={report_path}",
            flush=True,
        )
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
