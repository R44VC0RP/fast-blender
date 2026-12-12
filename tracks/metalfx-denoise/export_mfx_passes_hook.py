#!/usr/bin/env python3
"""Blender 5.4 --python hook: export Cycles denoising guide passes + per-frame camera matrices.

Leaves all scene shaders, lighting, bounces, exposure, color management, and volumes untouched
(unless explicitly invoked with `--mblur-mode vector_pass_only` to render a fast 1-spp companion
motion-vector EXR pass for scenes where use_motion_blur=True).

Enables on every active ViewLayer:
  - Depth (Z)                               -> ViewLayer.Depth.Z (primary camera-Z linear depth)
  - Normal                                  -> ViewLayer.Normal.XYZ (multi-sample world-space normal)
  - Vector                                  -> ViewLayer.Vector.XYZW (backward .xy + forward .zw)
  - IndexOB (Object Index)                  -> ViewLayer.IndexOB.X
  - Denoising Data (denoising_store_passes) -> Denoising Albedo, Denoising Specular Albedo,
                                               Denoising Normal, Denoising Roughness, Denoising Depth
  - Denoising Motion (when motion blur off) -> Denoising Backward Motion (incl. sky pan!),
                                               Denoising Specular Motion

Logs per-frame evaluated 4x4 row-major camera matrices to `cameras.json` via a persistent
`render_pre` handler (`world_to_view`, Metal `view_to_clip_reversed_z`, `view_to_clip_standard_z`,
and raw `view_to_clip_opengl`, plus clip planes, FOV, lens, shift, resolution, jitter).

Example:
  Blender -b scene.blend --factory-startup -noaudio \\
      --python export_mfx_passes_hook.py -s 1 -e 24 -a -- \\
      --cycles-device METAL --output /tmp/seq_16/frame_#### --samples 16 --use-denoising 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

_HANDLER_TAG = "_metalfx_export_cameras_handler"


def parse_hook_args(argv: List[str]) -> argparse.Namespace:
    tail = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(
        prog="export_mfx_passes_hook.py",
        description="Enable Blender 5.4 Cycles MetalFX guide passes and log per-frame cameras.json.",
    )
    p.add_argument(
        "--output",
        default=os.environ.get("MFX_OUTPUT_PATH", ""),
        help="Override scene.render.filepath (e.g. /out/frame_####).",
    )
    p.add_argument(
        "--cameras-out",
        default=os.environ.get("MFX_CAMERAS_OUT", ""),
        help="Output path for cameras.json (default: <output_dir>/cameras.json).",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=int(os.environ["MFX_SAMPLES"]) if os.environ.get("MFX_SAMPLES") else None,
        help="Optional override for scene.cycles.samples.",
    )
    p.add_argument(
        "--use-denoising",
        choices=("keep", "0", "1"),
        default=os.environ.get("MFX_USE_DENOISING", "keep"),
        help="keep (default), 0 (raw noisy Combined), or 1 (store OIDN Combined + Noisy Image).",
    )
    p.add_argument(
        "--follow-reflections",
        choices=("keep", "0", "1"),
        default=os.environ.get("MFX_FOLLOW_REFLECTIONS", "0"),
        help=(
            "Set view_layer.cycles.denoising_pass_follow_reflections. "
            "0 (default, recommended for MetalFX): primary camera-Z Denoising Depth & first-bounce guides; "
            "1/keep: Blender default OIDN behavior."
        ),
    )
    p.add_argument(
        "--albedo-roughness-weighting",
        choices=("keep", "0", "1"),
        default=os.environ.get("MFX_ALBEDO_ROUGHNESS_WEIGHTING", "0"),
        help=(
            "Set view_layer.cycles.denoising_pass_use_albedo_roughness_weighting. "
            "0 (default, recommended for MetalFX per WWDC25 211): clean diffuse vs metallic/specular albedo split; "
            "1/keep: roughness-blended OIDN split."
        ),
    )
    p.add_argument(
        "--exr-codec",
        choices=("ZIP", "ZIPS", "PIZ", "NONE", "RLE", "PXR24"),
        default=os.environ.get("MFX_EXR_CODEC", "ZIP").upper(),
        help="Lossless OpenEXR codec (default: ZIP; never use lossy DWAA/DWAB on guide passes).",
    )
    p.add_argument(
        "--mblur-mode",
        choices=("warn", "disable_mblur", "vector_pass_only"),
        default=os.environ.get("MFX_MBLUR_MODE", "warn"),
        help=(
            "Handle Cycles 5.4 mutual exclusion between motion blur and Vector/Denoising Motion passes: "
            "warn (default, leave motion blur untouched), disable_mblur, or vector_pass_only (1-spp 0-bounce)."
        ),
    )
    p.add_argument(
        "--resolution-scale",
        type=float,
        default=None,
        help="Optional resolution multiplier (e.g. 0.6667 to render 720p from a 1080p scene for 1.5x MetalFX upscale).",
    )
    args, _ = p.parse_known_args(tail)
    return args


def _mat4_to_rows(mat: Any) -> List[List[float]]:
    return [[float(mat[r][c]) for c in range(4)] for r in range(4)]


def _opengl_to_metal_rows(gl_rows: List[List[float]], reversed_z: bool) -> List[List[float]]:
    out = [list(r) for r in gl_rows]
    if reversed_z:
        out[2] = [0.5 * (gl_rows[3][c] - gl_rows[2][c]) for c in range(4)]
    else:
        out[2] = [0.5 * (gl_rows[2][c] + gl_rows[3][c]) for c in range(4)]
    return out


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def _resolve_output_dir(filepath: str) -> str:
    expanded = os.path.abspath(filepath.replace("#", "0"))
    if filepath.endswith(("/", os.sep)):
        return expanded
    return os.path.dirname(expanded) or os.getcwd()


def configure_scene_and_install_handler(args: argparse.Namespace) -> None:
    import bpy  # type: ignore
    from mathutils import Matrix, Vector  # type: ignore

    scene = bpy.context.scene
    rd = scene.render
    cscene = scene.cycles

    if args.output:
        out_dir = _resolve_output_dir(args.output)
        os.makedirs(out_dir, exist_ok=True)
        rd.filepath = args.output
    else:
        out_dir = _resolve_output_dir(bpy.path.abspath(rd.filepath))

    if args.resolution_scale is not None:
        if args.resolution_scale <= 0.0:
            raise ValueError(f"--resolution-scale must be > 0, got {args.resolution_scale}")
        rd.resolution_x = max(16, int(round(rd.resolution_x * args.resolution_scale)))
        rd.resolution_y = max(16, int(round(rd.resolution_y * args.resolution_scale)))

    # Blender 5.4 requires media_type='MULTI_LAYER_IMAGE' before file_format='OPEN_EXR_MULTILAYER'.
    img = rd.image_settings
    if hasattr(img, "media_type"):
        img.media_type = "MULTI_LAYER_IMAGE"
    img.file_format = "OPEN_EXR_MULTILAYER"
    img.color_depth = "32"
    img.color_mode = "RGBA"
    if hasattr(img, "exr_codec"):
        img.exr_codec = args.exr_codec
    rd.use_file_extension = True

    scene_mblur = bool(rd.use_motion_blur)
    if args.mblur_mode == "vector_pass_only":
        print(
            "[mfx_hook] MODE=vector_pass_only: configuring fast 1-spp 0-bounce "
            "companion motion-vector EXR pass (use_motion_blur=False).",
            flush=True,
        )
        rd.use_motion_blur = False
        cscene.samples = 1
        if hasattr(cscene, "use_adaptive_sampling"):
            cscene.use_adaptive_sampling = False
        cscene.use_denoising = False
        cscene.max_bounces = 0
        cscene.diffuse_bounces = 0
        cscene.glossy_bounces = 0
        cscene.transmission_bounces = 0
        cscene.volume_bounces = 0
        cscene.transparent_max_bounces = 4
    else:
        if args.samples is not None:
            cscene.samples = max(1, int(args.samples))
        if args.use_denoising == "0":
            cscene.use_denoising = False
        elif args.use_denoising == "1":
            cscene.use_denoising = True

        if scene_mblur:
            if args.mblur_mode == "disable_mblur":
                print(
                    "[mfx_hook] INFO: disabled scene.render.use_motion_blur per --mblur-mode disable_mblur "
                    "so Cycles exports Vector and Denoising Backward Motion passes.",
                    flush=True,
                )
                rd.use_motion_blur = False
            else:
                print(
                    "[mfx_hook] WARNING: scene.render.use_motion_blur is True! "
                    "Cycles 5.4 suppresses Vector & Denoising Backward Motion while motion blur is active. "
                    "Leaving use_motion_blur=True untouched. Run a fast companion pass with "
                    "`-- --mblur-mode vector_pass_only` and pass `--vector-dir` to metalfx_denoise.py.",
                    flush=True,
                )

    follow_refl_recorded: Optional[bool] = None
    alb_rw_recorded: Optional[bool] = None
    enabled_layers: List[str] = []

    for vl in scene.view_layers:
        if not vl.use:
            continue
        vl.use_pass_z = True
        vl.use_pass_normal = True
        vl.use_pass_vector = True
        vl.use_pass_object_index = True

        cvl = getattr(vl, "cycles", None)
        if cvl is not None:
            if hasattr(cvl, "denoising_store_passes"):
                cvl.denoising_store_passes = True
            if hasattr(cvl, "denoising_store_motion_passes"):
                if not (rd.use_motion_blur and vl.use_motion_blur):
                    cvl.denoising_store_motion_passes = True
            if hasattr(cvl, "denoising_pass_follow_reflections"):
                if args.follow_reflections in ("0", "1"):
                    cvl.denoising_pass_follow_reflections = (args.follow_reflections == "1")
                if follow_refl_recorded is None:
                    follow_refl_recorded = bool(cvl.denoising_pass_follow_reflections)
            if hasattr(cvl, "denoising_pass_use_albedo_roughness_weighting"):
                if args.albedo_roughness_weighting in ("0", "1"):
                    cvl.denoising_pass_use_albedo_roughness_weighting = (
                        args.albedo_roughness_weighting == "1"
                    )
                if alb_rw_recorded is None:
                    alb_rw_recorded = bool(cvl.denoising_pass_use_albedo_roughness_weighting)
        enabled_layers.append(vl.name)

    cameras_path = (
        os.path.abspath(os.path.expanduser(args.cameras_out))
        if args.cameras_out
        else os.path.join(out_dir, "cameras.json")
    )

    state: Dict[str, Any] = {
        "schema_version": 1,
        "generator": "export_mfx_passes_hook.py",
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "matrix_order": "row_major",
        "view_space": "right_handed_blender (+X right, +Y up, -Z forward)",
        "clip_space": "metal_ndc (x,y in [-1,1], +Y up, z in [0,1])",
        "depth_convention": "metal_reversed_z",
        "scene_name": scene.name,
        "blend_file": bpy.data.filepath,
        "fps": float(rd.fps) / max(float(rd.fps_base), 1e-9),
        "denoising_pass_options": {
            "follow_reflections": follow_refl_recorded,
            "use_albedo_roughness_weighting": alb_rw_recorded,
        },
        "frames": {},
    }

    # Remove any prior handler installed by this hook before adding a fresh one.
    handlers = bpy.app.handlers.render_pre
    for existing in list(handlers):
        if getattr(existing, _HANDLER_TAG, False):
            handlers.remove(existing)

    @bpy.app.handlers.persistent
    def _log_camera_pre(scn: Any, depsgraph: Any = None) -> None:
        cam_obj = scn.camera
        if cam_obj is None:
            print(
                f"[mfx_hook] WARN: frame {scn.frame_current} has no active scene.camera.",
                flush=True,
            )
            return
        dg = depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get()
        cam_eval = cam_obj.evaluated_get(dg)
        cam_data = cam_eval.data

        r = scn.render
        scale_pct = float(r.resolution_percentage) / 100.0
        res_x = max(1, int(round(r.resolution_x * scale_pct)))
        res_y = max(1, int(round(r.resolution_y * scale_pct)))

        # Clear object scale to match Cycles transform_clear_scale (intern/cycles/blender/camera.cpp:405).
        loc, rot, _scl = cam_eval.matrix_world.decompose()
        cam_world = Matrix.LocRotScale(loc, rot, Vector((1.0, 1.0, 1.0)))
        world_to_view = cam_world.inverted()

        proj_gl = cam_eval.calc_matrix_camera(
            dg,
            x=res_x,
            y=res_y,
            scale_x=float(r.pixel_aspect_x),
            scale_y=float(r.pixel_aspect_y),
        )
        gl_rows = _mat4_to_rows(proj_gl)
        rev_rows = _opengl_to_metal_rows(gl_rows, reversed_z=True)
        std_rows = _opengl_to_metal_rows(gl_rows, reversed_z=False)

        fnum = int(scn.frame_current)
        state["frames"][str(fnum)] = {
            "frame": fnum,
            "subframe": float(scn.frame_subframe),
            "camera_name": cam_obj.name,
            "camera_type": str(cam_data.type),
            "resolution_x": res_x,
            "resolution_y": res_y,
            "pixel_aspect_x": float(r.pixel_aspect_x),
            "pixel_aspect_y": float(r.pixel_aspect_y),
            "clip_start": float(cam_data.clip_start),
            "clip_end": float(cam_data.clip_end),
            "lens_mm": float(getattr(cam_data, "lens", 0.0)),
            "ortho_scale": float(getattr(cam_data, "ortho_scale", 0.0)),
            "sensor_width": float(cam_data.sensor_width),
            "sensor_height": float(cam_data.sensor_height),
            "sensor_fit": str(cam_data.sensor_fit),
            "angle_x": float(getattr(cam_data, "angle_x", 0.0)),
            "angle_y": float(getattr(cam_data, "angle_y", 0.0)),
            "shift_x": float(cam_data.shift_x),
            "shift_y": float(cam_data.shift_y),
            "jitter_x": 0.0,
            "jitter_y": 0.0,
            "pre_exposure": 1.0,
            "world_to_view": _mat4_to_rows(world_to_view),
            "view_to_clip": rev_rows,
            "view_to_clip_reversed_z": rev_rows,
            "view_to_clip_standard_z": std_rows,
            "view_to_clip_opengl": gl_rows,
            "frame_path": r.frame_path(frame=fnum),
        }
        _atomic_write_json(cameras_path, state)

    setattr(_log_camera_pre, _HANDLER_TAG, True)
    handlers.append(_log_camera_pre)

    print(
        f"[mfx_hook] Configured MultiLayer EXR 32f ({img.exr_codec}) -> '{rd.filepath}' | "
        f"cameras -> '{cameras_path}' | layers={enabled_layers} | "
        f"res={rd.resolution_x}x{rd.resolution_y} ({rd.resolution_percentage}%) | "
        f"samples={cscene.samples} | use_denoising={cscene.use_denoising} | "
        f"use_motion_blur={rd.use_motion_blur} | "
        f"follow_reflections={follow_refl_recorded} | "
        f"albedo_roughness_weighting={alb_rw_recorded}",
        flush=True,
    )


def main() -> int:
    if "bpy" not in sys.modules:
        try:
            import bpy  # type: ignore  # noqa: F401
        except ImportError:
            argv = sys.argv[1:] if "--" in sys.argv else ["--", *sys.argv[1:]]
            args = parse_hook_args(argv)
            print(
                "export_mfx_passes_hook.py must be invoked via Blender:\n"
                "  Blender -b scene.blend --factory-startup -noaudio "
                "--python export_mfx_passes_hook.py -s 1 -e 24 -a -- "
                "--output /path/frame_#### --samples 16 --use-denoising 0\n"
                f"Parsed hook args: {vars(args)}"
            )
            return 0
    args = parse_hook_args(sys.argv)
    configure_scene_and_install_handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())