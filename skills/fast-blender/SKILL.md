---
name: fast-blender
description: Render Blender Cycles scenes, preview camera angles, iterate on lighting, or compare animation quality and speed with the fast-blender CLI on Apple Silicon.
---

# fast-blender

Run `fast-blender info --json` first. If the command is missing, use `tool/fast-blender` in the repository. If the custom binary or Metal denoiser is missing, follow the [build instructions](https://github.com/R44VC0RP/fast-blender#build-on-macos). A stock executable is only needed for comparisons or `--stock`.

Use a fresh output directory and the user's actual `.blend` file. Check the camera and requested frame range. Keep the input unchanged. Use `--dry-run --json` to verify unfamiliar arguments, and `--json` to parse the final result separately from progress.

- **Composition:** `fast-blender contact-sheet scene.blend --clay -o angles.png`
- **Still:** `fast-blender render scene.blend --frame 24 --preset hero -o still.png`
- **Motion:** `fast-blender anim scene.blend --start 1 --end 8 --preset anim-crisp -o preview`
- **Final animation:** `fast-blender anim scene.blend --start 1 --end 48 --preset anim-quality --fps 24 -o frames --mp4 shot.mp4`. MP4 encoding requires FFmpeg.

For repeated tweaks, use `fast-blender daemon start --blend scene.blend --preset hero --warm`, then `fast-blender daemon render --out preview.png --samples 32 --res-pct 50`. Use `fast-blender daemon retone --out lighter.png --exposure 0.5` for exposure changes without tracing again. Stop the daemon you started with `fast-blender daemon stop` before using a separate render command.

Prefer the default Metal GPU. Run one job at a time. A busy exit code of 2 means another Blender process is active. The first frame may take much longer while shaders compile.

Check consecutive frames for ghosting, flicker, highlights, and reflections. `anim-crisp` uses 32 samples and neighboring frames. Prefer `anim-quality` at the scene's full sample count for wet streets and moving glossy objects. `anim-turbo` trades resolution for speed; state that trade-off when using it.

Report the output path, sample count, resolution, total elapsed time, and steady seconds per frame (lower is faster). Label estimates separately from measured times. For a 10-second shot at 24 frames per second, multiply steady time by 240.
