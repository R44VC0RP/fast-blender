# fast-blender

Render Cycles animations from the command line on Apple Silicon. `fast-blender` builds a patched Blender 5.4 Alpha, keeps scene data in memory between frames, and can use motion vectors from nearby frames to denoise the animation on Metal.

Start with **`anim-crisp`** for a short preview. For a final shot with moving reflections, glass, or fine surface detail, try **`anim-quality`**. It uses the scene's sample count and denoises each frame independently.

## Build on macOS

Tested on an Apple M5 Ultra with macOS 27.2.1 and Xcode 27.2. This is an experimental source build. It installs under this checkout's `build/` directory, alongside any Blender you already have.

1. Install full Xcode, open it once, and select it under **Settings → Locations → Command Line Tools**. Install the Metal Toolchain from Xcode's Components settings if `xcrun --find metal` fails.
2. Install the build tools and clone this repository:

   ```sh
   brew install git git-lfs cmake ninja
   git clone https://github.com/R44VC0RP/fast-blender.git
   cd fast-blender
   ```

3. Build Blender and the temporal denoiser, then put the CLI on your path for this shell:

   ```sh
   ./build.sh
   export PATH="$PWD/tool:$PATH"
   fast-blender info
   ```

The first build downloads several gigabytes of source and precompiled libraries. `info` should find **Custom bin**, **Blender Py**, and **pre-oidn**. Stock Blender, MetalFX and FFmpeg are optional. The CLI uses Python 3.9+ and Blender's bundled Python for image processing. No separate Python environment is required.

## Render a shot

Replace `scene.blend` with a scene with an active camera. Use a new output directory for each run.

```sh
# Check the framing, then render a single still.
fast-blender contact-sheet scene.blend --clay -o angles.png
fast-blender render scene.blend --frame 24 --preset hero -o still.png

# Render 48 consecutive frames. Both endpoints are included.
fast-blender anim scene.blend --start 1 --end 48 --res 1920x1080 \
  --preset anim-crisp -o frames

# For H.264 output, install FFmpeg first: brew install ffmpeg
fast-blender anim scene.blend --start 1 --end 48 --preset anim-quality \
  --samples 96 -o final --mp4 shot.mp4 --fps 24
```

`anim` writes graded PNGs and `fast_blender_anim.json`. Temporal presets also write linear EXRs in `exr/`. Add `--keep-exr` to retain the raw multilayer inputs, or to save EXRs from a single-frame denoiser. The input scene is opened read-only.

Use `--dry-run --json` to inspect a render plan. For a real run, `--json` sends progress to stderr and the result to stdout. `fast-blender anim --help` lists camera, resolution, compositor and device overrides.

### Presets

| Preset | Samples | Use |
| --- | ---: | --- |
| `anim-crisp` (animation default) | 32 | Native resolution, up to five frames of temporal input followed by Open Image Denoise (OIDN) |
| `anim-quality` | Scene | Native resolution, radiance caches and per-frame OIDN |
| `anim-fast` | 16 | Quick native-resolution motion checks |
| `anim-turbo` | 24 | Trace at two-thirds width and height, then upscale 1.5× |
| `anim-exact` | Scene | Animation reference with radiance caches off |
| `hero` (still default) | Scene | Final still with radiance caches |
| `exact` | Scene | Still reference with radiance caches off |

For the closest reference, add `--strict-stock-rr` to `exact` or `anim-exact` to disable the shadow sampling shortcut. These presets don't guarantee bit-identical results. Compare moving frames as well as stills: a temporal denoiser can soften a reflection even when the rest of the frame looks sharp.

### Iterate without restarting Blender

```sh
fast-blender daemon start --blend scene.blend --preset hero --warm
fast-blender daemon render --out preview.png --samples 32 --res-pct 50
fast-blender daemon retone --out brighter.png --exposure 0.5
fast-blender daemon stop
```

`retone` reuses the last linear render. Stop the daemon before a separate render or benchmark. The CLI exits with code `2` when another Blender process is active.

For coding agents, [the fast-blender skill](skills/fast-blender/SKILL.md) covers the same workflow. Make `fast-blender` available on the agent's `PATH` and copy the `skills/fast-blender` directory into its skills folder.

## Compare with stock Blender

Build the unmodified **same revision** once, or point `FAST_BLENDER_STOCK` at its executable:

```sh
./build.sh --stock
fast-blender compare scene.blend --mode anim --start 1 --end 8 \
  --preset anim-quality --stock-samples 96 --samples 96 \
  --res 960x540 --split-png -o comparison
```

Read `comparison/compare_report.json` and inspect both sequences. Lower **seconds per frame** and higher **PSNR** (image similarity, in dB) are better. `steady_effective_spf` in the animation report includes frame setup, rendering, saving and warm post-processing. `total_wall_s` includes startup and optional video encoding. Multiply steady time by 240 for an estimate of a 10-second clip at 24 frames per second.

On one 960×540 cloud shot, the M5 Ultra measured 180.5 seconds per frame with stock Blender at 96 samples, 23.16 with `anim-quality` at 96 samples, and 10.13 with `anim-crisp` at 32 samples. Those are roughly 12 hours, 93 minutes and 41 minutes for 240 frames. These are short-run projections. The cloud shot benefits unusually strongly from volume caching; lowering the sample count also changes the image. On a native 1080p rain shot, the latest queue scheduling change alone made less than a 1% difference.

### Optional components

- `./tracks/metalfx-denoise/build.sh` builds the experimental MetalFX 4 backend for compatible Macs. Select it with `--denoiser metalfx`. Check brightness against a reference before using it for a sequence.
- `FAST_BLENDER_SUPER` and `FAST_BLENDER_STOCK` take paths to Blender **executables** inside `Blender.app/Contents/MacOS/`. `FAST_BLENDER_PYTHON` overrides the bundled Python interpreter. `FFMPEG_BIN` overrides FFmpeg.

## Contributing

Fork the repo, create a branch, and open a pull request with a short description and a command that reproduces the change. The [CLI](tool/fast-blender) owns the presets, [daemon](daemon/) keeps Blender warm, and [temporal denoiser](tracks/temporal-denoise/) contains the Python and Metal code. Rebuild the latter with `./tracks/temporal-denoise/build.sh`.

The [engine patch](patches/blender.patch) applies to [Blender `ea53f332036`](https://projects.blender.org/blender/blender/commit/ea53f332036791638a8c46a31390c57fa3d260c9). `./build.sh` stages the patch in a separate checkout at `build/blender`. To change Cycles, edit that checkout and rebuild from the fast-blender root:

```sh
cmake --build build/custom --target install
git -C build/blender diff --check HEAD -- intern/cycles source/creator/creator_signals.cc
git -C build/blender diff --full-index --binary --no-renames HEAD \
  -- intern/cycles source/creator/creator_signals.cc > patches/blender.patch
```

Stage new engine files in `build/blender` before exporting the diff so Git includes them. Keep its `HEAD` at the pinned revision. Commit the resulting patch in **fast-blender**. If an update no longer applies cleanly, save your changes and move the old `build/` aside before rebuilding.

For performance changes, include the chip, macOS and Xcode versions, scene settings, frame range, samples, and before/after timings. Warm both builds, run one GPU workload at a time, and test at least two unrelated scenes. Check for flicker, lost detail and brightness shifts. Call out any change to sampling, bias or resolution.

## License

The CLI, daemon, denoisers and build scripts are distributed under [GPL-3.0-or-later](LICENSE). The patch modifies Blender Foundation sources: Cycles changes follow [Apache-2.0](LICENSES/Apache-2.0.txt) and the background signal change follows [GPL-2.0-or-later](LICENSES/GPL-2.0-or-later.txt), as indicated by the upstream source headers. Blender and its dependencies retain their [upstream licenses](https://projects.blender.org/blender/blender/src/commit/ea53f332036791638a8c46a31390c57fa3d260c9/release/license). This is an independent project.
