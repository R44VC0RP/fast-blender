#!/usr/bin/env bash
# Build into this checkout only. Never patch a system Blender installation.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
base=ea53f332036791638a8c46a31390c57fa3d260c9
case "${1:-}" in
  "")       src=$root/build/blender;       out=$root/build/custom ;;
  --stock)  src=$root/build/blender-stock; out=$root/build/stock ;;
  *) echo "Usage: ./build.sh [--stock]" >&2; exit 2 ;;
esac

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  echo "This build requires an Apple Silicon Mac and an arm64 shell." >&2
  exit 1
fi
for cmd in git git-lfs cmake ninja python3 xcrun; do
  command -v "$cmd" >/dev/null || { echo "Missing build tool: $cmd" >&2; exit 1; }
done
xcrun --sdk macosx --find metal >/dev/null

if [[ ! -e "$src" ]]; then
  mkdir -p "$root/build"
  git clone --no-checkout https://projects.blender.org/blender/blender.git "$src"
  git -C "$src" lfs install --local
  GIT_LFS_SKIP_SMUDGE=1 git -C "$src" checkout --detach "$base"
fi
if [[ ! -d "$src/.git" || $(git -C "$src" rev-parse HEAD) != "$base" ]]; then
  echo "Expected a pinned Blender checkout at $src ($base). Move it aside to start fresh." >&2
  exit 1
fi

# Use only the assets and arm64 libraries at the pin; make update can advance main.
if [[ ! -f "$src/.git/fast-blender-deps" ]]; then
  git -C "$src" lfs pull --exclude='tests/**'
  GIT_LFS_SKIP_SMUDGE=1 git -C "$src" submodule update --init --checkout -- lib/macos_arm64
  git -C "$src/lib/macos_arm64" lfs install --local
  git -C "$src/lib/macos_arm64" lfs pull
  touch "$src/.git/fast-blender-deps"
fi

if [[ ${1:-} == --stock ]]; then
  git -C "$src" diff --quiet HEAD -- || { echo "Stock sources have local changes." >&2; exit 1; }
else
  patch=$root/patches/blender.patch
  if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$src" apply --index --check "$patch" || {
      echo "Patch does not match. Save local edits and move $src aside before rebuilding." >&2
      exit 1
    }
    git -C "$src" apply --index "$patch"
  fi
  ./tracks/temporal-denoise/build.sh
fi

cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CYCLES=ON -DWITH_CYCLES_DEVICE_METAL=ON -DWITH_OPENIMAGEDENOISE=ON
cmake --build "$out" --target install
"$out/bin/Blender.app/Contents/MacOS/Blender" --version
./tool/fast-blender info
