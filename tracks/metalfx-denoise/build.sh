#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK="$(xcrun --sdk macosx --show-sdk-path)"
CXX="$(xcrun --sdk macosx --find clang++)"

COMMON_FLAGS=(
    -std=c++17
    -O3
    -fobjc-arc
    -Wall
    -Wextra
    -Werror
    -isysroot "$SDK"
    -mmacosx-version-min=26.0
    -framework Metal
    -framework MetalFX
    -framework Foundation
)

echo "[1/2] Compiling metalfx_denoise.mm -> libmetalfx_denoise.dylib"
"$CXX" "${COMMON_FLAGS[@]}" \
    -dynamiclib \
    -install_name "@loader_path/libmetalfx_denoise.dylib" \
    "$DIR/metalfx_denoise.mm" \
    -o "$DIR/libmetalfx_denoise.dylib"

echo "[2/2] Compiling metalfx_denoise.mm -> metalfx_denoise (CLI)"
"$CXX" "${COMMON_FLAGS[@]}" \
    -DMFX_BUILD_CLI \
    "$DIR/metalfx_denoise.mm" \
    -o "$DIR/metalfx_denoise"

chmod +x "$DIR/metalfx_denoise"
echo "Built successfully (SDK: $SDK):"
ls -lh "$DIR/libmetalfx_denoise.dylib" "$DIR/metalfx_denoise"
