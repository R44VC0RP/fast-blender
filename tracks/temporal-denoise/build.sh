#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK="$(xcrun --sdk macosx --show-sdk-path)"

echo "[1/2] Compiling temporal_warp.metal -> temporal_warp.metallib"
xcrun -sdk macosx metal -O2 -Wall -Wextra -Werror -c "$DIR/temporal_warp.metal" -o "$DIR/temporal_warp.air"
xcrun -sdk macosx metallib "$DIR/temporal_warp.air" -o "$DIR/temporal_warp.metallib"
rm -f "$DIR/temporal_warp.air"

echo "[2/2] Compiling temporal_warp.mm -> libtemporal_warp.dylib"
xcrun --sdk macosx clang++ -std=c++17 -O3 -Wall -Wextra -Werror -fobjc-arc -dynamiclib \
    -isysroot "$SDK" \
    -mmacosx-version-min=15.0 \
    -install_name "@loader_path/libtemporal_warp.dylib" \
    -framework Metal -framework Foundation \
    "$DIR/temporal_warp.mm" \
    -o "$DIR/libtemporal_warp.dylib"
