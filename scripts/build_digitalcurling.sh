#!/usr/bin/env bash
# Build DigitalCurling in bundle mode with shared plugin_loader .so (for ctypes).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DC="$(cd "$ROOT/../DigitalCurling" && pwd)"
BUILD="$DC/build/linux-bundle"

if [[ -x "${HOME}/.local/bin/cmake" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "Using cmake: $(command -v cmake)"
cmake --version | head -1

cmake -S "$DC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DDIGITALCURLING_BUNDLE_PLUGINS=ON \
  -DDIGITALCURLING_BUILD_TEST=ON \
  -DDIGITALCURLING_PLUGIN_LOADER_SHARED=ON

cmake --build "$BUILD" -j"$(nproc)"

echo "Running PluginLoaderStatic tests..."
ctest --test-dir "$BUILD" --output-on-failure -R "PluginLoaderStatic"

SO="$BUILD/src/plugin-loader/libdigitalcurling_plugin_loader.so"
echo "Built: $SO"
ls -la "$SO"
