#!/usr/bin/env bash
set -euo pipefail
version="${ONNXRUNTIME_VERSION:-v1.23.2}"
work="/opt/surface-mg/onnxruntime-src"
prefix=/opt/onnxruntime
if ! test -d "$work/.git"; then
  git clone --depth 1 --branch "$version" https://github.com/microsoft/onnxruntime.git "$work"
fi
cd "$work"
./build.sh --config Release --build_shared_lib --parallel "${BUILD_JOBS:-2}" \
  --skip_tests --cmake_extra_defines \
  "CMAKE_INSTALL_PREFIX=$prefix" onnxruntime_BUILD_UNIT_TESTS=OFF
cmake --install "$work/build/Linux/Release" --prefix "$prefix"
ldconfig
