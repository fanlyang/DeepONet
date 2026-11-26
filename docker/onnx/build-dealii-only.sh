#!/usr/bin/env bash
set -euo pipefail
src=/usr/src/dealii-v9.7.1
root=/opt/surface-mg/repo
prefix=/opt/dealii-9.7.1-surface-mg
build=/opt/surface-mg/build
mkdir -p /opt/surface-mg/logs
exec > >(tee /opt/surface-mg/logs/dealii-rebuild.log) 2>&1
test -f "$src/source/multigrid/mg_transfer_prebuilt.inst.in"
test -f "$root/cmake/initial-cache.cmake"
test -f "$root/patches/dealii-9.7.1-surface-mg.patch"
cp -a "$src" /opt/surface-mg/source
cd /opt/surface-mg/source
patch --batch --forward -p1 < "$root/patches/dealii-9.7.1-surface-mg.patch"
cmake -S /opt/surface-mg/source -B "$build" -C "$root/cmake/initial-cache.cmake" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$build" --parallel "${BUILD_JOBS:-2}"
cmake --install "$build" --prefix "$prefix"
ldconfig
test -f "$prefix/lib/cmake/deal.II/deal.IIConfig.cmake"
