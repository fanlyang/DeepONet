#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src=/usr/src/dealii-v9.7.1
build=/opt/surface-mg/build
prefix=/opt/dealii-9.7.1-surface-mg
mkdir -p /opt/surface-mg/logs
exec > >(tee -a /opt/surface-mg/logs/build-session.log) 2>&1
if ! test -f "$src/source/multigrid/mg_transfer_prebuilt.inst.in"; then
  printf 'Required deal.II v9.7.1 source is missing: %s\n' "$src" >&2; exit 2
fi
if ! test -f "$root/cmake/initial-cache.cmake"; then
  printf 'Committed CMake cache configuration is missing\n' >&2; exit 2
fi
rm -rf /opt/surface-mg/source
cp -a "$src" /opt/surface-mg/source
cd /opt/surface-mg/source
patch --batch --forward -p1 < "$root/patches/dealii-9.7.1-surface-mg.patch"
cmake -S /opt/surface-mg/source -B "$build" -C "$root/cmake/initial-cache.cmake" \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel "${BUILD_JOBS:-2}" 2>&1 | tee /opt/surface-mg/logs/dealii-build.log
cmake --install "$build" --prefix "$prefix" 2>&1 | tee /opt/surface-mg/logs/dealii-install.log
ldconfig
bash "$root/install-onnxruntime.sh"
DEAL_II_DIR="$prefix/lib/cmake/deal.II" \
  DEAL_II_PREFIX="$prefix" \
  BUILD_JOBS="${BUILD_JOBS:-2}" \
  PROBE_RANKS="${PROBE_RANKS:-1 2}" \
  bash "$root/verify.sh"
