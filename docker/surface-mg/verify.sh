#!/usr/bin/env bash
set -euo pipefail
prefix="${DEAL_II_PREFIX:-/opt/dealii-9.7.1-surface-mg}"
lib="$prefix/lib/libdeal_II.so.9.7.1"
out=/opt/surface-mg/logs
mkdir -p "$out"
exec > >(tee "$out/verify-session.log") 2>&1
cmake --version; mpirun --version
python3 --version
python3 -c 'import torch,pybind11; print("torch="+torch.__version__); print("pybind11="+pybind11.__version__)'
test -f /opt/onnxruntime/include/onnxruntime_cxx_api.h
test -f /opt/onnxruntime/lib/libonnxruntime.so
cat > /tmp/ort_smoke.cpp <<'CPP'
#include <onnxruntime_cxx_api.h>
int main() { Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "surface-mg"); return 0; }
CPP
c++ -std=c++17 /tmp/ort_smoke.cpp -I/opt/onnxruntime/include -L/opt/onnxruntime/lib \
  -Wl,-rpath,/opt/onnxruntime/lib -lonnxruntime -o /tmp/ort_smoke
/tmp/ort_smoke
nm -D -C --defined-only "$lib" > "$out/exported-symbols.txt"
for need in \
  'MGTransferPrebuilt<dealii::TrilinosWrappers::MPI::Vector>::build<2, 3>' \
  'MGLevelGlobalTransfer<dealii::TrilinosWrappers::MPI::Vector>::copy_to_mg<2, dealii::TrilinosWrappers::MPI::Vector, 3>' \
  'MGLevelGlobalTransfer<dealii::PETScWrappers::MPI::Vector>::copy_to_mg<2, dealii::PETScWrappers::MPI::Vector, 3>'; do
  grep -F "$need" "$out/exported-symbols.txt"
done
for backend in TRILINOS PETSC; do
  b="/opt/surface-mg/tests-$backend"
  cmake -S "$root/compatibility" -B "$b" -DCMAKE_BUILD_TYPE=Release \
    -DSURFACE_BACKEND="$backend" -DDEAL_II_DIR="$prefix/lib/cmake/deal.II" \
    2>&1 | tee "$out/configure-$backend.log"
  cmake --build "$b" --parallel "${BUILD_JOBS:-2}" 2>&1 | tee "$out/probe-build-$backend.log"
  read -r -a counts <<< "${PROBE_RANKS:-1 2}"
  for n in "${counts[@]}"; do
    for exe in surface_mesh surface_algebra; do
      LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}" mpirun --allow-run-as-root -np "$n" "$b/$exe" \
        2>&1 | tee "$out/${backend}-${exe}-${n}.log"
    done
  done
  ldd "$b/surface_algebra" | grep libdeal_II | tee "$out/${backend}-runtime-library.log"
done
