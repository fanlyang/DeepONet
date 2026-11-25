# ONNX Runtime C++ integration for surface-mg

This branch `ONNXImage` starts from `buildImage`. It **does not** modify the verified deal.II `<2,3>` MPI multigrid patch.

## Goal
Keep **Python, PyTorch and pybind11** as the reference inference backend; add **ONNX Runtime C++** as the deployment candidate for the learned DeepONet/CNN smoother. Preserve MPI, Trilinos, PETSc and assembled sparse matrices.

## Prerequisites
- Docker Desktop with Linux ARM64 support (on the original Mac environment).
- The verified local image `fanyoung/dealii-deeponet:surface-mg` (image ID recorded in `docs/surface_mg_baseline.md`).
- Access to public ONNX Runtime GitHub sources and submodules. Never hard-code credentials in Docker build files.
- A separate, verified checkpoint and matching PyTorch model definition for model-level validation.

## Developer commands

```bash
git clone https://github.com/fanlyang/DeepONet.git
cd DeepONet
git fetch origin
git switch ONNXImage
docker image inspect fanyoung/dealii-deeponet:surface-mg
docker run --rm fanyoung/dealii-deeponet:surface-mg python3 -c 'import torch, pybind11; print(torch.__version__, pybind11.__version__)'
```

### Source access diagnostics
If `git clone` prompts for a username on public GitHub, inspect URL rewrite rules and credentials **without printing secrets**:

```bash
git config --show-origin --get-regexp '^url\..*\.insteadof$' || true
git ls-remote https://github.com/microsoft/onnxruntime.git refs/tags/v1.23.2
```

ONNX Runtime source checkout, if reachable:

```bash
git clone --branch v1.23.2 --depth 1 https://github.com/microsoft/onnxruntime.git
cd onnxruntime
git submodule update --init --recursive
```

The ONNX Runtime version is pinned to `v1.23.2`; validate its availability and build requirements in the target environment. The example below is a starting point and **has not been executed here**:

```bash
./build.sh --config Release --build_shared_lib --parallel 2 --skip_tests
```

Consult `./build.sh --help` and official ONNX Runtime documentation for the version-specific Linux ARM64 flags and dependency requirements. Use a separate installation prefix, e.g. `/opt/onnxruntime`, and retain the native C++ headers and shared library.

## CMake integration

Add **optional** backends to the application's existing `CMakeLists.txt` (not deal.II's library CMake):

```cmake
option(ENABLE_ONNX "Enable ONNX Runtime C++ inference" ON)
option(ENABLE_PYBIND "Enable pybind11/PyTorch reference inference" ON)

if(ENABLE_ONNX)
  find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS /opt/onnxruntime/include
    PATH_SUFFIXES onnxruntime/core/session)
  find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS /opt/onnxruntime/lib)
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime C++ headers or library not found")
  endif()
  target_include_directories(YOUR_SOLVER_TARGET PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
  target_link_libraries(YOUR_SOLVER_TARGET PRIVATE "${ONNXRUNTIME_LIBRARY}")
endif()
```

Replace `YOUR_SOLVER_TARGET` with the actual executable target and inspect the current pybind11/Python linkage before modifying it. This is a reference snippet, **not** a drop-in patch.

## Required Codex implementation tasks

1. Inspect existing repository build files and the already working image. Do not rebuild deal.II unless essential.
2. Diagnose public GitHub source download and identify a reproducible ARM64-compatible ONNX Runtime v1.23.2 build method.
3. Add `docker/onnx/Dockerfile`, a build script, a verification script, a minimal ONNX Runtime C++ smoke test, and a complete pinned dependency manifest.
4. Build under a **candidate** tag, `fanyoung/dealii-deeponet:surface-mg-onnx-test`, without overwriting `surface-mg`.
5. Verify pybind11/PyTorch import, native ONNX Runtime API inference, and 1-/2-rank MPI probes.
6. If a trained checkpoint and matching model definition are present, export the real model to ONNX and compare PyTorch, ONNX Runtime Python (if installed), and ONNX Runtime C++ on identical inputs. Preserve residual normalization, patch slot order, coordinates, Fourier trunk and dtype.
7. Add a common C++ learned-smoother interface with optional backends; initialize inference sessions once per process, not every V-cycle.
8. Commit the actual tested Dockerfile, CMake changes, source files, build scripts and logs to `ONNXImage`.
9. Report image ID, complete reproducible build commands, ONNX version, tests and Git SHA.
10. Do **not** delete any old image, push to Docker Hub, or promote the candidate tag without user approval.

## Current status
This file is a **plan and command reference only**. No ONNX Runtime C++ build, trained-model equivalence test, or Docker image build was run by the GitHub file commit.
