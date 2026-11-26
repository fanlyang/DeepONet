# Surface Laplace-Beltrami MG: ONNX Runtime C++ deployment image

Status: **build recipe committed; ARM64 Docker build NOT verified by this authoring environment** (Docker unavailable). This does **not** claim that a real trained smoother has been exported or integrated into multigrid.

## Existing validated surface-MG image (fast path)
```bash
git switch ONNXImage
bash docker/onnx/build.sh reuse
```
This builds a **new** local image `fanyoung/dealii-deeponet:surface-ONNX-candidate` from `fanyoung/dealii-deeponet:surface-mg`; it does not overwrite the old image, modify deal.II, or push to Docker Hub. Installs the official ONNX Runtime 1.23.2 Linux ARM64 C++ SDK, and uses installed Python/PyTorch/pybind11 for reference inference. The smoke test checks actual C++ ONNX and embedded PyTorch tensor inference.

## Full deal.II rebuild from pristine source
```bash
git switch ONNXImage
BUILD_JOBS=2 bash docker/onnx/build.sh rebuild-dealii
```
Requires the upstream deal.II 9.7.1 tree at `/usr/src/dealii-v9.7.1` in `fanyoung/dealii-deeponet:latest` and enough RAM/disk. Reapplies `docker/surface-mg/patches/dealii-9.7.1-surface-mg.patch` using `cmake/initial-cache.cmake`, installs to `/opt/dealii-9.7.1-surface-mg`, then installs ONNX Runtime. Retains MPI, PETSc, Trilinos, and assembled-matrix capabilities if all dependencies in the base image are present. **This path has not yet been executed.**

## Verifications required before promotion
- Image build and C++ PyTorch / ONNX smoke test pass (test prints `PYTORCH_INFERENCE=PASS` and `ONNX_CPP_INFERENCE=PASS`).
- Independently compile and run torus distributed PETSc CG+MG solver with 1/2/4 ranks, compare numerical convergence at 16,384, 65,536 and 262,144 DoFs.
- Export the **real** trained CNN/DeepONet checkpoint with the matching architecture and preprocessing; validate ONNX vs PyTorch on the *same* 1024-DoF patch residuals, coordinate encoding, normalization, periodic slot mapping, and Fourier trunk. No checkpoint is bundled here.
- Integrate `include/onnx_patch_smoother.h` into the solver's multigrid smoothing callback, preserving the original Jacobi baseline, timing *full smoothing* (including residual matvec), inference, transfers, coarse solve, and overall solve. The header only provides an evaluator; it is **not yet called by the solver**.
- Run repeated timed solves using the same tolerance and report median speedups and any accuracy/iteration changes.

The new image is a **candidate** until these tests pass. No images are deleted, no docker registry push is performed.
