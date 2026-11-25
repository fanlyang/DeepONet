# Verified deal.II surface compatibility

Library: deal.II 9.7.1, installed at `/opt/dealii-9.7.1-surface-mg`.
Image built locally: `fanyoung/dealii-deeponet:surface-mg`, ID
`sha256:a44b50f0d25688fc71748236aaa1c9e2aa75dcf7e2c4d84f73c66ce15552f9ea`.
Base image `latest` remained ID
`sha256:a45baf49fa4458b6f5912c804fcb88f8034b20f721067b5236f8000987832a23`.

The library compiled with two jobs. `nm -D -C` confirmed `<2,3>` symbols for
both backend vectors. Trilinos and PETSc each compiled and linked
`surface_mesh` and `surface_algebra`; both executables passed at 1 and 2 MPI
ranks. The transfer checks reported adjoint errors below `3e-17` at both
refinement levels, additive restriction and constant preservation passed, and
assembled-matrix/ghost checks passed. `ldd` resolved the executable's
deal.II library to `/opt/dealii-9.7.1-surface-mg/lib/libdeal_II.so.9.7.1`.

These tests do not verify a manufactured PDE solve or complete multigrid
V-cycle. The ONNX Runtime C++ SDK install was not part of this verified image;
the recipe pins an official Linux ARM64 runtime bundle and its smoke test, but
that external asset could not be downloaded in the current execution
environment. Do not treat ONNX C++ verification as passed until a fresh build
runs `install-onnxruntime.sh` and `verify.sh` successfully.
