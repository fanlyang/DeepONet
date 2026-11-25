# Surface multigrid image baseline

This branch is the **deal.II surface MPI multigrid baseline**, before the separate ONNX Runtime integration branch.

## Reported baseline
- Local image tag: `fanyoung/dealii-deeponet:surface-mg`
- Reported image ID: `sha256:a44b50f0d25688fc71748236aaa1c9e2aa75dcf7e2c4d84f73c66ce15552f9ea`
- deal.II install prefix: `/opt/dealii-9.7.1-surface-mg`
- deal.II 9.7.1 `<2,3>` transfer explicit instantiations for Trilinos and PETSc MPI vectors; historical serial-vector instantiations preserved.
- Reported passing: mesh/algebra probes on 1 and 2 MPI ranks for Trilinos and PETSc.
- ONNX Runtime C++ **not yet installed or verified** in that image.
- These are results reported by the user's local Codex session; this GitHub commit does not independently re-run Docker tests.

## Rebuild principles
1. Preserve recovered source modifications, source-level CMake changes (if any), build scripts and probes in Git.
2. Do not modify the already verified deal.II patch just to install neural inference dependencies.
3. Preserve the old local image until a new image is verified; never delete or push an image without explicit approval.
4. Keep the ONNX integration work on a separate branch, `ONNXImage`, derived from this `buildImage` branch.

See `docs/dealii_surface_mg_rebuild_history.md` for the historical patch investigation.
