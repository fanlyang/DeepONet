# Historical deal.II codimension-one multigrid rebuild

The exact original application files `mg_transfer_prebuilt_codim.cc` and
`mg_constrained_dofs_codim.cc` have been recovered from
`/workspace/debug0930/debug/src/` in the retained
`fanyoung/dealii-codim:9.7.1` container. They are preserved under
`docker/surface-mg/sources/`, with SHA-256 digests in
`docker/surface-mg/recovered-files.sha256`. The previous application
CMakeLists is included beside them.

The historical deal.II changes were recovered by comparing
`/usr/src/dealii-v9.7.1-codim` with the pristine `/usr/src/dealii-v9.7.1` tree.
They add serial `Vector<double>` `<2,3>` instantiations and correct a
codimension-specific iterator in `mg_tools.cc`. The complete reproducible
patch, including the later Trilinos/PETSc MPI-vector additions, is
`docker/surface-mg/patches/dealii-9.7.1-surface-mg.patch`.

The library CMake source list already registers the existing transfer and
multigrid implementation files, so no extra deal.II CMake source registration
is needed. The exact original CMake configuration is preserved in
`docker/surface-mg/cmake/initial-cache.cmake`.

Verified tests and image information are in
`docker/surface-mg/verification/MILESTONE-A.md`. The current execution verified
Trilinos and PETSc transfer/algebra probes, but could not obtain the ONNX
Runtime C++ release bundle; the ONNX C++ smoke test remains unverified.
