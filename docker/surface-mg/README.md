# Rebuild deal.II 9.7.1 surface multigrid image (Linux ARM64)

This directory contains the recovered August 2026 source files, an exact patch
against pristine deal.II 9.7.1, a repeatable two-job build, and MPI probes.
The target branch is `buidImage`. The recipe starts from the existing
`fanyoung/dealii-deeponet:latest`, preserves its dependencies and installs the
patched library under a separate prefix. It does not push an image.

## Recovered originals and source changes

` sources/mg_transfer_prebuilt_codim.cc` and
`sources/mg_constrained_dofs_codim.cc` were copied byte-for-byte from
`/workspace/debug0930/debug/src/` in the retained container created from
`fanyoung/dealii-codim:9.7.1`. SHA-256 digests are recorded beside them in
`recovered-files.sha256`. The original application CMakeLists is also retained
as `sources/recovered-project-CMakeLists.txt`; it registers those two files as
solver sources. These exact application files instantiate the serial
`Vector<double>` codimension implementation and are preserved as historical
sources; the library build uses the upstream `.cc` translation units instead.

The exact diff against `/usr/src/dealii-v9.7.1` is
`patches/dealii-9.7.1-surface-mg.patch`. It contains the recovered generated
instantiations for `Vector<double>`, the `DoFHandler<dim,spacedim>` neighbor
fix in `mg_tools.cc`, and added `<2,3>` instantiations of `MGTransferPrebuilt`
and `MGLevelGlobalTransfer` for Trilinos and PETSc MPI vectors. The library's
existing `source/multigrid/CMakeLists.txt` already compiles the changed `.cc`
files; no new source registration is needed. `cmake/initial-cache.cmake` and
`cmake/original-feature-manifest.json` preserve the dependency/configuration
settings from the patched base image. The previous generated source already
contains the `<2,3>` `MGConstrainedDoFs::initialize` and
`MGTools::extract_inner_interface_dofs` instantiations; the patch does not
redeclare them.

## Fresh-machine build commands

```bash
git clone https://github.com/fanlyang/DeepONet.git
cd DeepONet
git switch buidImage

docker pull --platform linux/arm64 fanyoung/dealii-deeponet:latest
BUILD_JOBS=2 PROBE_RANKS='1 2' bash docker/surface-mg/build.sh
```

`build.sh` starts a temporary ARM64 container from the original tag, copies
only the committed build directory into it, applies the patch, configures
CMake from the committed cache, compiles, installs, runs verification, and then
creates the local `fanyoung/dealii-deeponet:surface-mg` image using
`docker commit`. It refuses to overwrite an existing `surface-mg` tag. To
build with Docker's conventional builder instead:

```bash
docker build --platform linux/arm64 --build-arg BASE_IMAGE=fanyoung/dealii-deeponet:latest \
  -f docker/surface-mg/Dockerfile -t fanyoung/dealii-deeponet:surface-mg .
```

The in-container build steps, shown explicitly, are:

```bash
cp -a /usr/src/dealii-v9.7.1 /opt/surface-mg/source
cd /opt/surface-mg/source
patch --batch --forward -p1 < /opt/surface-mg/repo/patches/dealii-9.7.1-surface-mg.patch
cmake -S /opt/surface-mg/source -B /opt/surface-mg/build \
  -C /opt/surface-mg/repo/cmake/initial-cache.cmake \
  -DCMAKE_INSTALL_PREFIX=/opt/dealii-9.7.1-surface-mg -DCMAKE_BUILD_TYPE=Release
cmake --build /opt/surface-mg/build --parallel 2
cmake --install /opt/surface-mg/build --prefix /opt/dealii-9.7.1-surface-mg
```

The base image has Python 3.12, PyTorch 2.7.1+cpu and pybind11 2.13.6; the
build preserves those installations. ONNX Runtime C++ is built from the upstream `v1.23.2` source tag for Linux
AArch64 and installed separately at `/opt/onnxruntime`. The source build uses
`--build_shared_lib`, two jobs by default, and disables upstream unit tests;
the project C++ API smoke test remains enabled. To install or verify it by itself:

```bash
bash docker/surface-mg/install-onnxruntime.sh
bash docker/surface-mg/verify.sh
```

Verification checks Python, PyTorch, pybind11, compiles and runs a C++ program
including `onnxruntime_cxx_api.h`, then checks symbols, compiles both backend
probes, runs mesh/algebra/transfer checks with 1 and 2 MPI ranks, and records
`ldd` output. CMake receives the explicit package path
`/opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II`.

## Manual checks

```bash
docker run --rm --user root --entrypoint bash \
  -e DEAL_II_DIR=/opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II \
  fanyoung/dealii-deeponet:surface-mg -lc \
  'nm -D -C /opt/dealii-9.7.1-surface-mg/lib/libdeal_II.so.9.7.1 | grep -E "MGTransferPrebuilt|MGLevelGlobalTransfer"'
```

No step uploads an image to Docker Hub. Logs are retained in
`/opt/surface-mg/logs` inside the build container and committed image. The
base `latest` image and `/opt/dealii-9.7.1-codim` installation remain intact.
