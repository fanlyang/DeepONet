# Historical deal.II codimension-one multigrid rebuild notes

## Provenance and limitations
Reconstructed from discussions on 2026-08-25 and 2026-08-30. The *filenames and workflow* are recovered from conversation history; original complete source contents were **not** recovered. Do not treat this as a compiled patch.

## Previous application-level workaround
The earlier project CMake included:

```cmake
add_executable(solver
    src/main.cpp
    src/mg_transfer_prebuilt_codim.cc
    src/mg_constrained_dofs_codim.cc
)
```

These files were named `src/mg_transfer_prebuilt_codim.cc` and `src/mg_constrained_dofs_codim.cc`. Their exact bodies are not available in the recovered history. **Do not invent their explicit-instantiation signatures**; recover them from the prior checkout if possible.

## Subsequent library-level patch
Previous work investigated:
- `source/multigrid/mg_transfer_prebuilt.cc`
- `source/multigrid/mg_level_global_transfer.cc`
- `source/multigrid/mg_constrained_dofs.cc`
- `mg_transfer_prebuilt.inst.in`
- `mg_level_global_transfer.inst.in`
- `mg_constrained_dofs.inst.in`
- `mg_tools.inst.in`
- possible `mg_tools.cc` iterator-type issue

A separate patched deal.II 9.7.1 was installed at `/opt/dealii-9.7.1-codim`; the CMake package is `/opt/dealii-9.7.1-codim/lib/cmake/deal.II`.

## Current diagnosis (2026-11-25)
- Existing patched library exports codimension-one `<2,3>` specializations for `dealii::Vector<double>`, including `MGConstrainedDoFs::initialize<2,3>`.
- It **does not** export required `<2,3>` `MGTransferPrebuilt` / `MGLevelGlobalTransfer` specializations for `dealii::TrilinosWrappers::MPI::Vector` or `dealii::PETScWrappers::MPI::Vector`.
- Probe initially linked `/usr/local/lib/libdeal_II.g.so.9.7.1` rather than the patched installation.
- Mesh probes pass with 1 and 2 ranks for both backends; algebra transfer probes fail to link.
- A two-job rebuild is reportedly underway in a temporary Docker container. Check its state before restarting.

## Required implementation and verification
1. Inspect the existing patch and the real deal.II 9.7.1 template definitions and generated-instantiation build machinery.
2. Recover original `*_codim.cc` files from prior checkout if available. Do not blindly copy serial vector instantiations to MPI vector types.
3. Add only supported distributed-vector `<2,3>` explicit instantiations; use the actual source/CMake registration mechanism, not speculative file names.
4. Rerun CMake and compile deal.II; inspect compiler errors for unsupported MPI vector operations.
5. Install to a **new** prefix, preserving `/opt/dealii-9.7.1-codim` and `/usr/local`.
6. Confirm exact symbols using `nm -D -C`, link and run Trilinos 1/2-rank probes; test PETSc as a secondary backend.
7. Preserve Python, PyTorch, pybind11 and existing inference tooling; investigate ONNX Runtime C++ as an additional deployment candidate without breaking the original environment.
8. Produce local image `fanyoung/dealii-deeponet:surface-mg`, retaining `fanyoung/dealii-deeponet:latest` unchanged.
9. Record the precise modified source files, CMake registration, build scripts, commands, output logs, image ID, and test results.
10. Do not mark Milestone A passed or proceed to Milestone B until distributed algebra and transfer tests actually pass.

This note documents historical evidence and acceptance criteria; it is not a replacement for tested C++ source code.
