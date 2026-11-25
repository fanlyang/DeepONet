The base image's deal.II build cache is recorded in `initial-cache.cmake` with
internal source/build directories omitted and public configuration values
preserved. The modified deal.II source files are already registered by the
upstream `source/multigrid/CMakeLists.txt`; no source registration changes are
needed. New MPI-vector explicit instantiations are placed in the existing
`mg_transfer_prebuilt.cc` and `mg_level_global_transfer.cc` translation units,
so the generated build system compiles them without adding duplicate targets.
`original-feature-manifest.json` records the base feature configuration.
