# DeepONet for Surface Multigrid

This repository contains the source code for my master's thesis on learned smoothers for geometric multigrid on surfaces. I use a finite element discretization of a variable-coefficient Laplace–Beltrami problem on a torus to compare a CNN–DeepONet smoother with damped Jacobi and block Jacobi.

The [Python training code](python/) implements the C3 and C9-D models. The C++ code includes the [baseline solvers](src/baseline/) and the [distributed MPI solver](src/mpi/).

## Why the C++ solver needs a custom Docker image

The torus is a two-dimensional surface embedded in three-dimensional space. In deal.II, this means `dim = 2` and `spacedim = 3`. The multigrid solver needs transfer operators and constraint handling for this combination, including support for distributed vectors. The standard deal.II 9.7.1 build lacks some of the required template instantiations.

Use my [Docker base image](https://hub.docker.com/r/fanyoung/dealii-deeponet) and the [surface multigrid build scripts](https://github.com/fanlyang/DeepONet/tree/buildImage/docker/surface-mg) to build the patched environment locally. From a fresh clone, run the following commands on a Linux ARM64 Docker setup.

```bash
git switch buildImage
docker pull --platform linux/arm64 fanyoung/dealii-deeponet:latest
BUILD_JOBS=2 bash docker/surface-mg/build.sh
git switch main
```

The build creates the local image `fanyoung/dealii-deeponet:surface-mg`. The C++ solvers also require the ONNX Runtime C++ SDK. See the [ONNXImage branch](https://github.com/fanlyang/DeepONet/tree/ONNXImage/docker/onnx) for the deployment image recipe.

## Results

See **[C9-D training and test results](result/)** for the training and validation curves, the comparison with damped Jacobi and coarse-grid correction alone, and the original CSV and JSON files.
