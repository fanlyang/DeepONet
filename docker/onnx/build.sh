#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
mode="${1:-reuse}"
case "$mode" in
  reuse)
    dockerfile=docker/onnx/Dockerfile
    base="${BASE_IMAGE:-fanyoung/dealii-deeponet:surface-mg}";;
  rebuild-dealii)
    dockerfile=docker/onnx/Dockerfile.rebuild-dealii
    base="${BASE_IMAGE:-fanyoung/dealii-deeponet:latest}";;
  *) echo "Usage: $0 [reuse|rebuild-dealii]" >&2;exit 2;;
esac
new_tag="${IMAGE_TAG:-fanyoung/dealii-deeponet:surface-ONNX-candidate}"
if docker image inspect "$new_tag" >/dev/null 2>&1; then
  echo "Target tag already exists: $new_tag; refusing to overwrite" >&2; exit 2
fi
docker build --progress=plain --platform linux/arm64 \
  --build-arg "BASE_IMAGE=$base" --build-arg ORT_VERSION=1.23.2 \
  -f "$dockerfile" -t "$new_tag" .
docker run --rm --platform linux/arm64 --entrypoint bash "$new_tag" -lc \
 'set -e; /opt/surface-onnx/build/backend_smoke /opt/surface-onnx/backend_smoke/reference.onnx; \
  test -f /opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II/deal.IIConfig.cmake; \
  command -v mpirun; python3 -c "import torch, pybind11; print(torch.__version__, pybind11.__version__)"'
docker image inspect "$new_tag" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
