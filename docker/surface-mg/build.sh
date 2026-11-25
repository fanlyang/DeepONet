#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base="${BASE_IMAGE:-fanyoung/dealii-deeponet:latest}"
tag="${IMAGE_TAG:-fanyoung/dealii-deeponet:surface-mg}"
name="${BUILD_CONTAINER:-surface-mg-repro-build}"
tmp="${BUILD_TMP:-/opt/surface-mg-repro}"
if ! docker image inspect "$base" >/dev/null 2>&1; then docker pull --platform linux/arm64 "$base"; fi
if docker container inspect "$name" >/dev/null 2>&1; then
  printf 'Build container %s already exists; remove or rename it before rebuilding\n' "$name" >&2
  exit 2
fi
docker run -d --platform linux/arm64 --name "$name" --entrypoint bash "$base" -lc 'sleep infinity' >/dev/null
docker exec --user root "$name" mkdir -p "$tmp"
docker cp "$repo_root/docker/surface-mg/." "$name:$tmp/"
docker exec --user root "$name" bash "$tmp/build-in-container.sh"
if docker image inspect "$tag" >/dev/null 2>&1; then
  old_id="$(docker image inspect --format '{{.Id}}' "$tag")"
  backup="${tag}-previous-${old_id#sha256:}"
  docker tag "$tag" "$backup"
  printf 'Preserved previous image as %s\n' "$backup"
fi
docker commit --change 'ENV DEAL_II_DIR=/opt/dealii-9.7.1-surface-mg/lib/cmake/deal.II' \
  --change 'ENV LD_LIBRARY_PATH=/opt/dealii-9.7.1-surface-mg/lib:/opt/onnxruntime/lib:$LD_LIBRARY_PATH' \
  "$name" "$tag"
docker image inspect "$tag" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
printf 'Build container retained as %s; source and logs are at %s\n' "$name" "$tmp"
