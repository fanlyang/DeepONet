#!/usr/bin/env bash
set -euo pipefail
version="${1:-1.23.2}"
test "$(uname -m)" = aarch64 || { echo 'Expected Linux ARM64/aarch64' >&2; exit 2; }
url="https://github.com/microsoft/onnxruntime/releases/download/v${version}/onnxruntime-linux-aarch64-${version}.tgz"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl tar
rm -rf /var/lib/apt/lists/*
echo "Downloading official ONNX Runtime ${version} ARM64 C++ SDK"
curl --fail --location --retry 4 --retry-delay 4 --output "$work/ort.tgz" "$url"
if [[ -n "${ORT_ARCHIVE_SHA256:-}" ]]; then
  echo "${ORT_ARCHIVE_SHA256}  $work/ort.tgz" | sha256sum --check --status
else
  echo "WARNING: ORT_ARCHIVE_SHA256 unset: archive is not checksum-pinned" >&2
fi
tar -xzf "$work/ort.tgz" -C "$work"
root="$work/onnxruntime-linux-aarch64-${version}"
test -f "$root/include/onnxruntime_cxx_api.h"
test -f "$root/lib/libonnxruntime.so"
mkdir -p /opt/onnxruntime
cp -a "$root/include" "$root/lib" /opt/onnxruntime/
ldconfig || true
ls -l /opt/onnxruntime/include/onnxruntime_cxx_api.h /opt/onnxruntime/lib/libonnxruntime.so
