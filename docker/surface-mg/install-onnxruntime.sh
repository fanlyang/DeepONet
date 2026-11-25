#!/usr/bin/env bash
set -euo pipefail
version="${ONNXRUNTIME_VERSION:-1.23.2}"
arch="$(dpkg --print-architecture)"
test "$arch" = arm64 || { printf 'This pinned ONNX Runtime bundle targets Linux ARM64 (arm64), got %s\n' "$arch" >&2; exit 2; }
archive="onnxruntime-linux-aarch64-${version}.tgz"
url="https://github.com/microsoft/onnxruntime/releases/download/v${version}/${archive}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
wget -q --show-progress -O "$tmp/$archive" "$url"
mkdir "$tmp/extract"
tar -xzf "$tmp/$archive" -C "$tmp/extract"
source_dir="$tmp/extract/onnxruntime-linux-aarch64-${version}"
install -d /opt/onnxruntime/include /opt/onnxruntime/lib
cp -a "$source_dir/include/." /opt/onnxruntime/include/
cp -a "$source_dir/lib/." /opt/onnxruntime/lib/
ldconfig
