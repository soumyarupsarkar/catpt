#!/usr/bin/env bash
# Build a thin (~41 MB) Docker overlay image on top of a pinned TensorFold DeepSeek-V4.1
# image, adding:
#   - TF_DS_LORA_OVERLAY runtime BF16 LoRA support in tensorfold-native and tf-dsv41-lanes
#   - tf-dsv41-cat-dump TP2 trunk activation dumper (CATBIN01 + optional .logits.f32)
#
# Usage:
#   ./patches/build-tensorfold-overlay.sh \
#     --source-dir /path/to/TensorFold-checkout \
#     --base-image deepseek-upstream-20261118-lan-5edb7364:047942b0240a \
#     --zig-bin /path/to/zig-0.17.0/zig \
#     --tag deepseek-cat-penance:local
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${SCRIPT_DIR}/tensorfold-dsv41-cat-lora.patch"

SOURCE_DIR=""
BASE_IMAGE=""
ZIG_BIN=""
TAG="deepseek-cat-lora:local"
SM="121"
APPLY_PATCH=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-dir) SOURCE_DIR="$2"; shift 2 ;;
    --base-image) BASE_IMAGE="$2"; shift 2 ;;
    --zig-bin)    ZIG_BIN="$2"; shift 2 ;;
    --tag)        TAG="$2"; shift 2 ;;
    --sm)         SM="$2"; shift 2 ;;
    --no-apply)   APPLY_PATCH=0; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SOURCE_DIR" || -z "$BASE_IMAGE" || -z "$ZIG_BIN" ]]; then
  echo "Required: --source-dir, --base-image, --zig-bin" >&2
  exit 2
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "[catpt] Copying Zig source tree to temporary build dir..."
REAL_SOURCE_DIR="$(cd "$SOURCE_DIR" && pwd -P)"
mkdir -p "$WORKDIR/src"
cp -a "${REAL_SOURCE_DIR}/." "$WORKDIR/src/"

if [[ "$APPLY_PATCH" -eq 1 ]]; then
  echo "[catpt] Applying ${PATCH_FILE}..."
  (cd "$WORKDIR/src" && git apply --check "$PATCH_FILE" && git apply "$PATCH_FILE")
fi

echo "[catpt] Compiling tensorfold-native, tf-dsv41-lanes, and tf-dsv41-cat-dump inside ${BASE_IMAGE}..."
mkdir -p "$WORKDIR/out" "$WORKDIR/cache" "$WORKDIR/gcache"
docker run --rm --gpus all \
  -v "$WORKDIR/src":/src \
  -v "$(dirname "$ZIG_BIN")":/zig:ro \
  -v "$WORKDIR/out":/out \
  -v "$WORKDIR/cache":/cache \
  -v "$WORKDIR/gcache":/gcache \
  -w /src \
  -e ZIG_GLOBAL_CACHE_DIR=/gcache \
  --entrypoint bash \
  "$BASE_IMAGE" -lc "
    set -euo pipefail
    /zig/zig build native install test test-server \
      -Dtarget=aarch64-linux-gnu -Doptimize=safe \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=${SM} -j2 \
      --cache-dir /cache --prefix /out
    cp /out/native/bin/tensorfold-native /out/bin/tensorfold-native
  "

echo "[catpt] Packaging thin overlay Docker image ${TAG}..."
cat > "$WORKDIR/Dockerfile" <<EOF
FROM ${BASE_IMAGE}
COPY out/bin/tensorfold-native /opt/tensorfold/bin/tensorfold-native
COPY out/bin/tf-dsv41-lanes /opt/tensorfold/bin/tf-dsv41-lanes
COPY out/bin/tf-dsv41-cat-dump /opt/tensorfold/bin/tf-dsv41-cat-dump
EOF

docker build -t "$TAG" -f "$WORKDIR/Dockerfile" "$WORKDIR"
echo "[catpt] Built ${TAG} successfully (base image ${BASE_IMAGE} untouched)."
