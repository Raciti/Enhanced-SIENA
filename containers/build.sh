#!/usr/bin/env bash
# Build one, several, or all Enhanced-SIENA Docker images (CPU and/or CUDA GPU).
#
# Examples:
#   bash containers/build.sh                        # Build all CPU images
#   bash containers/build.sh --cuda siena-ss-supersynth
#   bash containers/build.sh --both all             # Build CPU + CUDA images for all variants
#   bash containers/build.sh siena-vanilla siena-ss # Build specific CPU images
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

MODE="cpu"
NAMESPACE="${IMAGE_NAMESPACE:-enhanced-siena}"
PLATFORM="${DOCKER_PLATFORM:-linux/amd64}"
TARGETS=()

usage() {
    cat <<EOF
Usage: bash containers/build.sh [--cpu | --cuda | --both] [variants...]

Options:
  --cpu         Build CPU images tagged '${NAMESPACE}/<variant>:latest' (default)
  --cuda        Build CUDA GPU images tagged '${NAMESPACE}/<variant>:cuda'
  --both        Build both CPU and CUDA images where supported
  -h, --help    Show this help message

Variants (default: all):
  Paper configurations (IEEE JBHI):
    siena-vanilla, siena-f1, siena-f3, siena-ss, siena-seg, siena-ss-seg
  Post-paper extensions (PyTorch SuperSynth):
    siena-supersynth, siena-ss-supersynth
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) MODE="cpu"; shift ;;
        --cuda) MODE="cuda"; shift ;;
        --both) MODE="both"; shift ;;
        -h|--help) usage; exit 0 ;;
        all)
            TARGETS=(siena-vanilla siena-f1 siena-f3 siena-ss siena-seg siena-ss-seg siena-supersynth siena-ss-supersynth)
            shift
            ;;
        *)
            TARGETS+=("$1")
            shift
            ;;
    esac
done

if [ ${#TARGETS[@]} -eq 0 ]; then
    TARGETS=(siena-vanilla siena-f1 siena-f3 siena-ss siena-seg siena-ss-seg siena-supersynth siena-ss-supersynth)
fi

build_one() {
    local variant="$1"
    local accel="$2"
    local dockerfile=""
    local target=""
    local tag=""

    case "$variant" in
        siena-vanilla|siena-f1|siena-f3)
            if [ "$accel" = "cuda" ]; then
                echo "[skip]  ${variant} is CPU-only (no CUDA target)."
                return 0
            fi
            dockerfile="containers/siena-vanilla/Dockerfile"
            target="${variant}"
            tag="${NAMESPACE}/${variant}:latest"
            ;;
        siena-ss|siena-seg|siena-ss-seg|siena-supersynth|siena-ss-supersynth)
            dockerfile="containers/${variant}/Dockerfile"
            target="${accel}"
            if [ "$accel" = "cpu" ]; then
                tag="${NAMESPACE}/${variant}:latest"
            else
                tag="${NAMESPACE}/${variant}:cuda"
            fi
            ;;
        *)
            echo "Error: unknown variant '${variant}'." >&2
            usage >&2
            exit 1
            ;;
    esac

    echo "[build] ${tag} (Dockerfile=${dockerfile}, target=${target}, platform=${PLATFORM})"
    docker build \
        --platform "${PLATFORM}" \
        --target "${target}" \
        -f "${dockerfile}" \
        -t "${tag}" \
        .
}

for variant in "${TARGETS[@]}"; do
    case "${MODE}" in
        cpu)
            build_one "${variant}" "cpu"
            ;;
        cuda)
            build_one "${variant}" "cuda"
            ;;
        both)
            build_one "${variant}" "cpu"
            build_one "${variant}" "cuda"
            ;;
    esac
done

echo ""
echo "Build complete."
