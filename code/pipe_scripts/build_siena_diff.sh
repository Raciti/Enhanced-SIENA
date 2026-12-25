#!/usr/bin/env bash
# Compile the modified siena_diff binary against the locally installed FSL libraries.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FSLDIR="${FSLDIR:-/usr/local/fsl}"
SRC="${SCRIPT_DIR}/siena_diff_x_siena_diff.cc"
OUT="${1:-${SCRIPT_DIR}/siena_diff}"

if [ ! -d "${FSLDIR}/include" ] || [ ! -d "${FSLDIR}/lib" ]; then
    echo "Error: FSLDIR (${FSLDIR}) does not contain include/ and lib/ directories." >&2
    exit 1
fi

INCLUDE_FLAGS=(-I"${FSLDIR}/include")
if [ -d "${FSLDIR}/include/armawrap" ]; then
    INCLUDE_FLAGS+=(-I"${FSLDIR}/include/armawrap")
fi
if [ -n "${EXTRA_INCLUDE_DIR:-}" ]; then
    INCLUDE_FLAGS+=(-I"${EXTRA_INCLUDE_DIR}")
fi

echo "Compiling ${SRC} -> ${OUT} using FSLDIR=${FSLDIR}"
g++ -std=c++17 -O2 -DNDEBUG \
    "${INCLUDE_FLAGS[@]}" \
    "${SRC}" \
    -o "${OUT}" \
    -L"${FSLDIR}/lib" -Wl,-rpath,"${FSLDIR}/lib" \
    -lfsl-newimage -lfsl-miscmaths -lfsl-NewNifti -lfsl-znz -lfsl-cprob -lfsl-utils \
    -lopenblas -lz -lstdc++

chmod +x "${OUT}"
echo "Compiled successfully: ${OUT}"
