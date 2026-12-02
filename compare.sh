#!/usr/bin/env bash
# Builds compare.cu against the published repo's PAPER128 kernel and runs it.
# Run from the directory that holds spmm.cu, compare.cu and sparse_common.h.
#
# Usage: ./compare.sh <sm_arch> <matrix.mtx> [K] [window_bundles]
#   sm_arch: 90 for H100/H200, 80 for A100
set -euo pipefail

ARCH=${1:?usage: ./compare.sh <sm_arch> <matrix.mtx> [K] [window_bundles]}
MTX=${2:?usage: ./compare.sh <sm_arch> <matrix.mtx> [K] [window_bundles]}
K=${3:-128}
WINDOW=${4:-8}

UPSTREAM=${UPSTREAM:-vcsr-spmm-upstream}
COMMIT=119f25d3db94e4f8ada8a2bb8925122b10975f0f # "Add TC2 band-direct kernel", 2026-11-29

if [ ! -d "$UPSTREAM" ]; then
        git clone -q https://github.com/MuuSeoTia/VCSR-SPMM "$UPSTREAM"
fi
git -C "$UPSTREAM" checkout -q "$COMMIT"

nvcc -O3 -std=c++17 -arch=sm_"$ARCH" -I. -I"$UPSTREAM/PAPER128" compare.cu -o compare -lcusparse -lcuda
./compare "$MTX" "$K" "$WINDOW"
