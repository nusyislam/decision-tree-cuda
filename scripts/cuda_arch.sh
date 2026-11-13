#!/usr/bin/env bash
# Print nvcc architecture flags for GPU 0 (e.g. "-arch=sm_89"). Without a usable GPU,
# print nothing: nvcc's default target plus PTX JIT then applies.
#   usage: cuda_arch.sh nvcc host-compiler
NVCC=${1:-nvcc}; HOST=${2:-g++}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/p.cu" <<'CU'
#include <cstdio>
#include <cuda_runtime.h>
int main() { cudaDeviceProp p; if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return 1; std::printf("%d%d\n", p.major, p.minor); return 0; }
CU
"$NVCC" -ccbin "$HOST" -o "$TMP/p" "$TMP/p.cu" >/dev/null 2>&1 || exit 0
cc=$("$TMP/p" 2>/dev/null) || exit 0
# Only use the exact arch if this nvcc knows it.
if "$NVCC" --list-gpu-arch 2>/dev/null | grep -q "compute_$cc"; then echo "-arch=sm_$cc"
elif "$NVCC" -arch=sm_$cc -ccbin "$HOST" -c "$TMP/p.cu" -o "$TMP/p.o" >/dev/null 2>&1; then echo "-arch=sm_$cc"
fi
