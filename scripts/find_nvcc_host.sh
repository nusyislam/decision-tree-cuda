#!/usr/bin/env bash
# Print the first host C++ compiler that the given nvcc accepts (by compiling a probe).
#   usage: find_nvcc_host.sh [nvcc]   (honours $NVCC_HOST if set)
NVCC=${1:-nvcc}
command -v "$NVCC" >/dev/null 2>&1 || exit 1
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
printf '__global__ void k(int* x) { atomicAdd(x, 1); }\nint main() { return 0; }\n' > "$TMP/p.cu"
# Versioned names first: Ubuntu's packaged nvcc puts its own `g++` wrapper on PATH
# (it silently picks a supported version), so an explicit name is unambiguous.
for cc in ${NVCC_HOST:-} g++-14 g++-13 g++-12 g++-11 g++-10 g++-9 g++; do
    command -v "$cc" >/dev/null 2>&1 || continue
    if "$NVCC" -std=c++14 -ccbin "$cc" -c "$TMP/p.cu" -o "$TMP/p.o" >/dev/null 2>&1; then
        command -v "$cc"
        exit 0
    fi
done
exit 1
