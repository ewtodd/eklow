#!/usr/bin/env bash
# Builds eklow-ref-host (and eklow-ref-host-dequant-test when its source exists) with g++ and OpenMP only: no SYCL, no
# CMake, nothing from the device toolchain.
#
#   tools/ref_host/build.sh [OUT_DIR]        (default: build/ref-host/ under the repository root (git ignores build/))
#
# g++ comes from `nix shell nixpkgs#gcc` unless one is already on the PATH.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${1:-$root/build/ref-host}"
mkdir -p "$out"

if command -v g++ >/dev/null 2>&1; then
  cxx=(g++)
else
  cxx=(nix shell nixpkgs#gcc -c g++)
fi

export NIX_ENFORCE_NO_NATIVE=0  # the device shell's wrapper drops -march=native otherwise
flags=(-std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-dangling-reference -I"$root/src")

# one object a file, so an edit to main.cpp does not rebuild the model
for src in src/model/gguf.cpp src/model/qwen4.cpp; do
  obj="$out/$(basename "$src" .cpp).o"
  if [ ! -f "$obj" ] || [ "$root/$src" -nt "$obj" ] || [ "$root/src/model/qwen4.hpp" -nt "$obj" ]; then
    "${cxx[@]}" "${flags[@]}" -c "$root/$src" -o "$obj"
  fi
done

"${cxx[@]}" "${flags[@]}" "$root/tools/ref_host/main.cpp" "$out/gguf.o" "$out/qwen4.o" -o "$out/eklow-ref-host"
echo "built $out/eklow-ref-host"

if [ -f "$root/tools/ref_host/dequant_test.cpp" ]; then
  "${cxx[@]}" "${flags[@]}" "$root/tools/ref_host/dequant_test.cpp" "$out/gguf.o" "$out/qwen4.o" -o "$out/eklow-ref-host-dequant-test"
  echo "built $out/eklow-ref-host-dequant-test"
fi
