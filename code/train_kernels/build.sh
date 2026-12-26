#!/bin/bash
# Builds the three training kernels and the scoring routine for this machine (needs g++ and a processor with AVX-512).
set -euo pipefail; cd "$(dirname "$0")"
for k in bnrelu dwconv first_block score; do g++ -O3 -march=native -std=c++17 -shared -fPIC -Wall -Wno-psabi -Wno-misleading-indentation -o lib$k.so $k.cpp; done
