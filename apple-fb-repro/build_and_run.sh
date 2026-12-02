#!/bin/bash
#Builds the shader twice (default optimization vs -O0) and the host driver,
#then runs both. Expected on affected toolchains:
#  default optimization -> FAIL (causal mask silently dropped)
#  -O0                  -> PASS
set -e
cd "$(dirname "$0")"
xcrun -sdk macosx metal -c repro.metal -o repro_default.air
xcrun -sdk macosx metallib repro_default.air -o repro_default.metallib
xcrun -sdk macosx metal -O0 -c repro.metal -o repro_O0.air
xcrun -sdk macosx metallib repro_O0.air -o repro_O0.metallib
clang++ -std=c++17 -fobjc-arc main.mm -framework Metal -framework Foundation -o repro
echo "--- default optimization ---"
./repro repro_default.metallib || true
echo "--- -O0 ---"
./repro repro_O0.metallib
