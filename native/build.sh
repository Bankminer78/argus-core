#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -d "$CUDA_HOME/extras/CUPTI/include" ]; then
  CUDA_HOME="$(ls -d /usr/local/cuda-12.* /usr/local/cuda-* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
OUT="$ROOT/native/build"
mkdir -p "$OUT"
INC="-I$CUDA_HOME/include -I$CUDA_HOME/extras/CUPTI/include"
LIB="-L$CUDA_HOME/extras/CUPTI/lib64 -L$CUDA_HOME/lib64/stubs -Wl,-rpath,$CUDA_HOME/extras/CUPTI/lib64"

gcc -O2 -shared -fPIC "$ROOT/native/argus_tap.c"  -o "$OUT/libargus_tap.so" -ldl -lpthread
gcc -O3 -shared -fPIC "$ROOT/native/argus_pma.c"  -o "$OUT/libargus_pma.so"
g++ -std=c++17 -O2 -shared -fPIC "$ROOT/native/argus_rm.cpp" -o "$OUT/libargus_rm.so" -ldl
g++ -std=c++17 -O2 -shared -fPIC $INC "$ROOT/native/argus_pc.cpp" $LIB -lcupti -lcuda -ldl -o "$OUT/libargus_pc.so"
g++ -std=c++17 -O2 -shared -fPIC $INC "$ROOT/native/argus_pm.cpp" $LIB -lcupti -lcuda -ldl -o "$OUT/libargus_pm.so"
# Tiny standalone metric lister (lists all 3,886+ available CUPTI metrics on the live GPU)
g++ -std=c++17 -O2 $INC "$ROOT/native/argus_metrics.cpp" $LIB -lcupti -lcuda -o "$OUT/argus_metrics"
echo "Built 5 Argus native primitives in $OUT (CUDA_HOME=$CUDA_HOME)"
