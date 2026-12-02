#!/bin/bash
# Benchmark sweep: metalLLM vs MLX vs PyTorch at several sequence lengths.
# Usage: bench/sweep.sh [out_dir]
# Env: PY_NEW  python with the MLX version to compare against (default: python3)
#      PY_OLD  optional second python with an older MLX (adds a column)
#      SIZES   space-separated BLOCK_SIZE list (default: "256 1024 4096 8192 16384")
#      N_EMBED (default 384)
# Run this plugged in. All twins read drake_lyrics.txt from the repo root.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/bench/results}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
PY_NEW="${PY_NEW:-python3}"; PY_OLD="${PY_OLD:-}"
SIZES="${SIZES:-256 1024 4096 8192 16384}"; N_EMBED="${N_EMBED:-384}"
iters_for() { case $1 in 256) echo 100;; 1024) echo 50;; 4096) echo 24;; 8192) echo 12;; *) echo 5;; esac; }
rounds_for() { case $1 in 256|1024) echo 2;; *) echo 1;; esac; }
torch_ok() { [ "$1" -le 4096 ]; }   # PyTorch eager swaps above 4096 on 16 GB
echo "power: $(pmset -g batt | tail -1 | cut -c1-60)" | tee "$OUT/power.txt"
$PY_NEW -c "import mlx.core as m; print('mlx_new', m.__version__)" | tee -a "$OUT/power.txt"
[ -n "$PY_OLD" ] && $PY_OLD -c "import mlx.core as m; print('mlx_old', m.__version__)" | tee -a "$OUT/power.txt"
python3 -c "import torch; print('torch', torch.__version__)" | tee -a "$OUT/power.txt"
# twins with ITERS from env
sed 's/^ITERS = 100$/ITERS = int(__import__("os").environ.get("ITERS", 100))/' "$ROOT/bench_mlx.py"   > "$OUT/bench_mlx_env.py"
sed 's/^ITERS = 100$/ITERS = int(__import__("os").environ.get("ITERS", 100))/' "$ROOT/bench_torch.py" > "$OUT/bench_torch_env.py"
cd "$ROOT"
for B in $SIZES; do
  IT=$(iters_for $B); BD="$ROOT/bench/build-$B"
  cmake -S "$ROOT" -B "$BD" -DCMAKE_BUILD_TYPE=Release -DBLOCK_SIZE=$B -DN_EMBED=$N_EMBED -DMAX_ITERS=$IT >/dev/null
  cmake --build "$BD" 2>&1 | grep -i " error" || true
  cp "$ROOT/drake_lyrics.txt" "$BD/"
  for R in $(seq 1 $(rounds_for $B)); do
    if [ $R -eq 1 ]; then ORDER="metal mlxnew torch mlxold"; else ORDER="mlxnew torch mlxold metal"; fi
    for IMPL in $ORDER; do
      LOG="$OUT/${IMPL}_${B}_r$R.log"
      case $IMPL in
        metal)  (cd "$BD" && ./metalLLM > "$LOG" 2>&1) ;;
        mlxnew) ITERS=$IT $PY_NEW "$OUT/bench_mlx_env.py" $B $N_EMBED > "$LOG" 2>&1 ;;
        mlxold) [ -n "$PY_OLD" ] && [ "$B" -le 8192 ] && ITERS=$IT $PY_OLD "$OUT/bench_mlx_env.py" $B $N_EMBED > "$LOG" 2>&1 || true ;;
        torch)  torch_ok $B && ITERS=$IT python3 "$OUT/bench_torch_env.py" $B $N_EMBED > "$LOG" 2>&1 || true ;;
      esac
      echo "done $IMPL $B round $R"
    done
  done
done
python3 "$ROOT/bench/summarize.py" "$OUT"
