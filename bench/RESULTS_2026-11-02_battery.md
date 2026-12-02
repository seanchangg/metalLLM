# Benchmark results, 2026-11-02

Machine: M4 MacBook Air, 16 GB, macOS 26.3. **On battery (96% to 75%) for every run in this file.**
Rerun `bench/sweep.sh` plugged in before you present. The README methodology measured plugged in.

Versions: MLX 0.32.4 (adds the attention VJP, PR #4563), MLX 0.32.0 (no attention VJP, unfused attention in training), PyTorch 2.9.1 on MPS, eager.

Method: identical twins (`bench_mlx.py`, `bench_torch.py`), batch of one sequence, `N_EMBED` 384, bf16, Adam 3e-3. Median full training iteration (forward, backward, Adam) after warmup. Three syncs per iteration in every implementation. Two rotated rounds at 256 and 1024, one round above that. Iterations per run: 100, 50, 24, 12, 5.

## Table 1. Time per training iteration

| BLOCK_SIZE | metalLLM | MLX 0.32.4 | MLX 0.32.0 | PyTorch eager 2.9.1 | vs MLX 0.32.4 | vs PyTorch |
|---|---|---|---|---|---|---|
| 256 | 10.2 ms | 11.7 ms | 11.6 ms | 15.2 ms | 1.14x | 1.48x |
| 1024 | 32.0 ms | 37.9 ms | 44.8 ms | 73.1 ms | 1.18x | 2.29x |
| 4096 | 210.9 ms | 230.6 ms | 420.9 ms | 744.4 ms | 1.09x | 3.53x |
| 8192 | 659.7 ms | 709.7 ms | 1.52 s | swaps (29 s to 114 s) | 1.08x | — |
| 16384 | 2.30 s | 2.44 s | swaps (46 s) | not run | 1.06x | — |

PyTorch at 8192 and MLX 0.32.0 at 16384 materialize the full attention matrix in fp32 and exceed 16 GB. Their times grow every iteration. metalLLM never materializes it.

## Table 2. Phase split, metalLLM vs MLX 0.32.4

metalLLM phases are GPU command-buffer times from `MTLCommandBuffer` GPU timestamps. MLX phases are host wall-clock between forced `mx.eval` calls, as in `bench_mlx.py`.

| BLOCK_SIZE | metalLLM fwd / bwd / opt | MLX 0.32.4 fwd / bwd / opt |
|---|---|---|
| 256 | 2.5 / 4.8 / 2.2 ms | 2.5 / 4.9 / 4.2 ms |
| 4096 | 73 / 136 / 3 ms | 51 / 175 / 5 ms |
| 8192 | 240 / 420 / 5 ms | 154 / 550 / 6 ms |

Reading: MLX wins the forward at long context because its fused attention forward is faster. metalLLM wins the backward because its fused FlashAttention backward is faster than MLX's blocked VJP. At 256 the only real gap is the optimizer: one fused Adam dispatch against several hundred small ones.

## Table 3. Attention kernels, per call, head size 64, 6 heads, causal, bf16

metalLLM numbers are GPU timestamp samples at encoder boundaries. MLX numbers are isolated `mx.fast.scaled_dot_product_attention` calls; backward is (forward + vjp) minus forward.

| BLOCK_SIZE | metalLLM forward | MLX 0.32.4 forward | metalLLM backward | MLX 0.32.4 backward |
|---|---|---|---|---|
| 4096 | 8.7 ms | 6.0 ms | 14.2 ms | ~21 ms |
| 8192 | 32.8 ms | 18.1 ms | 52.0 ms | ~74 ms |

metalLLM's backward is 1.4x to 1.5x faster than the VJP MLX shipped on 2026-10-14. MLX's forward is 1.5x to 1.8x faster than metalLLM's. The metalLLM forward is bound by the online-softmax loop (one simdgroup per row, scalar `exp`), not by the matmuls: its matmul kernels reach about 3.4 TFLOPS while the attention forward reaches about 1.5 TFLOPS.

## Table 4. Where metalLLM's time goes at 4096 (share of phase)

| Phase | Kernel | Share |
|---|---|---|
| forward (73 ms) | flashAttentionForward | 72% |
| | computeQKV | 9% |
| | mlpForwardOne + mlpForwardTwo | 12% |
| backward (136 ms) | flashAttentionBackward | 62% |
| | mlpBackwardTwo | 18% |
| | computeGradDw + computeGradDx | 11% |
| Adam (3 ms) | MetalStep | 54% |
| | 130 gather/scatter dispatches | 46% |

At 256 the picture is different: no kernel dominates, `mlpBackwardTwo` is the largest at 32% of backward, and dispatch count (266 per iteration) matters.

## Caveats to state

- Battery power for this file. The README warns battery can slow the Metal loop up to 2x. Today the 8192 run on battery (660 ms) matched the plugged-in run from 2026-11-01 (669 ms), so no throttling was observed, but rerun plugged in.
- The twins share architecture, not initialization. The MLX twin's loss diverged at 4096 x 768 with the default Linear init. Timing is unaffected.
- The MLX version matters. Against 0.32.0 the long-context ratios were 2x to 20x. Against 0.32.4 they are 1.06x to 1.18x. Always name the version.
- No validation loss, no text sampling, and no gradient check against a reference exist yet in metalLLM.

## Reproduce

```sh
# plugged in; PY_NEW should have the MLX version you want to compare against
PY_NEW=python3 bench/sweep.sh bench/results_$(date +%F)
# optional second MLX version in another interpreter
PY_NEW=/path/to/venv/bin/python PY_OLD=python3 bench/sweep.sh bench/results_$(date +%F)
```

`bench/summarize.py <results_dir>` reprints the table from the logs.
