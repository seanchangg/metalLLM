# Benchmark results, 2026-11-02, AC power

Machine: M4 MacBook Air, 16 GB, macOS 26.3. **Plugged in for every run in this file** (battery at 35% to 39%, charging).
Full logs: `bench/results_2026-11-02_ac/`. The battery run from the same day is in `bench/RESULTS_2026-11-02_battery.md`. The two runs agree within 3% at every size, so this machine did not throttle on battery today.

Versions: MLX 0.32.4 (adds the attention VJP, PR #4563), MLX 0.32.0 (no attention VJP, unfused attention in training), PyTorch 2.9.1 on MPS, eager.

Method: identical twins (`bench_mlx.py`, `bench_torch.py`), batch of one sequence, `N_EMBED` 384, bf16, Adam 3e-3. Median full training iteration (forward, backward, Adam) after warmup. Three syncs per iteration in every implementation. Two rotated rounds at 256 and 1024, one round above that. Iterations per run: 100, 50, 24, 12, 5.

## Table 1. Time per training iteration

| BLOCK_SIZE | metalLLM | MLX 0.32.4 | MLX 0.32.0 | PyTorch eager 2.9.1 | vs MLX 0.32.4 | vs PyTorch |
|---|---|---|---|---|---|---|
| 256 | 10.3 ms | 11.8 ms | 11.7 ms | 14.9 ms | 1.15x | 1.45x |
| 1024 | 32.1 ms | 38.2 ms | 46.7 ms | 71.0 ms | 1.19x | 2.21x |
| 4096 | 213.4 ms | 236.3 ms | 417.6 ms | 752.6 ms | 1.11x | 3.53x |
| 8192 | 660.2 ms | 715.8 ms | 1.57 s | swaps (29 s to 114 s, battery run) | 1.08x | — |
| 16384 | 2.31 s | 2.47 s | swaps (46 s, earlier run) | not run | 1.07x | — |

PyTorch at 8192 and MLX 0.32.0 at 16384 materialize the full attention matrix in fp32 and exceed 16 GB. Their times grow every iteration. metalLLM never materializes it.

## Table 2. Phase split, metalLLM vs MLX 0.32.4

metalLLM phases are GPU command-buffer times from `MTLCommandBuffer` GPU timestamps (instrumented build, measured 2026-11-02). MLX phases are host wall-clock between forced `mx.eval` calls, as in `bench_mlx.py`, from this AC run.

| BLOCK_SIZE | metalLLM fwd / bwd / opt | MLX 0.32.4 fwd / bwd / opt | MLX 0.32.0 fwd / bwd / opt |
|---|---|---|---|
| 256 | 2.5 / 4.8 / 2.2 ms | 2.6 / 4.9 / 4.2 ms | 2.8 / 4.6 / 4.2 ms |
| 1024 | — | 8.4 / 25.2 / 4.6 ms | 13.1 / 28.5 / 4.8 ms |
| 4096 | 73 / 136 / 3 ms | 51 / 180 / 6 ms | 125 / 287 / 5 ms |
| 8192 | 240 / 420 / 5 ms | 155 / 555 / 6 ms | 469 / 1092 / 9 ms |
| 16384 | — | 533 / 1926 / 8 ms | swaps |

Reading: MLX 0.32.4 wins the forward at long context because its fused attention forward is faster. metalLLM wins the backward because its fused FlashAttention backward is faster than MLX's blocked VJP. At 256 the only real gap is the optimizer: one fused Adam dispatch against several hundred small ones.

## Table 3. Attention kernels, per call, head size 64, 6 heads, causal, bf16

metalLLM numbers are GPU timestamp samples at encoder boundaries. MLX numbers are isolated `mx.fast.scaled_dot_product_attention` calls; backward is (forward + vjp) minus forward.

| BLOCK_SIZE | metalLLM forward | MLX 0.32.4 forward | metalLLM backward | MLX 0.32.4 backward |
|---|---|---|---|---|
| 4096 | 8.7 ms | 6.0 ms | 14.2 ms | ~21 ms |
| 8192 | 32.8 ms | 18.1 ms | 52.0 ms | ~74 ms |

metalLLM's backward is 1.4x to 1.5x faster than the VJP MLX shipped on 2026-10-14. MLX's forward is 1.5x to 1.8x faster than metalLLM's.

Where the forward time goes at 4096 (kernel variants, scratch builds, loss unchanged at 3.5 after 12 iterations):

| Variant of `flashAttentionForward` | Per dispatch |
|---|---|
| as shipped | 8.75 ms |
| scale and causal mask folded into the softmax loop (one pass and one barrier fewer) | 7.99 ms |
| plus skip the O rescale when the row max did not change | 7.24 ms |
| matmuls only, no softmax (lower bound) | 4.41 ms |

The two `matmul2d` calls take 4.4 ms. The online softmax takes 4.3 ms because S and O round-trip through threadgroup memory four times per key tile with a barrier after each pass. MLX keeps S and O in register fragments. The two cheap fixes above remove 17% of the kernel; a register-resident softmax would close the rest.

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

- The twins share architecture, not initialization. The MLX twin's loss diverged at 4096 x 768 with the default Linear init. Timing is unaffected.
- The MLX version matters. Against 0.32.0 the long-context ratios were 2x to 20x. Against 0.32.4 they are 1.07x to 1.19x. Always name the version.
- No validation loss, no text sampling, and no gradient check against a reference exist yet in metalLLM.
- The phase split for metalLLM at 1024 and 16384 was not measured with the instrumented build.

## Reproduce

```sh
# plugged in; PY_NEW should have the MLX version you want to compare against
PY_NEW=python3 bench/sweep.sh bench/results_$(date +%F)
# optional second MLX version in another interpreter
PY_NEW=/path/to/venv/bin/python PY_OLD=python3 bench/sweep.sh bench/results_$(date +%F)
```

`bench/summarize.py <results_dir>` reprints the table from the logs.
