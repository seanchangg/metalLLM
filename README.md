# metalLLM

A from-scratch GPT-style LLM **training** framework written in C++ and Metal Shading Language — no PyTorch, no MLX, no MPSGraph. Every kernel in the forward pass, backward pass, and optimizer is hand-written, and the entire training step (forward → backward → Adam) runs on the GPU. The host only uploads the batch and reads back the loss each iteration.

It trains a character-level transformer on `drake_lyrics.txt` (included) and reaches **~13 ms/iter on an M4 MacBook Air** at the default config below. Against architecturally identical twins it **matches Apple's MLX** (within ±20% at every size tested) and runs **1.9–4.0× faster than PyTorch on MPS**, in both eager and compiled modes — see [Performance](#performance).

## Model architecture

Standard pre-LN decoder-only transformer:

- Token embedding + learned positional embedding
- N × blocks of: `LayerNorm → causal multi-head attention (FlashAttention) → residual add → LayerNorm → MLP (Linear → ReLU → Linear) → residual add`
- Final LayerNorm → output projection to vocab → softmax cross-entropy loss
- Adam with bias correction and no weight decay, the same update as `torch.optim.Adam`. Mixed precision: bf16 compute, fp32 master weights

Default configuration (`main.cpp`):

| Constant | Value |
|---|---|
| `BLOCK_SIZE` (sequence length) | 256 |
| `N_HEADS` × `HEAD_SIZE` | 6 × 64 (`N_EMBED` = 384) |
| `N_LAYERS` | 6 |
| `MLP_SCALE` | 2 |
| `LR` | 0.003 |
| Vocab | character-level, padded up to a multiple of 64 |

Matmul kernels are built on Metal 4's tensor ops (`metal_tensor` + MetalPerformancePrimitives `matmul2d`), running 64×64 output tiles with 4 cooperative simdgroups per threadgroup.

## Kernel inventory

| File | Kernels | Role |
|---|---|---|
| `embed.metal` | `embedForward`, `embedBackward` | Token embedding lookup; backward scatters into fp32 atomic accumulators |
| `attention.metal` | `computeQKV`, `flashAttentionForward`, `computeD`, `flashAttentionBackward`, `computeGradDx`, `computeGradDw`, `projForward`, `projBackwarddW`, `projBackwarddX` | Full attention forward/backward (FlashAttention-2 style) |
| `mlp.metal` | `mlpForwardOne`, `mlpForwardTwo`, `mlpBackwardOne`, `mlpBackwardTwo` | Feed-forward network, ReLU fused into the matmuls |
| `layernorm.metal` | `layernormForward`, `layernormBackward` | Row-parallel LayerNorm with cached `x_norm`/`stdev` |
| `linear.metal` | `linearForward`, `linearBackward` | Output projection to vocab (dX and dW fused into one backward kernel) |
| `loss.metal` | `lossForward`, `lossBackward` | Fused softmax + cross-entropy via logsumexp |
| `elementwise.metal` | `residualAdd`, `castFloatToBfloat`, `gatherGradFloat`, `gatherGradBfloat`, `scatterWeight` | Glue kernels that keep the whole pass on-GPU |
| `optimstep.metal` | `MetalStep` | Fused Adam over one flat parameter buffer, vectorized ×4 |
| `matmul.metal`, `matmulbias.metal`, `relu.metal`, `softmax.metal` | — | Legacy/reference kernels from before fusion; not dispatched by the model, kept as the base reference for how `matmul2d` tiling works |

## Design choices: where to fuse, where not to

The guiding rules that fell out of writing this:

1. **Fuse when ops share input tiles or an elementwise epilogue can ride on a matmul's output tile** while it's still resident in registers/threadgroup memory.
2. **Unfuse (split kernels) when the next op needs the *entire* previous tensor.** Metal has no cross-threadgroup barrier inside a kernel — the kernel boundary *is* the global barrier — so a full-tensor dependency forces a new dispatch.
3. **Unfuse when two ops want different grid shapes/tilings.** Cramming them into one kernel means divergent branches and idle threadgroups; separate dispatches keep threadgroup occupancy high.

### Fused

- **QKV projection (`computeQKV`)** — one kernel runs all three matmuls `X@Wq`, `X@Wk`, `X@Wv`. Each threadgroup loads its X tile once and reuses it for all three outputs, instead of three kernels each re-reading X from device memory.
- **FlashAttention forward (`flashAttentionForward`)** — the big one: `Q@Kᵀ`, 1/√d scaling, causal masking, *online* softmax (running row-max/row-sum with rescaling of the output accumulator), and the `P@V` accumulation all live in a single kernel. The `M×M` attention matrix is never materialized in device memory — only a 64×64 score tile in threadgroup memory. Per-row logsumexp is saved so the backward pass can rebuild `P` cheaply.
- **FlashAttention backward (`flashAttentionBackward`)** — recomputes `P` from Q/K and the cached logsumexp, then computes `dP`, `dS`, and accumulates `dQ`, `dK`, `dV` in one kernel. Each threadgroup *owns one key tile* and loops over query tiles, so its `dK`/`dV` accumulation is race-free by construction; only `dQ` (which every key tile contributes to) needs fp32 atomics.
- **ReLU into the MLP matmuls** — `mlpForwardOne` computes `V = X@Up` and applies ReLU + writes the activation mask as an epilogue on the same output tile; `mlpBackwardOne` computes `dV = dZ@Dpᵀ` and applies the cached mask in place. ReLU never exists as its own dispatch (the standalone `relu.metal` is the pre-fusion leftover).
- **Attention input gradients (`computeGradDx`)** — `dX = dQ@Wqᵀ + dK@Wkᵀ + dV@Wvᵀ` runs as three `multiply_accumulate` matmuls into the same output tile in one kernel, instead of three dispatches plus two adds. `computeGradDw` does the same for the three weight gradients.
- **Loss (`lossForward` / `lossBackward`)** — softmax and cross-entropy are fused through the logsumexp trick: forward caches one `lse` scalar per row, backward reconstructs probabilities from logits + `lse`, so the full softmax output is never stored.
- **Linear backward (`linearBackward`)** — dX and dW share one kernel: every threadgroup computes its row-tile of dX, then the dW column tiles (there are `vocab/64` of them, more than there are threadgroups) are strided across threadgroups so each tile is reduced exactly once over the full X/dZ.
- **Optimizer (`step()`)** — all parameters live in one flat fp32 master buffer, so Adam is a single `MetalStep` dispatch (float4/bfloat4 vectorized, 16 elements per thread, 16 384 per threadgroup) rather than one dispatch per tensor. Per-parameter `gather` (grad → flat bf16) and `scatter` (fp32 master → bf16 weight buffers) kernels bracket it inside the same command buffer. The kernel computes `lr_t * m / (sqrt(v) + eps_t)`. The host sets `lr_t = lr * sqrt(1-β2^t) / (1-β1^t)` and `eps_t = eps * sqrt(1-β2^t)` for each step, which gives the PyTorch update `lr/(1-β1^t) * m / (sqrt(v̂) + eps)` without a bias-correction pass on the GPU.
- **The whole pass, at the command-buffer level** — forward is *one* command buffer, backward is *one* command buffer. The `residualAdd` and `castFloatToBfloat` glue kernels in `elementwise.metal` exist precisely so residual adds and the float→bfloat handoff (between attention backward and ln1 backward) never bounce through the CPU and split the pass into multiple submissions.

### Deliberately unfused

- **QKV projection vs. FlashAttention** — the attention kernel's first key tile needs *all* rows of K and V, not just the ones its own threadgroup would have projected. Full-tensor dependency → kernel boundary (rule 2).
- **`computeD` before FlashAttention backward** — the backward needs `D = rowsum(dO ∘ O)` per *query* row, but the backward kernel is parallelized over *key* tiles, each of which visits every query row. Precomputing D in its own tiny reduction kernel avoids every key-tile threadgroup redundantly recomputing it (and avoids a cross-threadgroup dependency). The rowsum(P∘dP) term from the FlashAttention paper is algebraically moved onto `dO∘O` so it can be computed without rebuilding P.
- **MLP stage 1 vs. stage 2 (`mlpForwardOne` / `mlpForwardTwo`, same split in backward)** — the down-projection `V@Dp` reduces over the *entire* hidden dimension, so every output tile needs every column tile of V finished. Same full-tensor barrier argument as QKV→attention.
- **`projBackwarddW` vs. `projBackwarddX`, and `computeGradDw` vs. `computeGradDx`** — the sibling dW and dX matmuls read the same gradients but want different grid shapes (dW tiles the `N×N` weight, dX tiles the `M×N` activation) and different transpose descriptors. Keeping them as separate dispatches keeps threadgroup occupancy high instead of one kernel where half the threadgroups branch idle (rule 3).
- **`mlpBackwardTwo` is the exception that proves the rule** — it *does* pack dUp, dDp, and dX into one kernel using two independent tilings over a 1-D grid, with each half guarded by its own bound and the host dispatching `max(hidden_tiles, dx_tiles)`. It works because the tile counts are close at this config; the attention-side equivalents were left split because their grids diverge more.
- **Residual adds and casts stay as their own trivial kernels** — they're memory-bound one-liners; fusing them into neighbors would save nothing measurable, and as standalone kernels they can be reused everywhere (both skip connections per block, both passes, the pos-embedding add).

## Numerics / precision policy

- **bf16** for weights, activations, and most gradients — halves bandwidth on what is largely a bandwidth-bound workload.
- **fp32 accumulation everywhere it matters**: the matmul2d accumulators, the attention output accumulator and softmax row statistics, logsumexp, LayerNorm mean/variance, and the loss.
- **fp32 atomic accumulators** for gradients that are scattered into concurrently: embedding table, LayerNorm dγ/dβ, attention dQ (and dQw — `matmul2d` requires a float destination when mixing a float operand with bfloat). There are no bf16 atomics on Metal, and these sums are exactly where bf16 accumulation would lose gradient signal. A `castFloatToBfloat` kernel converts back into the bf16 stream on-GPU.
- **fp32 master weights** in the Adam step (classic mixed-precision recipe): Adam updates the flat fp32 master copy, then `scatterWeight` re-quantizes to the bf16 buffers the next forward reads. Momentum/variance are stored bf16. The measured cost of this storage is 0.7% of the weight update after 100 steps (see [Correctness](#correctness-parity-with-pytorch)).

## Correctness: parity with PyTorch

`parity/` holds a numeric test against PyTorch. A build with `-DPARITY_DUMP=ON` writes the initial weights, each batch, each per-row loss, each gradient buffer that `MetalStep` read, and the Adam state at steps 1, 10, and 100. `parity/parity_torch.py` gives PyTorch the same weights and the same batches. The reference is fp32 autograd on the CPU.

```sh
cmake -S . -B parity/build -DCMAKE_BUILD_TYPE=Release -DPARITY_DUMP=ON -DMAX_ITERS=100
cmake --build parity/build && cp drake_lyrics.txt parity/build/
mkdir -p /tmp/parity_out && (cd parity/build && PARITY_DIR=/tmp/parity_out ./metalLLM)
python3 parity/parity_torch.py /tmp/parity_out --verbose   # a dump of 100 steps uses 1.5 GB
```

Results at the default config (256 × 384, PyTorch 2.9.1, measured 2026-12-01, full report in `parity/results_2026-12-01c/project_fixed.txt`):

| Check | Result |
|---|---|
| Loss at step 1 | 5.157403 against 5.157174 for PyTorch (difference 2.3e-4) |
| Gradient of all 65 tensors at step 1 | cosine 0.9998, relative error 2.0% |
| Gradient, tensor by tensor | relative error 0.2% (final LayerNorm, output projection) to 6.6% (`qw`, `kw` of block 0). The error increases with depth |
| `MetalStep` against `torch.optim.Adam` fp32, same gradients | relative error of the weight change: 0.001% at step 1, 0.2% at step 10, 0.7% at step 100 |
| Loss in a free run, steps 5 and 10 | 3.2983 and 3.4830 against 3.2982 and 3.4829 for PyTorch fp32 |
| Weight change in a free run against PyTorch fp32 | cosine 0.981 at step 1, 0.987 at step 10 |

How to read these numbers:

- **The yardstick for the gradient is 0.17%.** That is the error of the fp32 reference gradient after it is rounded to bf16. The remaining error comes from bf16 activations and bf16 intermediate gradients in the backward pass.
- **The yardstick for the free run is PyTorch in bf16.** A PyTorch run with bf16 weights on MPS gets a weight-change cosine of 0.982 and 0.987 against PyTorch fp32. metalLLM is as near to PyTorch fp32 as PyTorch bf16 is.
- **Step 100 of a free run does not show accuracy.** A PyTorch fp64 run has a cosine of only 0.77 against the fp32 run at step 100, because training at this learning rate is chaotic. Compare free runs at steps 1 and 10.
- **The bf16 second moment is too large.** The stored `v` is 6% higher (median) than the fp32 value at step 100, because small decays round away. This is the cause of the 0.7% in the table.

The test found two defects, and the two are fixed (2026-12-01):

- `mlpBackwardOne` sliced columns of `Dp` where the transposed `matmul2d` needs rows. `dV` was wrong, thus the gradients of `mlp_up`, of the second LayerNorm, and of all tensors below the last block were wrong (cosine 0.72 for all tensors). The loss still decreased, which hid the defect.
- `MetalStep` divided by `sqrt(v + eps)`. For the gradients of this model, `eps` was the larger term for approximately 80% of the elements, and the update at step 1 was 0.47 to 0.49 times the PyTorch update.

Neither fix changed the time for each iteration.

Limits: the test covers one config, one seed, and 100 steps. It does not cover other values of `BLOCK_SIZE` and `N_EMBED`, validation loss, or text samples.

## Execution / memory model

- All weights, activations, gradients, and Adam state are **GPU-resident**, allocated once at model construction (`model.h`). Per iteration the host writes only the input tokens and targets (256 × 4 B each) and reads back 256 loss floats.
- Forward, backward, and step each encode into **a single command buffer** — one `commit`/`wait` per phase, three per training iteration.
- Activations are cached per-block between forward and backward (ln outputs, Q/K/V, attention output, logsumexp, MLP hidden + ReLU mask, residuals). Backward-only scratch that is consumed in order (`dStream`, `dBranch`, `dXnorm`, …) is shared across all blocks.
- One pipeline state per kernel, shared by every block.

## Building and running

Requirements:

- Apple silicon Mac with an SDK recent enough for Metal 4 tensor ops (`<metal_tensor>` + MetalPerformancePrimitives)
- [metal-cpp](https://developer.apple.com/metal/cpp/) headers — set `METAL_CPP_DIR`, or place them at `~/.local/include/metal-cpp`
- CMake ≥ 3.20

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cd build && ./metalLLM   # expects drake_lyrics.txt in the working directory
```

CMake compiles every sibling `.metal` file to AIR via `xcrun metal` and links them into `default.metallib`, which the binary loads as the default library at startup.

Model dims are CMake cache variables, so no source edits are needed to change them (`N_EMBED` reaches both the C++ and the shaders from the one variable):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBLOCK_SIZE=128 -DN_EMBED=256 -DMAX_ITERS=100
```

Defaults are `BLOCK_SIZE=256`, `N_EMBED=384`, `MAX_ITERS=1000`. `N_EMBED` must be a multiple of 64.

Training prints one line per iteration:

```
iter 42 | loss 2.13 | 12.85 ms
```

### Performance

Benchmarked on an M4 MacBook Air (16 GB, macOS 26.3) against two architecturally identical twins: **Apple's MLX** (0.32.0) and **PyTorch on MPS** (2.9.1), each in eager and compiled modes. Both twins match this implementation in architecture and hyperparameters — char vocab padded to a multiple of 64, learned positional embeddings, 6 pre-LN blocks (causal MHA with head_size 64, 2× ReLU MLP, no biases anywhere), final LN + untied output projection, batch = 1 sequence, Adam(3e-3, 0.9/0.999, 1e-8), bf16. The twins do not share the weight initialization or the batches of metalLLM, and they keep the weights and the Adam state in bf16 with no fp32 master copy. The timing tables use these twins; the numeric comparison is in [Correctness](#correctness-parity-with-pytorch). They are included as [`bench_mlx.py`](bench_mlx.py) and [`bench_torch.py`](bench_torch.py) — run from a directory containing `drake_lyrics.txt`:

```sh
python3 bench_mlx.py   256 384            # BLOCK_SIZE N_EMBED, eager
python3 bench_mlx.py   256 384 compile    # with mx.compile
python3 bench_torch.py 256 384            # eager
python3 bench_torch.py 256 384 compile    # with torch.compile
python3 bench_torch.py 256 384 fused      # eager, torch.optim.Adam(fused=True)
```

metalLLM needs no separate harness — the training loop already prints per-iter times. Set the dims at configure time (they reach `main.cpp` *and* the shaders from one variable, see the note below):

```sh
cmake -S . -B build -DBLOCK_SIZE=256 -DN_EMBED=384 -DMAX_ITERS=100 && cmake --build build
```

All three sync three times per iteration, so dispatch overhead is counted the same way everywhere: metalLLM commits and waits on one command buffer per phase, PyTorch syncs on `loss.item()` / `torch.mps.synchronize()`, and MLX — which is lazy — has its phase boundaries forced explicitly (`mx.eval(loss)` evaluates only the forward subgraph, `mx.eval(grads)` then runs the backward off the cached forward, `mx.eval(params, opt.state)` forces the update).

Times are the **median** full training iteration (forward + backward + Adam step) at steady state — iters 11+ for eager/metalLLM, 41+ for compiled so all compilation is excluded — pooled across 3 rounds of 100 iterations. Median rather than mean because the logs carry occasional 40–90 ms OS-scheduler spikes that skew a mean but not a median. The variant order was rotated every round and every config, so no implementation systematically occupied the hot slot on this fanless machine:

| `BLOCK_SIZE` | `N_EMBED` | metalLLM | MLX eager | MLX compiled | PyTorch eager | PyTorch compiled | vs MLX eager | vs PyTorch eager |
|---|---|---|---|---|---|---|---|---|
| 64  | 128 | 3.6 ms | 3.5 ms | 5.0 ms | 12.0 ms | 10.1 ms | 0.97× | 3.37× |
| 64  | 256 | 4.4 ms | 4.2 ms | 6.9 ms | 16.8 ms | 21.8 ms | 0.95× | 3.83× |
| 128 | 128 | 3.2 ms | 3.8 ms | 7.2 ms | 12.7 ms | 11.8 ms | 1.18× | 3.92× |
| 128 | 256 | 5.0 ms | 4.9 ms | 4.8 ms | 12.4 ms | 16.0 ms | 0.98× | 2.49× |
| 256 | 128 | 4.0 ms | 4.7 ms | 4.8 ms | 15.8 ms | 19.2 ms | 1.18× | 3.95× |
| 256 | 256 | 6.4 ms | 6.6 ms | 8.0 ms | 12.2 ms | 22.5 ms | 1.04× | 1.91× |

**metalLLM is level with MLX.** Across all six configs it lands within ±20% — ahead by ~1.18× at `N_EMBED` = 128, tied at 256. MLX is Apple's own array framework with hand-tuned kernels and a fused lazy graph, so parity with hand-written shaders is the meaningful result; there is no headroom being left on the table by going raw Metal, and none obviously left to gain either. Against PyTorch eager both are 1.9–4.0× faster, with the widest margins on small/wide configs where PyTorch's per-op dispatch overhead dominates.

Neither compiler helps. `mx.compile` is slower than MLX eager in 5 of 6 configs, and `torch.compile` (Inductor's experimental MPS backend) is slower than PyTorch eager in 4 of 6. At these sizes the tuned library kernels that eager mode dispatches beat the generated ones, and there is not enough per-op overhead left to fuse away to pay for it.

**Caveats.** At these sizes all implementations are substantially launch-bound, which is why times don't scale linearly with dimensions. More importantly, the two *compiled* columns are much less reproducible than the rest: round-to-round spread reached 110% for MLX compiled and 49% for PyTorch compiled, versus ≤8% for metalLLM and MLX eager. This is thermal, not warmup — the runs are flat from iteration 1 at whichever level they land on, and a run's speed depends on how hot the chip already was when it started (`torch.compile` at 64 × 256 ramps 10.5 → 22 ms within a single round and stays there). The compiled paths draw enough sustained GPU load to throttle a fanless Air. Treat the two eager columns as measured and the compiled ones as indicative. On least-throttled numbers (best of the 3 rounds) the ordering is unchanged: metalLLM 3.0–6.4 ms, MLX eager 3.4–6.6 ms, PyTorch eager 10.2–16.2 ms.

**The PyTorch columns use the default Adam.** In PyTorch 2.9.1 the default on MPS is a chain of approximately nine ops for each parameter tensor. `fused=True` is not the default. Measured on 2026-12-01 at 256 × 384 on AC power (three rotated rounds, median of iterations 11 to 100):

| Variant | Forward | Backward | Optimizer | Total |
|---|---|---|---|---|
| metalLLM | | | | 10.3 to 10.4 ms |
| PyTorch eager, default Adam | 5.0 ms | 5.4 ms | 4.8 ms | 15.1 to 15.2 ms |
| PyTorch eager, `fused=True` | 5.2 or 7.0 ms | 5.7 to 7.9 ms | 1.9 to 2.3 ms | 12.9 ms (one round), 16.8 to 17.1 ms (two rounds) |

The fused optimizer phase of PyTorch is as fast as the Adam phase of metalLLM (2.2 ms of GPU time). The total of a fused run is at one of two levels, and the cause of the slower forward and backward phases is not known. Thus the optimizer is an advantage against the default PyTorch path only.

**The tables above are from before 2026-12-01.** They came from the kernels before the two fixes in [Correctness](#correctness-parity-with-pytorch). The fixes did not change the iteration time (10.33 to 10.36 ms before the `mlpBackwardOne` fix, 10.39 to 10.43 ms after, same session). Loss values from before that date came from the wrong MLP gradient.

Power source matters for the same reason: on battery, macOS drops GPU clocks and the Metal loop — nearly all GPU work — slows up to ~2× while PyTorch's CPU-dispatch-heavy loop barely changes, enough to flip the closest configs. Benchmark plugged in.

<details>
<summary>Earlier PyTorch-only measurements (superseded)</summary>

The table below predates the methodology above (means over a single unrotated run, whole-millisecond timer resolution on the metalLLM column). It is kept because it covers `N_EMBED` 384 and 512, which the sweep above does not. Its PyTorch numbers do not fully reproduce under the rotated methodology — 64 × 256 eager measures 16.8 ms above versus 10.2 ms here — while its metalLLM numbers do, so the two tables should not be read together.

| `BLOCK_SIZE` | `N_EMBED` | metalLLM | PyTorch eager | PyTorch compiled | vs eager | vs compiled |
|---|---|---|---|---|---|---|
| 64  | 256 | 5.7 ms  | 10.2 ms | 6.8 ms  | 1.78× | 1.18× |
| 64  | 384 | 7.3 ms  | 11.3 ms | 9.4 ms  | 1.55× | 1.30× |
| 64  | 512 | 6.0 ms  | 14.1 ms | 15.8 ms | 2.35× | 2.64× |
| 128 | 256 | 4.3 ms  | 9.4 ms  | 6.8 ms  | 2.21× | 1.60× |
| 128 | 384 | 7.0 ms  | 10.8 ms | 12.7 ms | 1.55× | 1.82× |
| 128 | 512 | 10.0 ms | 14.9 ms | 20.5 ms | 1.49× | 2.05× |
| 256 | 256 | 6.0 ms  | 9.2 ms  | 10.3 ms | 1.54× | 1.72× |
| 256 | 384 | 13.4 ms | 14.0 ms | 20.1 ms | 1.04× | 1.50× |
| 256 | 512 | 14.7 ms | 21.3 ms | 32.5 ms | 1.45× | 2.21× |

</details>

Note for non-default dims: `N_EMBED` is compiled into the shaders as well as `main.cpp` (`linear.metal` and `mlp.metal` bake it into `matmul2d` descriptors). Both now read it from the single `-DN_EMBED=` CMake variable, which is passed to the C++ compile and to `xcrun metal`, so they can no longer drift apart — a mismatch used to silently leave gradient tails unwritten and NaN the loss. `N_EMBED` must be a multiple of 64 (`N_HEADS` derives as `N_EMBED / 64`).

## Repo layout notes

- `model.h` — the whole host-side model: buffer allocation, pipeline setup, and the `forward()` / `backward()` / `step()` encoders. Depends on structs in `main.cpp`, so it's included after them.
- `main.cpp` — kernel param structs, weight init (GPT-2-style: 0.02 std, residual projections scaled by 1/√(2·N_LAYERS)), char tokenizer plumbing, training loop.
- `bench_torch.py`, `bench_mlx.py` — the architecturally identical PyTorch and MLX models used for the benchmark table above. Both take `BLOCK_SIZE N_EMBED [compile]` and print in the same per-iter format as the training loop. `bench_torch.py` also accepts `onesync`, `fused`, and `fused_onesync`.
- `parity/` — the numeric test against PyTorch: `parity_dump.h` (the dump, compiled only with `-DPARITY_DUMP=ON`), `parity_torch.py` (the comparison), `RESULTS_2026-12-01.md` and the `results_*` folders (reports and logs).
- `apple-fb-repro/` — a self-contained repro filed with Apple Feedback: `flashAttentionForward` is miscompiled by the Metal compiler at default optimization (row 0 of a causal head must equal V row 0; it doesn't) but passes when the metallib is compiled with `-O0`.

## References

- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention-3](https://arxiv.org/abs/2407.08608)
- [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
