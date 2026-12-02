//Reproduces a Metal shader compiler codegen bug: the `if (k_tile == tile)`
//branch guarding the causal mask is dropped at default optimization when the
//kernel also uses mpp::tensor_ops matmul2d. Compiling this file with -O0
//produces correct results; default optimization silently skips the mask.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct AttentionParams {
    uint M;
    uint N;
    const uint D;
    const uint NH;
};

constant uint TILE_M = 64;
constant uint TILE_N = 64;
constant int HEAD_SIZE = 64;

kernel void flashAttentionForward (
    threadgroup float* O [[threadgroup(0)]],
    threadgroup bfloat* S [[threadgroup(1)]],
    threadgroup float* row_max [[threadgroup(2)]],
    threadgroup float* row_sum [[threadgroup(3)]],
    device bfloat* q [[buffer(0)]],
    device bfloat* k [[buffer(1)]],
    device bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* l [[buffer(4)]],
    constant AttentionParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    const uint num_tiles = p.M / TILE_M;
    const uint tile = gid % num_tiles;
    const uint head = gid / num_tiles;
    const uint head_offset = head * p.D;
    const uint global_row_start = tile * TILE_M;
    if (tile > p.M / TILE_M || head > p.NH) return;

    for (uint i = tid; i < TILE_M * p.D; i += tptg) O[i] = bfloat(0);
    for (uint i = tid; i < TILE_M; i += tptg) { row_max[i] = -INFINITY; row_sum[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Qt(q, dextents<int32_t, 2>(p.N, p.M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Kt(k, dextents<int32_t, 2>(p.N, p.M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Vt(v, dextents<int32_t, 2>(p.N, p.M));

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> St(S, dextents<int32_t, 2>(TILE_N, TILE_M));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ot(O, dextents<int32_t, 2>(p.D, TILE_M));

    constexpr auto desc = matmul2d_descriptor(
        TILE_M, TILE_N, HEAD_SIZE,
        false, true, false);

    constexpr auto desc_nt = matmul2d_descriptor(
        TILE_M, TILE_N, HEAD_SIZE,
        false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc, execution_simdgroups<4>> op;
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;

    auto mQ = Qt.slice(head_offset, global_row_start);
    float d_sqrt = 1 / sqrt(float(p.D));

    for (int k_tile = 0; k_tile<=tile; ++k_tile) {
        auto mK = Kt.slice(head_offset, k_tile * TILE_N);
        op.run(mQ, mK, St);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        //BUG: at default optimization this branch's effect vanishes: no -inf
        //is ever written, so the causal mask is silently dropped. At -O0 it
        //behaves correctly.
        for (int i = tid; i<(TILE_M*TILE_N); i+=tptg) {
            float val = S[i] * d_sqrt;
            int sign = 0;
            if (k_tile == tile) {
                int row = i >> 6;
                int col = i & (TILE_N - 1);
                sign = (row-col) >> 31;
            }
            S[i] = bfloat(val + as_type<float>(sign & as_type<int>(-INFINITY)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int row = sgid; row<TILE_M; row+=nsg) {
            uint row_start = row* TILE_N;
            float new_max = -INFINITY;
            for (int col = lane; col<TILE_N; col += 32) {
                new_max = max(new_max, S[row_start + col]);
            }
            new_max = simd_max(new_max);
            float old_max = row_max[row];
            new_max = max(new_max, old_max);
            float exp_diff = exp(old_max - new_max);
            float local_sum = 0.0f;
            for (int col = lane; col<TILE_N; col += 32) {
                float val = exp(S[row*TILE_N + col] - new_max);
                S[row * TILE_N + col] = bfloat(val);
                local_sum += val;
            }
            for (int o_col = lane; o_col<p.D; o_col+= 32) {
                O[row * p.D + o_col] = O[row*p.D + o_col] * exp_diff;
            }
            if (lane == 0) {
                row_max[row] = new_max;
            }
            local_sum = simd_sum(local_sum);
            if (lane == 0) {row_sum[row] = row_sum[row] * exp_diff + local_sum;}
        }
        auto mV = Vt.slice(head_offset, k_tile * TILE_N);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_nt.run(St, mV, Ot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int row = sgid; row < TILE_M; row += nsg) {
        float sum_repr = 1 / row_sum[row];
        l[(global_row_start + row) * p.NH + head] = row_max[row] + log(row_sum[row]);
        for (int col = lane; col < p.D; col += 32) {
            out[(global_row_start + row) * p.N + head_offset+col] = bfloat(O[row*p.D + col] * sum_repr);
        }
    }
}
