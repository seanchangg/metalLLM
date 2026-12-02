#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct mlaParams {
    uint T;
    uint H;
    uint D_in;
    uint D_l;
    uint D_h;
}

constant uint TILE_M = 64;
constant uint TILE_N = 64;
constant int HEAD_SIZE = 64;
constant int N_EMBED = 384;


kernel void computeQKV (
    device bfloat* X [[buffer(0)]],
    device bfloat* q [[buffer(1)]],
    device bfloat* k [[buffer(2)]],
    device bfloat* v [[buffer(3)]],
    device bfloat* q_w [[buffer(4)]],
    device bfloat* k_w [[buffer(5)]],
    device bfloat* v_w [[buffer(6)]],
    constant AttentionParams& p [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]] //which row of QKV this threadgroup is computing
    ) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Xt(X, dextents<int32_t, 2>(p.D_in, p.T)); // x=K, y=M
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> QWt(q_w, dextents<int32_t, 2>(p.D_in, p.D_in));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> KWt(k_w, dextents<int32_t, 2>(p.D_in, p.D_in));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> VWt(v, dextents<int32_t, 2>(p.D_in, p.D_in));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Qt(q, dextents<int32_t, 2>(p.D_in, p.T));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Kt(k, dextents<int32_t, 2>(p.D_in, p.T));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Vt(v, dextents<int32_t, 2>(p.D_in, p.T));
    constexpr auto desc = matmul2d_descriptor(
        64,                               // m: output tile rows
        64,                               // n: output tile cols
        static_cast<int>(dynamic_extent), // k: read full K from the tensors. So dynamic extent automatically reduces over K internally. No need to write the logic myself
        false, false, false); // no transpose, full precision
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = Xt.slice(0, gid.x * 64); // A rows [gid.x*64 ..], all K
    auto mQW = QWt.slice(gid.y * 64, 0);           // B cols [gid.y*64 ..], all K
    auto mQ = Qt.slice(gid.y * 64, gid.x * 64); // the 64x64 output tile
    auto mKW = KWt.slice(gid.y * 64, 0);           // B cols [gid.y*64 ..], all K
    auto mK = Kt.slice(gid.y * 64, gid.x * 64); // the 64x64 output tile
    auto mVW = VWt.slice(gid.y * 64, 0);           // B cols [gid.y*64 ..], all K
    auto mV = Vt.slice(gid.y * 64, gid.x * 64); // the 64x64 output tile
    op.run(mA,mQW,mQ);
    op.run(mA,mKW,mK);
    op.run(mA,mVW,mV);
}
