#include <metal_stdlib>
#include <metal_tensor>

using namespace metal;

kernel void situgluforward(
    device bfloat* x [[buffer(0)]], //t x l where l is latent dimension of expert
    device bfloat* gate [[buffer(1)]], //t x l in (0, 1)
    device bfloat* up [[buffer(2)]], //t x l in (-1, 1) before getting multiplied by beta
    device float* beta1 [[buffer(3)]], //1 x l gate branch
    device float* beta2 [[buffer(4)]], //1 x l gate branch