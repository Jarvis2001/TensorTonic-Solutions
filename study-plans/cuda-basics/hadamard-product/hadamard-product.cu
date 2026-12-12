//H200

#include <cuda_runtime.h>
#include <algorithm>

__global__ void hadamard_vec4_multi_gpu(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        size_t total) {
    const size_t vec_total = total / 4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;

    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4* C4 = reinterpret_cast<float4*>(C);

    // Unrolled by 2x float4 (8 floats = 32 bytes per thread per step)
    // Helps keep memory pipelines busy on high-bandwidth HBM3/HBM3e (H100/H200)
    const size_t pair_total = vec_total / 2;
    for (size_t i = tid; i < pair_total; i += stride) {
        const size_t i0 = i * 2;
        const size_t i1 = i0 + 1;

        float4 a0 = A4[i0];
        float4 b0 = B4[i0];
        float4 a1 = A4[i1];
        float4 b1 = B4[i1];

        C4[i0] = make_float4(a0.x * b0.x, a0.y * b0.y, a0.z * b0.z, a0.w * b0.w);
        C4[i1] = make_float4(a1.x * b1.x, a1.y * b1.y, a1.z * b1.z, a1.w * b1.w);
    }

    // Odd float4 tail
    const size_t odd_idx = pair_total * 2 + tid;
    if (odd_idx < vec_total) {
        float4 a = A4[odd_idx];
        float4 b = B4[odd_idx];
        C4[odd_idx] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }

    // Scalar tail for remaining 0..3 elements
    for (size_t i = vec_total * 4 + tid; i < total; i += stride) {
        C[i] = A[i] * B[i];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (total == 0) return;

    int device = 0;
    int sm_count = 132;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    }

    const int threads = 256;
    const size_t work_items = std::max<size_t>(1, (total + 7) / 8);
    const size_t needed_blocks = (work_items + threads - 1) / threads;
    // ~32 blocks per SM gives plenty of resident warps to hide memory latency
    const size_t max_blocks = static_cast<size_t>(sm_count) * 32;
    const int blocks = static_cast<int>(std::min(needed_blocks, max_blocks));

    hadamard_vec4_multi_gpu<<<blocks, threads>>>(A, B, C, total);
    cudaDeviceSynchronize();
}