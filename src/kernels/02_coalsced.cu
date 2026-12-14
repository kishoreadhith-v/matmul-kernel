#include "common.cuh"
#include "kernel.cuh"

#define BLOCKSIZE 32U

__global__ void sgemm_coalesced(int M, int N, int K, float alpha,
                            const float* __restrict__ A,
                            const float* __restrict__ B,
                            float beta, float* __restrict__ C)
{
    const int row = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
    const int col = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

    if (row < M && col < N)
    {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

void launch_coalesced(const GemmProblem& p, cudaStream_t stream) {
    dim3 gridDim(div_ceil(p.M, BLOCKSIZE), div_ceil(p.N, BLOCKSIZE));
    dim3 blockDim(BLOCKSIZE * BLOCKSIZE);

    sgemm_coalesced<<<gridDim, blockDim, 0>>>(p.M, p.N, p.K, p.alpha, p.A, p.B, p.beta, p.C);

    CUDA_CHECK(cudaGetLastError());
}
