#include "common.cuh"
#include "kernel.cuh"

#define BLOCKSIZE 32U

__global__ void sgemm_smem_blocking(int M, int N, int K, float alpha,
                            const float* __restrict__ A,
                            const float* __restrict__ B,
                            float beta, float* __restrict__ C)
{
    // C block(outer) calculated by this thread block
    const uint blockRow = blockIdx.x;
    const uint blockCol = blockIdx.y;

    // allocate buffer for A and B in SMEM
    __shared__ float As[BLOCKSIZE * BLOCKSIZE];
    __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

    // row and col (inner) calculated by this thread
    const uint threadRow = threadIdx.x / BLOCKSIZE;
    const uint threadCol = threadIdx.x % BLOCKSIZE;

    // move A and B pointers to start of block
    A += blockRow * K * BLOCKSIZE;
    B += blockCol * BLOCKSIZE;
    C += blockRow * N * BLOCKSIZE + blockCol * BLOCKSIZE;

    const int row = blockRow * BLOCKSIZE + threadRow;
    const int col = blockCol * BLOCKSIZE + threadCol;

    float acc = 0.0f;

    for (int blkIdx = 0; blkIdx < K; blkIdx += BLOCKSIZE)
    {
        const int kGaurd = K - blkIdx;

        As[threadRow * BLOCKSIZE + threadCol] =
            (row < M && threadCol < kGaurd) ? A[threadRow * K + threadCol] : 0.0f;
        Bs[threadRow * BLOCKSIZE + threadCol] =
            (col < N && threadRow < kGaurd) ? B[threadRow * N + threadCol] : 0.0f;

        // block till cache is populated
        __syncthreads();
        A += BLOCKSIZE;
        B += BLOCKSIZE * N;

        // calc dot product on cached block
        for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx)
        {
            acc += As[threadRow * BLOCKSIZE + dotIdx] * Bs[dotIdx * BLOCKSIZE + threadCol];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[threadRow * N + threadCol] = alpha * acc + beta * C[threadRow * N + threadCol];
    }
}

void launch_smem_blocking(const GemmProblem& p, cudaStream_t stream) {
    dim3 gridDim(div_ceil(p.M, BLOCKSIZE), div_ceil(p.N, BLOCKSIZE));
    dim3 blockDim(BLOCKSIZE * BLOCKSIZE);

    // cudaFuncSetAttribute(sgemm_smem_blocking<32>,
    //                      cudaFuncAttributePreferredSharedMemoryCarveout,
    //                      cudaSharedmemCarveoutMaxShared);

    sgemm_smem_blocking<<<gridDim, blockDim>>>(p.M, p.N, p.K, p.alpha, p.A, p.B, p.beta, p.C);

    CUDA_CHECK(cudaGetLastError());
}
