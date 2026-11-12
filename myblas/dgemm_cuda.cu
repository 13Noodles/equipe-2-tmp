#include <cuda.h>
#include <cuda_runtime.h>
#include <stdbool.h>

#define CUDA_CHECK                                                                                                                                             \
    do {                                                                                                                                                       \
        cudaError_t err = cudaGetLastError();                                                                                                                  \
        if (err != cudaSuccess)                                                                                                                                \
            return err;                                                                                                                                        \
        err = cudaDeviceSynchronize();                                                                                                                         \
        if (err != cudaSuccess)                                                                                                                                \
            return err;                                                                                                                                        \
    } while (0)

#define DEFINE_DGEMM_1D(NAME, INDEX_A, INDEX_B)                                                                                                                \
    __global__ void NAME(                                                                                                                                      \
        const int factor_x, const int M, const int N, const int K, const double alpha, const double *A, const double *B, const double beta, double *C) {       \
        int base_idx = blockIdx.x * blockDim.x * factor_x + threadIdx.x;                                                                                       \
                                                                                                                                                               \
        for (int idx = base_idx, fx = 0; fx < factor_x; fx++, idx = base_idx + fx * blockDim.x) {                                                              \
            if (idx < M * N) {                                                                                                                                 \
                int m = idx % M;                                                                                                                               \
                int n = idx / M;                                                                                                                               \
                                                                                                                                                               \
                double sum = 0.0;                                                                                                                              \
                for (int k = 0; k < K; k++) {                                                                                                                  \
                    sum += A[INDEX_A] * B[INDEX_B];                                                                                                            \
                }                                                                                                                                              \
                                                                                                                                                               \
                C[M * n + m] = beta * C[M * n + m] + alpha * sum;                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

DEFINE_DGEMM_1D(dgemm_cuda_1D_NN, M *k + m, K *n + k)
DEFINE_DGEMM_1D(dgemm_cuda_1D_NT, M *k + m, N *k + n)
DEFINE_DGEMM_1D(dgemm_cuda_1D_TN, K *m + k, K *n + k)
DEFINE_DGEMM_1D(dgemm_cuda_1D_TT, K *m + k, N *k + n)

extern "C" cudaError_t dgemm_cuda_1D_wrapper(const int factor_x, const int factor_y, bool transA, bool transB, const int nb_threads_x, const int nb_threads_y,
                                             const int M, const int N, const int K, const double alpha, const double *A, const double *B, const double beta,
                                             double *C) {
    dim3 grid((M * N + (nb_threads_x * factor_x) - 1) / (nb_threads_x * factor_x));
    dim3 block(nb_threads_x);

    if (!transA && !transB)
        dgemm_cuda_1D_NN<<<grid, block>>>(factor_x, M, N, K, alpha, A, B, beta, C);
    else if (!transA && transB)
        dgemm_cuda_1D_NT<<<grid, block>>>(factor_x, M, N, K, alpha, A, B, beta, C);
    else if (transA && !transB)
        dgemm_cuda_1D_TN<<<grid, block>>>(factor_x, M, N, K, alpha, A, B, beta, C);
    else
        dgemm_cuda_1D_TT<<<grid, block>>>(factor_x, M, N, K, alpha, A, B, beta, C);

    CUDA_CHECK;
    return cudaSuccess;
}

#define DEFINE_DGEMM_2D(NAME, INDEX_A, INDEX_B)                                                                                                                \
    __global__ void NAME(const int factor_x,                                                                                                                   \
                         const int factor_y,                                                                                                                   \
                         const int M,                                                                                                                          \
                         const int N,                                                                                                                          \
                         const int K,                                                                                                                          \
                         const double alpha,                                                                                                                   \
                         const double *A,                                                                                                                      \
                         const double *B,                                                                                                                      \
                         const double beta,                                                                                                                    \
                         double *C) {                                                                                                                          \
        int base_n = blockIdx.x * blockDim.x * factor_x + threadIdx.x;                                                                                         \
        int base_m = blockIdx.y * blockDim.y * factor_y + threadIdx.y;                                                                                         \
                                                                                                                                                               \
        for (int n = base_n, fx = 0; fx < factor_x; fx++, n = base_n + fx * blockDim.x) {                                                                      \
            for (int m = base_m, fy = 0; fy < factor_y; fy++, m = base_m + fy * blockDim.y) {                                                                  \
                if (m < M && n < N) {                                                                                                                          \
                    double sum = 0.0;                                                                                                                          \
                    for (int k = 0; k < K; k++) {                                                                                                              \
                        sum += A[INDEX_A] * B[INDEX_B];                                                                                                        \
                    }                                                                                                                                          \
                                                                                                                                                               \
                    C[M * n + m] = beta * C[M * n + m] + alpha * sum;                                                                                          \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

DEFINE_DGEMM_2D(dgemm_cuda_2D_NN, M *k + m, K *n + k)
DEFINE_DGEMM_2D(dgemm_cuda_2D_NT, M *k + m, N *k + n)
DEFINE_DGEMM_2D(dgemm_cuda_2D_TN, K *m + k, K *n + k)
DEFINE_DGEMM_2D(dgemm_cuda_2D_TT, K *m + k, N *k + n)

extern "C" cudaError_t dgemm_cuda_2D_wrapper(const int factor_x, const int factor_y, bool transA, bool transB, const int nb_threads_x, const int nb_threads_y,
                                             const int M, const int N, const int K, const double alpha, const double *A, const double *B, const double beta,
                                             double *C) {
    int nb_blocks_N = (N + (nb_threads_x * factor_x) - 1) / (nb_threads_x * factor_x);
    int nb_blocks_M = (M + (nb_threads_y * factor_y) - 1) / (nb_threads_y * factor_y);

    dim3 grid(nb_blocks_N, nb_blocks_M);
    dim3 block(nb_threads_x, nb_threads_y);

    if (!transA && !transB)
        dgemm_cuda_2D_NN<<<grid, block>>>(factor_x, factor_y, M, N, K, alpha, A, B, beta, C);
    else if (!transA && transB)
        dgemm_cuda_2D_NT<<<grid, block>>>(factor_x, factor_y, M, N, K, alpha, A, B, beta, C);
    else if (transA && !transB)
        dgemm_cuda_2D_TN<<<grid, block>>>(factor_x, factor_y, M, N, K, alpha, A, B, beta, C);
    else
        dgemm_cuda_2D_TT<<<grid, block>>>(factor_x, factor_y, M, N, K, alpha, A, B, beta, C);

    CUDA_CHECK;
    return cudaSuccess;
}
