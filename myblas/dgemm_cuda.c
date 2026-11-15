/**
 *
 * @file dgemm_cuda.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the CUDA version of the dgemm.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include "algonum.h"
#include "myblas.h"
#include <stdbool.h>
#include <string.h>

#define CUDA_CHECK(call)                                                                                                                                       \
    do {                                                                                                                                                       \
        if (call != cudaSuccess) {                                                                                                                             \
            return ALGONUM_FAIL;                                                                                                                               \
        }                                                                                                                                                      \
    } while (0)

static int cuda_nb_threads_x = -1;
static int cuda_nb_threads_y = -1;
static int cuda_factor_x = -1;
static int cuda_factor_y = -1;

typedef cudaError_t cuda_dgemm_wrapper_t(const int factor_x, const int factor_y, bool transA, bool transB, const int cuda_nb_threads_x,
                                         const int cuda_nb_threads_y, const int M, const int N, const int K, const double alpha, const double *A,
                                         const double *B, const double beta, double *C);

extern cuda_dgemm_wrapper_t dgemm_cuda_1D_wrapper;
extern cuda_dgemm_wrapper_t dgemm_cuda_2D_wrapper;

int dgemm_cuda_caller(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                      const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc,
                      cuda_dgemm_wrapper_t *wrapper) {
    if (layout != CblasColMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    if (cuda_nb_threads_x <= 0 || cuda_nb_threads_y <= 0 || cuda_factor_x <= 0 || cuda_factor_y <= 0) {
        return ALGONUM_FAIL;
    }

    double *gpu_A = NULL, *gpu_B = NULL, *gpu_C = NULL;

    CUDA_CHECK(cudaMalloc((void **)&gpu_A, M * K * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&gpu_B, K * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&gpu_C, M * N * sizeof(double)));

    const bool isTransA = !(transA == CblasNoTrans);
    const bool isTransB = !(transB == CblasNoTrans);

    const int A_rows = isTransA ? K : M;
    const int A_cols = isTransA ? M : K;

    const int B_rows = isTransB ? N : K;
    const int B_cols = isTransB ? K : N;

    CUDA_CHECK(cudaMemcpy2D(gpu_A, A_rows * sizeof(double), A, lda * sizeof(double), A_rows * sizeof(double), A_cols, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy2D(gpu_B, B_rows * sizeof(double), B, ldb * sizeof(double), B_rows * sizeof(double), B_cols, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy2D(gpu_C, M * sizeof(double), C, ldc * sizeof(double), M * sizeof(double), N, cudaMemcpyHostToDevice));

    CUDA_CHECK(wrapper(cuda_factor_x, cuda_factor_y, isTransA, isTransB, cuda_nb_threads_x, cuda_nb_threads_y, M, N, K, alpha, gpu_A, gpu_B, beta, gpu_C));
    CUDA_CHECK(cudaMemcpy2D(C, ldc * sizeof(double), gpu_C, M * sizeof(double), M * sizeof(double), N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(gpu_A));
    CUDA_CHECK(cudaFree(gpu_B));
    CUDA_CHECK(cudaFree(gpu_C));

    return ALGONUM_SUCCESS;
}

int dgemm_cuda_1D(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                  const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    return dgemm_cuda_caller(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_cuda_1D_wrapper);
}

int dgemm_cuda_2D(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                  const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    return dgemm_cuda_caller(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_cuda_2D_wrapper);
}

int dgemm_cuda(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    return dgemm_cuda_caller(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_cuda_2D_wrapper);
}

#define REGISTER_DGEMM_CUDA_VARIANT(suffix, func, display_name, description)                                                                                   \
    static dgemm_fct_t valid_dgemm_##suffix __attribute__((unused)) = func;                                                                                    \
                                                                                                                                                               \
    fct_list_t fct_dgemm_##suffix;                                                                                                                             \
                                                                                                                                                               \
    static void dgemm_init_##suffix(void) __attribute__((constructor));                                                                                        \
                                                                                                                                                               \
    static void dgemm_init_##suffix(void) {                                                                                                                    \
        memset(&fct_dgemm_##suffix, 0, sizeof(fct_list_t));                                                                                                    \
        fct_dgemm_##suffix.cuda = 1;                                                                                                                           \
        fct_dgemm_##suffix.mpi = 0;                                                                                                                            \
        fct_dgemm_##suffix.tiled = 0;                                                                                                                          \
        fct_dgemm_##suffix.starpu = 0;                                                                                                                         \
        fct_dgemm_##suffix.name = display_name;                                                                                                                \
        fct_dgemm_##suffix.helper = description;                                                                                                               \
        fct_dgemm_##suffix.fctptr = func;                                                                                                                      \
        fct_dgemm_##suffix.next = NULL;                                                                                                                        \
                                                                                                                                                               \
        cuda_nb_threads_x = myblas_getenv_value_int("CUDA_NB_THREADS_X", 16);                                                                                  \
        cuda_nb_threads_y = myblas_getenv_value_int("CUDA_NB_THREADS_Y", 16);                                                                                  \
        cuda_factor_x = myblas_getenv_value_int("CUDA_FACTOR_X", 1);                                                                                           \
        cuda_factor_y = myblas_getenv_value_int("CUDA_FACTOR_Y", 1);                                                                                           \
                                                                                                                                                               \
        register_fct(&fct_dgemm_##suffix, ALGO_GEMM);                                                                                                          \
    }

REGISTER_DGEMM_CUDA_VARIANT(cuda, dgemm_cuda, "cuda", "CUDA implementation of DGEMM, default version")

/*
REGISTER_DGEMM_CUDA_VARIANT(cuda_1D, dgemm_cuda_1D, "cuda_1D", "CUDA implementation of DGEMM, 1D version")
REGISTER_DGEMM_CUDA_VARIANT(cuda_2D, dgemm_cuda_2D, "cuda_2D", "CUDA implementation of DGEMM, 2D version")
*/
