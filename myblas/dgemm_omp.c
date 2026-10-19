/**
 *
 * @file dgemm_omp.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the OpenMP version
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include "myblas.h"

#define DGEMM_JKI(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        _Pragma("omp parallel for") for (n = 0; n < N; n++) {                                                                                                  \
            if (beta != 1.) {                                                                                                                                  \
                for (m = 0; m < M; m++) {                                                                                                                      \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
            }                                                                                                                                                  \
            for (k = 0; k < K; k++) {                                                                                                                          \
                for (m = 0; m < M; m++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_KJI(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        if (beta != 1.) {                                                                                                                                      \
            _Pragma("omp parallel for") for (m = 0; m < M; m++) {                                                                                              \
                for (n = 0; n < N; n++) {                                                                                                                      \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
        for (k = 0; k < K; k++) {                                                                                                                              \
            _Pragma("omp parallel for") for (n = 0; n < N; n++) {                                                                                              \
                for (m = 0; m < M; m++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

int dgemm_omp(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha, const double *A,
              const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    int m, n, k;

    if (transA == CblasNoTrans) {
        if (transB == CblasNoTrans) {
            DGEMM_JKI(k, m, n, k)
        } else {
            DGEMM_JKI(k, m, k, n)
        }
    } else {
        if (transB == CblasNoTrans) {
            DGEMM_KJI(m, k, n, k)
        } else {
            DGEMM_KJI(m, k, k, n)
        }
    }

    return ALGONUM_SUCCESS;
}

#define REGISTER_DGEMM_VARIANT(suffix, func, display_name, description)                                                                                        \
    static dgemm_fct_t valid_dgemm_##suffix __attribute__((unused)) = func;                                                                                    \
                                                                                                                                                               \
    fct_list_t fct_dgemm_##suffix;                                                                                                                             \
                                                                                                                                                               \
    static void dgemm_init_##suffix(void) __attribute__((constructor));                                                                                        \
                                                                                                                                                               \
    static void dgemm_init_##suffix(void) {                                                                                                                    \
        fct_dgemm_##suffix.mpi = 0;                                                                                                                            \
        fct_dgemm_##suffix.tiled = 0;                                                                                                                          \
        fct_dgemm_##suffix.starpu = 0;                                                                                                                         \
        fct_dgemm_##suffix.name = display_name;                                                                                                                \
        fct_dgemm_##suffix.helper = description;                                                                                                               \
        fct_dgemm_##suffix.fctptr = func;                                                                                                                      \
        fct_dgemm_##suffix.next = NULL;                                                                                                                        \
                                                                                                                                                               \
        register_fct(&fct_dgemm_##suffix, ALGO_GEMM);                                                                                                          \
    }

REGISTER_DGEMM_VARIANT(omp, dgemm_omp, "omp", "Scalar omp dgemm variant");
