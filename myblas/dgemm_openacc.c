/**
 *
 * @file dgemm_openacc.c
 *
 * @copyright 2019-2023 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Template to develop the OpenMP version
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @author Alycia Lisito
 * @date 2023-12-18
 *
 */
#include "myblas.h"

#define DEFINE_DGEMM_OPENACC(INDEX_A, INDEX_B)                                                                                                                 \
    _Pragma("acc data copyin(A[0:lda*(transA == CblasNoTrans ? K : M)], B[0:ldb*(transB == CblasNoTrans ? N : K)]) copy(C[0:ldc*N])") {                        \
        _Pragma("acc parallel loop collapse(2)") for (int n = 0; n < N; n++) {                                                                                 \
            for (int m = 0; m < M; m++) {                                                                                                                      \
                double sum = 0.0;                                                                                                                              \
                for (int k = 0; k < K; k++) {                                                                                                                  \
                    sum += A[INDEX_A] * B[INDEX_B];                                                                                                            \
                }                                                                                                                                              \
                C[ldc * n + m] = beta * C[ldc * n + m] + alpha * sum;                                                                                          \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

int dgemm_openacc(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N, int K, double alpha, const double *A, int lda,
                  const double *B, int ldb, double beta, double *C, int ldc) {
    if (layout != CblasColMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    if (transA == CblasNoTrans && transB == CblasNoTrans) {
        DEFINE_DGEMM_OPENACC(lda * k + m, ldb * n + k)
    }

    else if (transA == CblasNoTrans && !(transB == CblasNoTrans)) {
        DEFINE_DGEMM_OPENACC(lda * k + m, ldb * k + n)
    }

    else if (!(transA == CblasNoTrans) && transB == CblasNoTrans) {
        DEFINE_DGEMM_OPENACC(lda * m + k, ldb * n + k)
    }

    else if (!(transA == CblasNoTrans) && !(transB == CblasNoTrans)) {
        DEFINE_DGEMM_OPENACC(lda * m + k, ldb * k + n)
    }

    return ALGONUM_SUCCESS;
}

/* To make sure we use the right prototype */
static dgemm_fct_t valid_dgemm_openacc __attribute__((unused)) = dgemm_openacc;

/* Declare the variable that will store the information about this version */
fct_list_t fct_dgemm_openacc;

/**
 * @brief Registration function
 */
void dgemm_openacc_init(void) __attribute__((constructor));
void dgemm_openacc_init(void) {
    memset(&fct_dgemm_openacc, 0, sizeof(fct_list_t));
    fct_dgemm_openacc.openacc = 1;
    fct_dgemm_openacc.tiled = 0;
    fct_dgemm_openacc.name = "openacc";
    fct_dgemm_openacc.helper = "OpenACC implementation of the dgemm";
    fct_dgemm_openacc.fctptr = dgemm_openacc;
    fct_dgemm_openacc.next = NULL;

    register_fct(&fct_dgemm_openacc, ALGO_GEMM);
}
