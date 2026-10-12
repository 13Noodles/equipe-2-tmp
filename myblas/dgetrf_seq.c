/**
 *
 * @file dgetrf_seq.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Basic sequential implementation of the dgetrf.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-21
 *
 */
#include "myblas.h"
#include <assert.h>
#include <cblas.h>

static int dgetrf_bloc_block_size = -1;

int dgetrf_dgetf2(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int m, n, k;
    int K = (M > N) ? N : M;

    for (k = 0; k < K; k++) {
        for (m = k + 1; m < M; m++) {
            A[lda * k + m] = A[lda * k + m] / A[lda * k + k];
            for (n = k + 1; n < N; n++) {
                A[lda * n + m] = A[lda * n + m] - A[lda * k + m] * A[lda * n + k];
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_bloc(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int K = (M < N) ? M : N;

    int b = dgetrf_bloc_block_size <= 0 ? 1 : dgetrf_bloc_block_size;

    for (int k = 0; k < K; k += b) {
        int bk = (k + b <= K) ? b : K - k;

        double *diag_ptr = A + lda * k + k;
        double *right_ptr = diag_ptr + lda * bk;
        double *below_ptr = diag_ptr + bk;
        double *below_right_ptr = right_ptr + bk;

        dgetrf_dgetf2(layout, bk, bk, diag_ptr, lda);

        cblas_dtrsm(layout, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, bk, N - k - bk, 1.0, diag_ptr, lda, right_ptr, lda);
        cblas_dtrsm(layout, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, M - k - bk, bk, 1.0, diag_ptr, lda, below_ptr, lda);

        dgemm_seq(layout, CblasNoTrans, CblasNoTrans, M - k - bk, N - k - bk, bk, -1.0, below_ptr, lda, right_ptr, lda, 1.0, below_right_ptr, lda);
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_seq(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) { return dgetrf_bloc(layout, M, N, A, lda); }

/**
 * @brief Registers a sequential DGETRF variant.
 *
 * Generates a descriptor and a constructor that initializes and registers
 * the specified DGETRF variant.
 *
 * @param suffix       Suffix identifying the variant.
 * @param func         Function implementing the DGETRF variant.
 * @param display_name Name used to identify the variant.
 */
#define REGISTER_DGETRF_VARIANT(suffix, func, display_name)                                                                                                    \
    static dgetrf_fct_t valid_dgetrf_##suffix __attribute__((unused)) = func;                                                                                  \
                                                                                                                                                               \
    fct_list_t fct_dgetrf_##suffix;                                                                                                                            \
                                                                                                                                                               \
    static void dgetrf_init_##suffix(void) __attribute__((constructor));                                                                                       \
                                                                                                                                                               \
    static void dgetrf_init_##suffix(void) {                                                                                                                   \
        fct_dgetrf_##suffix.mpi = 0;                                                                                                                           \
        fct_dgetrf_##suffix.tiled = 0;                                                                                                                         \
        fct_dgetrf_##suffix.starpu = 0;                                                                                                                        \
        fct_dgetrf_##suffix.name = display_name;                                                                                                               \
        fct_dgetrf_##suffix.helper = "Sequential version of DGETRF";                                                                                           \
        fct_dgetrf_##suffix.fctptr = func;                                                                                                                     \
        fct_dgetrf_##suffix.next = NULL;                                                                                                                       \
                                                                                                                                                               \
        register_fct(&fct_dgetrf_##suffix, ALGO_GETRF);                                                                                                        \
    }

static void dgetrf_bloc_init_config(void) __attribute__((constructor));

static void dgetrf_bloc_init_config(void) { dgetrf_bloc_block_size = myblas_getenv_value_int("DGETRF_BLOCKSIZE", 1); }

REGISTER_DGETRF_VARIANT(seq, dgetrf_seq, "seq")
REGISTER_DGETRF_VARIANT(dgetf2, dgetrf_dgetf2, "dgetf2")
REGISTER_DGETRF_VARIANT(bloc, dgetrf_bloc, "bloc")
