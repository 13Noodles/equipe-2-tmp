/**
 *
 * @file dgetrf_omp.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief OpenMP implementation of the dgetrf.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-21
 *
 */
#include "myblas.h"
#include "utils.h"
#include <assert.h>

int dgetrf_omp_tile_size = -1;

int dgetrf_omp_rec(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int K = (M > N) ? N : M;
    int block_size = K / 2;

    if (K <= 1) {
        dgetrf_seq(layout, M, N, A, lda);
        return ALGONUM_SUCCESS;
    }

    double *right_ptr = A + lda * block_size;
    double *below_ptr = A + block_size;
    double *below_right_ptr = right_ptr + block_size;

    dgetrf_seq(layout, block_size, block_size, A, lda);
    cblas_dtrsm(layout, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, block_size, N - block_size, 1.0, A, lda, right_ptr, lda);
    cblas_dtrsm(layout, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, M - block_size, block_size, 1.0, A, lda, below_ptr, lda);
    dgemm_omp(layout, CblasNoTrans, CblasNoTrans, M - block_size, N - block_size, block_size, -1.0, below_ptr, lda, right_ptr, lda, 1.0, below_right_ptr, lda);

    dgetrf_omp_rec(layout, M - block_size, N - block_size, below_right_ptr, lda);

    return ALGONUM_SUCCESS;
}

int dgetrf_omp_tasks(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int K = (M < N) ? M : N;

    int b = dgetrf_omp_tile_size <= 0 ? 1 : dgetrf_omp_tile_size;
    int nb_row_blocks = M / b + ((M / b * b > 0) ? 1 : 0);
    int nb_col_blocks = N / b + ((N / b * b > 0) ? 1 : 0);

    int blocks[nb_row_blocks][nb_col_blocks];

#pragma omp parallel
#pragma omp single
    for (int k = 0; k < K; k += b) {
        int blki = k / b;
        int bk = (k + b <= K) ? b : K - k;

        double *diag_ptr = A + lda * k + k;
        double *right_ptr = diag_ptr + lda * bk;
        double *below_ptr = diag_ptr + bk;
        double *below_right_ptr = right_ptr + bk;

#pragma omp task depend(inout : blocks[blki][blki])
        dgetrf_seq(layout, bk, bk, diag_ptr, lda);

#pragma omp task depend(inout : blocks[blki][blki + 1]) depend(in : blocks[blki][blki])
        cblas_dtrsm(layout, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, bk, N - k - bk, 1.0, diag_ptr, lda, right_ptr, lda);
#pragma omp task depend(inout : blocks[blki + 1][blki]) depend(in : blocks[blki][blki])
        cblas_dtrsm(layout, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, M - k - bk, bk, 1.0, diag_ptr, lda, below_ptr, lda);

#pragma omp task depend(out : blocks[blki + 1][blki + 1]) depend(in : blocks[blki + 1][blki], blocks[blki][blki + 1])
        dgemm_seq(layout, CblasNoTrans, CblasNoTrans, M - k - bk, N - k - bk, bk, -1.0, below_ptr, lda, right_ptr, lda, 1.0, below_right_ptr, lda);
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_omp(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    if (layout == CblasRowMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    return dgetrf_omp_rec(layout, M, N, A, lda);
}

#define REGISTER_DGETRF_VARIANT(suffix, func, display_name, description)                                                                                       \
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
        fct_dgetrf_##suffix.helper = description;                                                                                                              \
        fct_dgetrf_##suffix.fctptr = func;                                                                                                                     \
        fct_dgetrf_##suffix.next = NULL;                                                                                                                       \
                                                                                                                                                               \
        register_fct(&fct_dgetrf_##suffix, ALGO_GETRF);                                                                                                        \
    }

static void dgetrf_omp_tile_init_config(void) __attribute__((constructor));

static void dgetrf_omp_tile_init_config(void) { dgetrf_omp_tile_size = myblas_getenv_value_int("DGETRF_OMP_TILESIZE", 1); }

REGISTER_DGETRF_VARIANT(omp, dgetrf_omp, "omp", "Best version utilising openmp")
REGISTER_DGETRF_VARIANT(omp_rec, dgetrf_omp_rec, "omp-rec", "Recursive version using dgemm_omp")
REGISTER_DGETRF_VARIANT(omp_tasks, dgetrf_omp_tasks, "omp-tasks", "Blocked version using omp tasks")
