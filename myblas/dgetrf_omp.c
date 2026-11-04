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

int dgetrf_omp_bloc_size = -1;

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

int dgetrf_omp_for(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int K = (M < N) ? M : N;

    int b = dgetrf_omp_bloc_size <= 0 ? 1 : dgetrf_omp_bloc_size;
    int nb_row_blocks = M / b + ((M / b * b - M > 0) ? 1 : 0);
    int nb_col_blocks = N / b + ((N / b * b - M > 0) ? 1 : 0);
    int nb_diag_blocks = (nb_col_blocks < nb_row_blocks) ? nb_col_blocks : nb_row_blocks;

    for (int k = 0; k < K; k += b) {
        int blknum_diag = k / b;
        int blksize_diag_i = (k + b <= M) ? b : M - k;
        int blksize_diag_j = (k + b <= N) ? b : N - k;

        double *diag_ptr = A + lda * k + k;

        dgetrf_seq(layout, blksize_diag_i, blksize_diag_j, diag_ptr, lda);

        int N_rest = N - k;
#pragma omp parallel for
        for (int i = blksize_diag_j; i < N_rest; i += b) {
            int blknum_j = i / b + blknum_diag;
            int blksize_j = (i + b <= N_rest) ? b : N_rest - i;
            cblas_dtrsm(layout, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, blksize_diag_i, blksize_j, 1.0, diag_ptr, lda, diag_ptr + lda * i, lda);
        }

        int M_rest = M - k;
#pragma omp parallel for
        for (int i = blksize_diag_i; i < M_rest; i += b) {
            int blknum_i = i / b + blknum_diag;
            int blksize_i = (i + b <= M_rest) ? b : M_rest - i;
            cblas_dtrsm(layout, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, blksize_i, blksize_diag_j, 1.0, diag_ptr, lda, diag_ptr + i, lda);
        }

        // If there are gemms, then blksize_diag_i == blksize_diag_j
        int blksize_k = (blksize_diag_i < blksize_diag_j) ? blksize_diag_j : blksize_diag_i;
#pragma omp parallel for collapse(2)
        for (int i = blksize_k; i < M_rest; i += b) {
            for (int j = blksize_k; j < N_rest; j += b) {
                int blknum_i = i / b + blknum_diag;
                int blknum_j = j / b + blknum_diag;
                int blksize_i = (i + b <= M_rest) ? b : M_rest - i;
                int blksize_j = (j + b <= N_rest) ? b : N_rest - j;
                dgemm_seq(layout,
                          CblasNoTrans,
                          CblasNoTrans,
                          blksize_i,
                          blksize_j,
                          blksize_k,
                          -1.0,
                          diag_ptr + i,
                          lda,
                          diag_ptr + lda * j,
                          lda,
                          1.0,
                          diag_ptr + lda * j + i,
                          lda);
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_omp_tasks(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    int K = (M < N) ? M : N;

    int b = dgetrf_omp_bloc_size <= 0 ? 1 : dgetrf_omp_bloc_size;
    int nb_row_blocks = M / b + ((M / b * b - M > 0) ? 1 : 0);
    int nb_col_blocks = N / b + ((N / b * b - M > 0) ? 1 : 0);
    int nb_diag_blocks = (nb_col_blocks < nb_row_blocks) ? nb_col_blocks : nb_row_blocks;

    int task_getrf[nb_diag_blocks];
    int task_trsm[nb_row_blocks][nb_col_blocks];
    // To handle precedence, there is one extra array and all real dependencies start at one
    int task_gemm[nb_diag_blocks + 1][nb_row_blocks][nb_col_blocks];

#pragma omp parallel
#pragma omp single
    for (int k = 0; k < K; k += b) {
        int blknum_diag = k / b;
        int blksize_diag_i = (k + b <= M) ? b : M - k;
        int blksize_diag_j = (k + b <= N) ? b : N - k;

        double *diag_ptr = A + lda * k + k;

#pragma omp task depend(in : task_gemm[blknum_diag][blknum_diag][blknum_diag]) depend(out : task_getrf[blknum_diag])
        dgetrf_seq(layout, blksize_diag_i, blksize_diag_j, diag_ptr, lda);

        int N_rest = N - k;
        for (int i = blksize_diag_j; i < N_rest; i += b) {
            int blknum_j = i / b + blknum_diag;
            int blksize_j = (i + b <= N_rest) ? b : N_rest - i;
#pragma omp task depend(out : task_trsm[blknum_diag][blknum_j]) depend(in : task_getrf[blknum_diag], task_gemm[blknum_diag][blknum_diag][blknum_j])
            cblas_dtrsm(layout, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, blksize_diag_i, blksize_j, 1.0, diag_ptr, lda, diag_ptr + lda * i, lda);
        }

        int M_rest = M - k;
        for (int i = blksize_diag_i; i < M_rest; i += b) {
            int blknum_i = i / b + blknum_diag;
            int blksize_i = (i + b <= M_rest) ? b : M_rest - i;
#pragma omp task depend(out : task_trsm[blknum_i][blknum_diag]) depend(in : task_getrf[blknum_diag], task_gemm[blknum_diag][blknum_i][blknum_diag])
            cblas_dtrsm(layout, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, blksize_i, blksize_diag_j, 1.0, diag_ptr, lda, diag_ptr + i, lda);
        }

        // If there are gemms, then blksize_diag_i == blksize_diag_j
        int blksize_k = (blksize_diag_i < blksize_diag_j) ? blksize_diag_j : blksize_diag_i;
        for (int i = blksize_k; i < M_rest; i += b) {
            for (int j = blksize_k; j < N_rest; j += b) {
                int blknum_i = i / b + blknum_diag;
                int blknum_j = j / b + blknum_diag;
                int blksize_i = (i + b <= M_rest) ? b : M_rest - i;
                int blksize_j = (j + b <= N_rest) ? b : N_rest - j;
#pragma omp task depend(out : task_gemm[blknum_diag + 1][blknum_i][blknum_j])                                                                                  \
    depend(in : task_trsm[blknum_i][blknum_diag], task_trsm[blknum_diag][blknum_j], task_gemm[blknum_diag][blknum_i][blknum_j])
                dgemm_seq(layout,
                          CblasNoTrans,
                          CblasNoTrans,
                          blksize_i,
                          blksize_j,
                          blksize_k,
                          -1.0,
                          diag_ptr + i,
                          lda,
                          diag_ptr + lda * j,
                          lda,
                          1.0,
                          diag_ptr + lda * j + i,
                          lda);
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_omp(CBLAS_LAYOUT layout, int M, int N, double *A, int lda) {
    if (layout == CblasRowMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    return dgetrf_omp_tasks(layout, M, N, A, lda);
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

static void dgetrf_omp_bloc_init_config(void) __attribute__((constructor));

static void dgetrf_omp_bloc_init_config(void) { dgetrf_omp_bloc_size = myblas_getenv_value_int("DGETRF_OMP_BLOCKSIZE", 64); }

REGISTER_DGETRF_VARIANT(omp, dgetrf_omp, "omp", "Best version utilising openmp")
REGISTER_DGETRF_VARIANT(omp_rec, dgetrf_omp_rec, "omp-rec", "Recursive version using dgemm_omp")
REGISTER_DGETRF_VARIANT(omp_tasks, dgetrf_omp_tasks, "omp-tasks", "Blocked version using omp tasks")
REGISTER_DGETRF_VARIANT(omp_for, dgetrf_omp_for, "omp-for", "Blocked version using omp parallel for")
