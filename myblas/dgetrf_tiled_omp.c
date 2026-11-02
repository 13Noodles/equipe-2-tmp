/**
 *
 * @file dgetrf_tiled_omp.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief OpenMP tile-based implementation of the dgetrf.
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-21
 *
 */
#include "myblas.h"

int dgetrf_tiled_omp_for(CBLAS_LAYOUT layout, int M, int N, int b, double **A) {
    /* Let's compute the total number of tiles with a *ceil* */
    int MT = my_iceil(M, b);
    int NT = my_iceil(N, b);
    int KT = my_imin(MT, NT);
    int m, n, k;

    for (k = 0; k < KT; k++) {
        int mk = k == (MT - 1) ? M - k * b : b;
        int nk = k == (NT - 1) ? N - k * b : b;
        int kk = my_imin(mk, nk);

        dgetrf_seq(LAPACK_COL_MAJOR, mk, nk, A[MT * k + k], b);

#pragma omp parallel for
        for (n = k + 1; n < NT; n++) {
            int nn = n == (NT - 1) ? N - n * b : b;

            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, kk, nn, 1., A[MT * k + k], b, A[MT * n + k], b);
        }

#pragma omp parallel for
        for (m = k + 1; m < MT; m++) {
            int mm = m == (MT - 1) ? M - m * b : b;

            cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, mm, kk, 1., A[MT * k + k], b, A[MT * k + m], b);
        }

#pragma omp parallel for collapse(2)
        for (m = k + 1; m < MT; m++) {
            for (n = k + 1; n < NT; n++) {
                int mm = m == (MT - 1) ? M - m * b : b;
                int nn = n == (NT - 1) ? N - n * b : b;

                dgemm_seq(CblasColMajor, CblasNoTrans, CblasNoTrans, mm, nn, kk, -1., A[MT * k + m], b, A[MT * n + k], b, 1., A[MT * n + m], b);
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_tiled_omp_tasks(CBLAS_LAYOUT layout, int M, int N, int b, double **A) {
    /* Let's compute the total number of tiles with a *ceil* */
    int MT = my_iceil(M, b);
    int NT = my_iceil(N, b);
    int KT = my_imin(MT, NT);
    int m, n, k;

    // Arrays for openmp parallel tasks
    int getrf[KT];
    int trsm[MT][NT];
    int gemm[KT + 1][MT][NT];

#pragma omp parallel
#pragma omp single
    for (k = 0; k < KT; k++) {
        int mk = k == (MT - 1) ? M - k * b : b;
        int nk = k == (NT - 1) ? N - k * b : b;
        int kk = my_imin(mk, nk);

#pragma omp task depend(in : gemm[k][k][k]) depend(out : getrf[k]) firstprivate(k, mk, nk)
        dgetrf_seq(LAPACK_COL_MAJOR, mk, nk, A[MT * k + k], b);

        for (n = k + 1; n < NT; n++) {
            int nn = n == (NT - 1) ? N - n * b : b;

#pragma omp task depend(in : getrf[k], gemm[k][k][n]) depend(out : trsm[k][n]) firstprivate(n, k, kk, nn)
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit, kk, nn, 1., A[MT * k + k], b, A[MT * n + k], b);
        }
        for (m = k + 1; m < MT; m++) {
            int mm = m == (MT - 1) ? M - m * b : b;

#pragma omp task depend(in : getrf[k], gemm[k][m][k]) depend(out : trsm[m][k]) firstprivate(m, k, kk, mm)
            cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, mm, kk, 1., A[MT * k + k], b, A[MT * k + m], b);

            for (n = k + 1; n < NT; n++) {
                int nn = n == (NT - 1) ? N - n * b : b;

#pragma omp task depend(in : trsm[m][k], trsm[k][n]) depend(out : gemm[k + 1][m][n]) firstprivate(m, n, k, mm, nn, kk)
                dgemm_seq(CblasColMajor, CblasNoTrans, CblasNoTrans, mm, nn, kk, -1., A[MT * k + m], b, A[MT * n + k], b, 1., A[MT * n + m], b);
            }
        }
    }

    return ALGONUM_SUCCESS; /* Success */
}

int dgetrf_tiled_omp(CBLAS_LAYOUT layout, int M, int N, int b, double **A) {
    if (layout == CblasRowMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

    return dgetrf_tiled_omp_for(layout, M, N, b, A);
}

#define REGISTER_DGETRF_TILED_OMP_VARIANT(suffix, func, display_name, description)                                                                             \
    /* To make sure we use the right prototype */                                                                                                              \
    static dgetrf_tiled_fct_t valid_dgetrf_tiled_##suffix __attribute__((unused)) = dgetrf_tiled_##suffix;                                                     \
                                                                                                                                                               \
    /* Declare the variable that will store the information about this version */                                                                              \
    fct_list_t fct_dgetrf_tiled_##suffix;                                                                                                                      \
                                                                                                                                                               \
    /**                                                                                                                                                        \
     * @brief Registration function                                                                                                                            \
     */                                                                                                                                                        \
    void dgetrf_tiled_init_##suffix(void) __attribute__((constructor));                                                                                        \
    void dgetrf_tiled_init_##suffix(void) {                                                                                                                    \
        fct_dgetrf_tiled_##suffix.mpi = 0;                                                                                                                     \
        fct_dgetrf_tiled_##suffix.tiled = 1;                                                                                                                   \
        fct_dgetrf_tiled_##suffix.starpu = 0;                                                                                                                  \
        fct_dgetrf_tiled_##suffix.name = display_name;                                                                                                         \
        fct_dgetrf_tiled_##suffix.helper = description;                                                                                                        \
        fct_dgetrf_tiled_##suffix.fctptr = dgetrf_tiled_##suffix;                                                                                              \
        fct_dgetrf_tiled_##suffix.next = NULL;                                                                                                                 \
                                                                                                                                                               \
        register_fct(&fct_dgetrf_tiled_##suffix, ALGO_GETRF);                                                                                                  \
    }

REGISTER_DGETRF_TILED_OMP_VARIANT(omp, dgetrf_tiled_omp, "omp-t", "A parallel tiled implementation using omp")
REGISTER_DGETRF_TILED_OMP_VARIANT(omp_tasks, dgetrf_tiled_omp_tasks, "omp-t-tasks", "A tasks based tiled implementation")
REGISTER_DGETRF_TILED_OMP_VARIANT(omp_for, dgetrf_tiled_omp_for, "omp-t-for", "A parallel for based tiled implementation")
