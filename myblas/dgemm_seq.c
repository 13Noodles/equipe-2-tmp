/**
 *
 * @file dgemm_seq.c
 *
 * @copyright 2019-2021 Bordeaux INP, CNRS (LaBRI UMR 5800), Inria,
 *                      Univ. Bordeaux. All rights reserved.
 *
 * @brief Sequential version of the Matrix-Matrix multiply operation
 *
 * @version 0.2.0
 * @author Mathieu Faverge
 * @date 2021-09-30
 *
 */
#include "myblas.h"

// Exemple of ways to add additionnal parameters to your kernel
// See the registration function to change its value
static int dgemm_seq_block_M = -1;
static int dgemm_seq_block_N = -1;
static int dgemm_seq_block_K = -1;

typedef int dgemm_func_t(CBLAS_LAYOUT, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, const int, const int, const int, const double, const double *, const int,
                         const double *, const int, const double, double *, const int);

#define MIN(a, b) ((a < b) ? a : b)

#define DGEMM_IJK(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        for (m = 0; m < M; m++) {                                                                                                                              \
            for (n = 0; n < N; n++) {                                                                                                                          \
                if (beta != 1.) {                                                                                                                              \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
                for (k = 0; k < K; k++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_IKJ(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        for (m = 0; m < M; m++) {                                                                                                                              \
            for (n = 0; n < N; n++) {                                                                                                                          \
                if (beta != 1.) {                                                                                                                              \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
            }                                                                                                                                                  \
            for (k = 0; k < K; k++) {                                                                                                                          \
                for (n = 0; n < N; n++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_KIJ(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        if (beta != 1.) {                                                                                                                                      \
            for (m = 0; m < M; m++) {                                                                                                                          \
                for (n = 0; n < N; n++) {                                                                                                                      \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
        for (k = 0; k < K; k++) {                                                                                                                              \
            for (m = 0; m < M; m++) {                                                                                                                          \
                for (n = 0; n < N; n++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_KJI(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        if (beta != 1.) {                                                                                                                                      \
            for (m = 0; m < M; m++) {                                                                                                                          \
                for (n = 0; n < N; n++) {                                                                                                                      \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
        for (k = 0; k < K; k++) {                                                                                                                              \
            for (n = 0; n < N; n++) {                                                                                                                          \
                for (m = 0; m < M; m++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_JIK(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        for (n = 0; n < N; n++) {                                                                                                                              \
            for (m = 0; m < M; m++) {                                                                                                                          \
                if (beta != 1.) {                                                                                                                              \
                    C[ldc * n + m] = beta * C[ldc * n + m];                                                                                                    \
                }                                                                                                                                              \
                for (k = 0; k < K; k++) {                                                                                                                      \
                    C[ldc * n + m] += alpha * A[lda * (DIMA1) + (DIMA2)] * B[ldb * (DIMB1) + (DIMB2)];                                                         \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

#define DGEMM_JKI(DIMA1, DIMA2, DIMB1, DIMB2)                                                                                                                  \
    {                                                                                                                                                          \
        for (n = 0; n < N; n++) {                                                                                                                              \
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

#define GENERATE_DGEMM_VARIANT(name, dgemm_macro)                                                                                                              \
    int dgemm_seq_##name(CBLAS_LAYOUT layout,                                                                                                                  \
                         CBLAS_TRANSPOSE transA,                                                                                                               \
                         CBLAS_TRANSPOSE transB,                                                                                                               \
                         const int M,                                                                                                                          \
                         const int N,                                                                                                                          \
                         const int K,                                                                                                                          \
                         const double alpha,                                                                                                                   \
                         const double *A,                                                                                                                      \
                         const int lda,                                                                                                                        \
                         const double *B,                                                                                                                      \
                         const int ldb,                                                                                                                        \
                         const double beta,                                                                                                                    \
                         double *C,                                                                                                                            \
                         const int ldc) {                                                                                                                      \
        int m, n, k;                                                                                                                                           \
                                                                                                                                                               \
        if (transA == CblasNoTrans) {                                                                                                                          \
            if (transB == CblasNoTrans) {                                                                                                                      \
                dgemm_macro(k, m, n, k)                                                                                                                        \
            } else {                                                                                                                                           \
                dgemm_macro(k, m, k, n)                                                                                                                        \
            }                                                                                                                                                  \
        } else {                                                                                                                                               \
            if (transB == CblasNoTrans) {                                                                                                                      \
                dgemm_macro(m, k, n, k)                                                                                                                        \
            } else {                                                                                                                                           \
                dgemm_macro(m, k, k, n)                                                                                                                        \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
                                                                                                                                                               \
        return ALGONUM_SUCCESS;                                                                                                                                \
    }

GENERATE_DGEMM_VARIANT(ijk, DGEMM_IJK)
GENERATE_DGEMM_VARIANT(ikj, DGEMM_IKJ)
GENERATE_DGEMM_VARIANT(kij, DGEMM_KIJ)
GENERATE_DGEMM_VARIANT(kji, DGEMM_KJI)
GENERATE_DGEMM_VARIANT(jik, DGEMM_JIK)
GENERATE_DGEMM_VARIANT(jki, DGEMM_JKI)

// The functions are called instead of the macros because some weird shit seems happends with the optimimzations and loop reordering
// The same thing happens if the specialized functions (defined with GENERATE_DGEMM_VARIANT) are inlined
int dgemm_no_vect(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                  const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    int m, n, k;

    if (transA == CblasNoTrans) {
        if (transB == CblasNoTrans) {
            dgemm_seq_jki(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            // DGEMM_JKI(k, m, n, k)
        } else {
            dgemm_seq_jki(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            // DGEMM_JKI(k, m, k, n)
        }
    } else {
        if (transB == CblasNoTrans) {
            dgemm_seq_kji(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            // DGEMM_KJI(m, k, n, k)
        } else {
            dgemm_seq_kji(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            // DGEMM_KJI(m, k, k, n)
        }
    }

    return ALGONUM_SUCCESS;
}

#define DGEMM_TILED_LOOP(A_formula, B_formula, C_formula, dgemm_func)                                                                                          \
    {                                                                                                                                                          \
        for (int row = 0; row < M; row += M_tile_size) {                                                                                                       \
            int tile_rows = MIN(M_tile_size, M - row);                                                                                                         \
                                                                                                                                                               \
            for (int col = 0; col < N; col += N_tile_size) {                                                                                                   \
                int tile_cols = MIN(N_tile_size, N - col);                                                                                                     \
                                                                                                                                                               \
                for (int k = 0; k < K; k += K_tile_size) {                                                                                                     \
                    int tile_ks = MIN(K_tile_size, K - k);                                                                                                     \
                    double current_beta = (k == 0) ? beta : 1;                                                                                                 \
                                                                                                                                                               \
                    int ret = dgemm_func(                                                                                                                      \
                        layout, transA, transB, tile_rows, tile_cols, tile_ks, alpha, (A_formula), lda, (B_formula), ldb, current_beta, (C_formula), ldc);     \
                                                                                                                                                               \
                    if (ret != ALGONUM_SUCCESS) {                                                                                                              \
                        return ret;                                                                                                                            \
                    }                                                                                                                                          \
                }                                                                                                                                              \
            }                                                                                                                                                  \
        }                                                                                                                                                      \
    }

int dgemm_seq_tiled(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                    const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc, dgemm_func_t *dgemm_func) {
    int M_tile_size = dgemm_seq_block_M;
    int N_tile_size = dgemm_seq_block_N;
    int K_tile_size = dgemm_seq_block_K;

    if ((M < M_tile_size) || (N < N_tile_size) || (K < K_tile_size)) {
        return dgemm_func(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }

    if (transA == CblasNoTrans) {
        if (transB == CblasNoTrans) {
            DGEMM_TILED_LOOP(A + row + lda * k, B + k + ldb * col, C + row + ldc * col, dgemm_func);
        } else {
            DGEMM_TILED_LOOP(A + row + lda * k, B + col + ldb * k, C + row + ldc * col, dgemm_func);
        }
    } else {
        if (transB == CblasNoTrans) {
            DGEMM_TILED_LOOP(A + k + lda * row, B + k + ldb * col, C + row + ldc * col, dgemm_func);
        } else {
            DGEMM_TILED_LOOP(A + k + lda * row, B + col + ldb * k, C + row + ldc * col, dgemm_func);
        }
    }

    return ALGONUM_SUCCESS;
}

int dgemm_seq_tiled_no_vect(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                            const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    return dgemm_seq_tiled(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_no_vect);
}

#ifdef __AVX2__

#include <immintrin.h>

#define NB_DOUBLE sizeof(__m256d) / sizeof(double)

int dgemm_avx2(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha, const double *A,
               const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    int m, n, k;

    if (!(transA == CblasNoTrans) && !(transB == CblasNoTrans)) {
        return dgemm_no_vect(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }

    if (beta != 1.) {
        __m256d vec_beta = _mm256_set1_pd(beta);
        for (n = 0; n < N; n++) {

            for (m = 0; m + NB_DOUBLE <= M; m += NB_DOUBLE) {
                __m256d vec_C = _mm256_loadu_pd(C + ldc * n + m);
                __m256d vec_mul = _mm256_mul_pd(vec_beta, vec_C);
                _mm256_storeu_pd(C + ldc * n + m, vec_mul);
            }

            for (; m < M; m++) {
                C[ldc * n + m] *= beta;
            }
        }
    }

    __m256d vec_alpha = _mm256_set1_pd(alpha);

    if (transA == CblasNoTrans && transB == CblasNoTrans) {
        for (n = 0; n < N; n++) {
            for (m = 0; m + NB_DOUBLE <= M; m += NB_DOUBLE) {

                __m256d vec_C = _mm256_loadu_pd(C + ldc * n + m);
                for (k = 0; k < K; k++) {
                    __m256d vec_B = _mm256_set1_pd(B[ldb * n + k]);
                    __m256d vec_A = _mm256_loadu_pd(A + lda * k + m);
                    vec_C = _mm256_fmadd_pd(vec_alpha, _mm256_mul_pd(vec_A, vec_B), vec_C);
                }

                _mm256_storeu_pd(C + ldc * n + m, vec_C);
            }

            for (; m < M; m++) {
                for (k = 0; k < K; k++) {
                    C[ldc * n + m] += alpha * A[lda * k + m] * B[ldb * n + k];
                }
            }
        }
    }

    else if (transA == CblasNoTrans && !(transB == CblasNoTrans)) {
        for (n = 0; n < N; n++) {
            for (m = 0; m + NB_DOUBLE <= M; m += NB_DOUBLE) {

                __m256d vec_C = _mm256_loadu_pd(C + ldc * n + m);
                for (k = 0; k < K; k++) {
                    __m256d vec_B = _mm256_set1_pd(B[ldb * k + n]);
                    __m256d vec_A = _mm256_loadu_pd(A + lda * k + m);
                    vec_C = _mm256_fmadd_pd(vec_alpha, _mm256_mul_pd(vec_A, vec_B), vec_C);
                }

                _mm256_storeu_pd(C + ldc * n + m, vec_C);
            }

            for (; m < M; m++) {
                for (k = 0; k < K; k++) {
                    C[ldc * n + m] += alpha * A[lda * k + m] * B[ldb * k + n];
                }
            }
        }
    }

    else if (!(transA == CblasNoTrans) && transB == CblasNoTrans) {
        for (m = 0; m < M; m++) {
            for (n = 0; n < N; n++) {

                __m256d vec_result = _mm256_setzero_pd();
                for (k = 0; k + NB_DOUBLE <= K; k += NB_DOUBLE) {
                    __m256d vec_A = _mm256_loadu_pd(A + lda * m + k);
                    __m256d vec_B = _mm256_loadu_pd(B + ldb * n + k);
                    vec_result = _mm256_fmadd_pd(vec_alpha, _mm256_mul_pd(vec_A, vec_B), vec_result);
                }

                double tmp[NB_DOUBLE];
                _mm256_storeu_pd(tmp, vec_result);
                for (int i = 0; i < NB_DOUBLE; i++) {
                    C[ldc * n + m] += tmp[i];
                }

                for (; k < K; k++) {
                    C[ldc * n + m] += alpha * A[lda * m + k] * B[ldb * n + k];
                }
            }
        }
    }

    return ALGONUM_SUCCESS;
}

int dgemm_seq_tiled_avx2(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha,
                         const double *A, const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    return dgemm_seq_tiled(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_avx2);
}

#endif

int dgemm_seq(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, const int M, const int N, const int K, const double alpha, const double *A,
              const int lda, const double *B, const int ldb, const double beta, double *C, const int ldc) {
    int m, n, k;

    if (layout == CblasRowMajor) {
        return ALGONUM_NOT_IMPLEMENTED;
    }

#ifdef __AVX2__
    return dgemm_seq_tiled(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_avx2);
#else
    return dgemm_seq_tiled(layout, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, dgemm_no_vect);
#endif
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
                                                                                                                                                               \
        dgemm_seq_block_M = myblas_getenv_value_int("BLOCK_M", 32);                                                                                            \
        dgemm_seq_block_N = myblas_getenv_value_int("BLOCK_N", 32);                                                                                            \
        dgemm_seq_block_K = myblas_getenv_value_int("BLOCK_K", 32);                                                                                            \
    }

REGISTER_DGEMM_VARIANT(no_vect, dgemm_no_vect, "seq-nv", "Sequential version of DGEMM, no SIMD version")
REGISTER_DGEMM_VARIANT(seq_tiled_no_vect, dgemm_seq_tiled_no_vect, "seq-t-nv", "Sequential version of DGEMM, tiled version without SIMD")

#ifdef __AVX2__
REGISTER_DGEMM_VARIANT(avx2, dgemm_avx2, "seq-avx2", "Sequential version of DGEMM, with AVX-256")
REGISTER_DGEMM_VARIANT(seq_tiled_avx2, dgemm_seq_tiled_avx2, "seq-t-avx2", "Sequential version of DGEMM, tiled version with AVX-256")
#endif

REGISTER_DGEMM_VARIANT(seq, dgemm_seq, "seq", "Sequential version of DGEMM, default version")

/*
REGISTER_DGEMM_VARIANT(seq_ijk, dgemm_seq_ijk, "seq-ijk", "Sequential version of DGEMM, ijk")
REGISTER_DGEMM_VARIANT(seq_ikj, dgemm_seq_ikj, "seq-ikj", "Sequential version of DGEMM, ikj")
REGISTER_DGEMM_VARIANT(seq_kij, dgemm_seq_kij, "seq-kij", "Sequential version of DGEMM, kij")
REGISTER_DGEMM_VARIANT(seq_kji, dgemm_seq_kji, "seq-kji", "Sequential version of DGEMM, kji")
REGISTER_DGEMM_VARIANT(seq_jik, dgemm_seq_jik, "seq-jik", "Sequential version of DGEMM, jik")
REGISTER_DGEMM_VARIANT(seq_jki, dgemm_seq_jki, "seq-jki", "Sequential version of DGEMM, jki")
*/
