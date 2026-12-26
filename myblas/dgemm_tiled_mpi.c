/**
 *
 * @file dgemm_tiled_mpi.c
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

#define IDX_A(m, k) ((transA==CblasNoTrans) ? (MT*k+m):(KT*m+k))
#define IDX_B(k, n) ((transB==CblasNoTrans) ? (KT*n+k):(NT*k+n))

#define NB_ELEMS_A(mm, kk) (b * ((transA == CblasNoTrans) ? (kk) : (mm)))
#define NB_ELEMS_B(nn, kk) (b * ((transB == CblasNoTrans) ? (nn) : (kk)))

int dgemm_tiled_mpi(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N, int K, int b, double alpha, const double **A,
                    const double **B, double beta, double **C) {
#if !defined(ENABLE_MPI)
    return ALGONUM_NOT_IMPLEMENTED;
#else
    MPI_Status status;
    const double *Aptr, *Bptr;
    double wsA[b * b], wsB[b * b];
    double lbeta;

    /* Let's compute the total number of tiles with a *ceil* */
    int MT = my_iceil(M, b);
    int NT = my_iceil(N, b);
    int KT = my_iceil(K, b);

    int m, n, k, mm, nn, kk;
    int ownerA, ownerB, ownerC;

    for (m = 0; m < MT; m++) {
        mm = m == (MT - 1) ? M - m * b : b;

        for (n = 0; n < NT; n++) {
            nn = n == (NT - 1) ? N - n * b : b;
            ownerC = get_rank_of(m, n);

            if (global_options.mpirank == ownerC) {
                for (k = 0; k < KT; k++) {
                    kk = k == (KT - 1) ? K - k * b : b;
                    lbeta = (k == 0) ? beta : 1.;

                    ownerA = get_rank_of(m, k);
                    ownerB = get_rank_of(k, n);

                    if (global_options.mpirank == ownerA) {
                        Aptr = A[IDX_A(m,k)];
                    } else {
                        MPI_Recv(
                        	wsA, NB_ELEMS_A(mm,kk), MPI_DOUBLE,
                         	ownerA,
                          	MT * k + m, MPI_COMM_WORLD, &status
                        );
                        Aptr = wsA;
                    }

                    if (global_options.mpirank == ownerB) {
                        Bptr = B[IDX_B(k,n)];
                    } else {
                        MPI_Recv(
                        	wsB, NB_ELEMS_B(nn,kk), MPI_DOUBLE,
	                        ownerB,
	                        KT * n + k, MPI_COMM_WORLD, &status
                        );
                        Bptr = wsB;
                    }

                    dgemm_seq(CblasColMajor, transA, transB, mm, nn, kk, alpha, Aptr, b, Bptr, b, lbeta, C[MT * n + m], b);
                }
            } else {
                for (k = 0; k < KT; k++) {
                    kk = k == (KT - 1) ? K - k * b : b;
                    lbeta = (k == 0) ? beta : 1.;

                    ownerA = get_rank_of(m, k);
                    ownerB = get_rank_of(k, n);

                    if (global_options.mpirank == ownerA) {
                        MPI_Send(
                        	A[IDX_A(m,k)], NB_ELEMS_A(mm,kk), MPI_DOUBLE,
                         	ownerC,
                          	MT * k + m, MPI_COMM_WORLD
                        );
                    }

                    if (global_options.mpirank == ownerB) {
                        MPI_Send(
                        	B[IDX_B(k,n)], NB_ELEMS_B(nn,kk), MPI_DOUBLE,
                         	ownerC,
                          	KT * n + k, MPI_COMM_WORLD
                        );
                    }
                }
            }
        }
    }
    return ALGONUM_SUCCESS;
#endif
}

int dgemm_tiled_mpi_async(CBLAS_LAYOUT layout, CBLAS_TRANSPOSE transA, CBLAS_TRANSPOSE transB, int M, int N, int K, int b, double alpha, const double **A,
                    const double **B, double beta, double **C) {
#if !defined(ENABLE_MPI)
    return ALGONUM_NOT_IMPLEMENTED;
#else
    MPI_Status status;
    const double *Aptr, *Bptr;
    double wsA[b * b], wsB[b * b];
    double lbeta;

    /* Let's compute the total number of tiles with a *ceil* */
    int MT = my_iceil(M, b);
    int NT = my_iceil(N, b);
    int KT = my_iceil(K, b);

    int m, n, k, mm, nn, kk;
    int ownerA, ownerB, ownerC;

    // mieux vaut être trop gourmand plutot que se prendre un stackoverflow..
    // or something like that
    MPI_Request send_reqs[2 * MT * NT * KT];
    int nb_send_reqs = 0;

    for (m = 0; m < MT; m++) {
        mm = m == (MT - 1) ? M - m * b : b;

        for (n = 0; n < NT; n++) {
            nn = n == (NT - 1) ? N - n * b : b;
            ownerC = get_rank_of(m, n);

            if (global_options.mpirank == ownerC) {
                for (k = 0; k < KT; k++) {
                    kk = k == (KT - 1) ? K - k * b : b;
                    lbeta = (k == 0) ? beta : 1.;
                    MPI_Request recv_reqs[2] = {MPI_REQUEST_NULL,MPI_REQUEST_NULL};

                    ownerA = get_rank_of(m, k);
                    ownerB = get_rank_of(k, n);

                    if (global_options.mpirank == ownerA) {
                        Aptr = A[IDX_A(m,k)];
                    } else {
                        MPI_Irecv(
                        	wsA, NB_ELEMS_A(mm,kk), MPI_DOUBLE,
                         	ownerA,
                          	MT * k + m, MPI_COMM_WORLD, &recv_reqs[0]
                        );
                        Aptr = wsA;
                    }

                    if (global_options.mpirank == ownerB) {
                        Bptr = B[IDX_B(k,n)];
                    } else {
                        MPI_Irecv(
                        	wsB, NB_ELEMS_B(nn,kk), MPI_DOUBLE,
	                        ownerB,
	                        KT * n + k, MPI_COMM_WORLD, &recv_reqs[1]
                        );
                        Bptr = wsB;
                    }

                    MPI_Waitall( 2, recv_reqs, MPI_STATUSES_IGNORE);
                    dgemm_seq(CblasColMajor, transA, transB, mm, nn, kk, alpha, Aptr, b, Bptr, b, lbeta, C[MT * n + m], b);
                }
            } else {
                for (k = 0; k < KT; k++) {
                    kk = k == (KT - 1) ? K - k * b : b;
                    lbeta = (k == 0) ? beta : 1.;

                    ownerA = get_rank_of(m, k);
                    ownerB = get_rank_of(k, n);

                    if (global_options.mpirank == ownerA) {
                        MPI_Isend(
                        	A[IDX_A(m,k)], NB_ELEMS_A(mm,kk), MPI_DOUBLE,
                         	ownerC,
                          	MT * k + m, MPI_COMM_WORLD,
                           	&send_reqs[nb_send_reqs++]
                        );
                    }

                    if (global_options.mpirank == ownerB) {
                        MPI_Isend(
                        	B[IDX_B(k,n)], NB_ELEMS_B(nn,kk), MPI_DOUBLE,
                         	ownerC,
                          	KT * n + k, MPI_COMM_WORLD,
                          	&send_reqs[nb_send_reqs++]
                        );
                    }
                }
            }
        }
    }

    MPI_Waitall(nb_send_reqs, send_reqs, MPI_STATUSES_IGNORE);

    return ALGONUM_SUCCESS;
#endif
}


#define REGISTER_DGEMM_TILED_MPI_VARIANT(suffix, func, display_name, description)                                                                              \
    static dgemm_tiled_fct_t valid_dgemm_tiled_mpi_##suffix __attribute__((unused)) = dgemm_tiled_mpi;                                                         \
                                                                                                                                                               \
    fct_list_t fct_dgemm_tiled_mpi_##suffix;                                                                                                                   \
    void dgemm_tiled_mpi_init_##suffix(void) __attribute__((constructor));                                                                                     \
    void dgemm_tiled_mpi_init_##suffix(void) {                                                                                                                 \
        fct_dgemm_tiled_mpi_##suffix.mpi = 1;                                                                                                                  \
        fct_dgemm_tiled_mpi_##suffix.tiled = 1;                                                                                                                \
        fct_dgemm_tiled_mpi_##suffix.starpu = 0;                                                                                                               \
        fct_dgemm_tiled_mpi_##suffix.name = display_name;                                                                                                      \
        fct_dgemm_tiled_mpi_##suffix.helper = description;                                                                                                     \
        fct_dgemm_tiled_mpi_##suffix.fctptr = func;                                                                                                            \
        fct_dgemm_tiled_mpi_##suffix.next = NULL;                                                                                                              \
                                                                                                                                                               \
        register_fct(&fct_dgemm_tiled_mpi_##suffix, ALGO_GEMM);                                                                                                \
    }

REGISTER_DGEMM_TILED_MPI_VARIANT(mpi_tiled, dgemm_tiled_mpi, "mpi-tiled", "Simple tiled MPI version of DGEMM")
REGISTER_DGEMM_TILED_MPI_VARIANT(mpi_tiled_async, dgemm_tiled_mpi_async, "mpi-tiled-async", "Simple tiled MPI version of DGEMM using async comms")
