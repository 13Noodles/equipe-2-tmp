#ifndef _utils_h_
#define _utils_h_

#include <stdio.h>

void affiche(const int m, const int n, const double *a, const int lda, FILE *flux) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            fprintf(flux, "%2.2f ", a[j * lda + i]);
        }
        fprintf(flux, "\n");
    }
}

#endif
