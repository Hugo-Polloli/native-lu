/* Benchmark adapter only. Build against the host's public KLU headers.
   No SuiteSparse objects are linked into Native LU. */
#include <klu.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    klu_common common;
    klu_symbolic *symbolic;
    klu_numeric *numeric;
} Probe;

void probe_free(Probe *p) {
    if (!p) return;
    if (p->numeric) klu_free_numeric(&p->numeric, &p->common);
    if (p->symbolic) klu_free_symbolic(&p->symbolic, &p->common);
    free(p);
}

Probe *probe_analyze(int32_t n, int32_t *col, int32_t *row) {
    if (n <= 0 || !col || !row) return NULL;
    Probe *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    if (!klu_defaults(&p->common) ||
        !(p->symbolic = klu_analyze(n, col, row, &p->common)) ||
        p->common.status != KLU_OK) {
        probe_free(p);
        return NULL;
    }
    return p;
}

int probe_factor(Probe *p, int32_t *col, int32_t *row, double *a) {
    if (!p || !p->symbolic || !col || !row || !a) return 0;
    if (p->numeric)
        return klu_refactor(col, row, a, p->symbolic, p->numeric, &p->common)
            && p->common.status == KLU_OK;
    p->numeric = klu_factor(col, row, a, p->symbolic, &p->common);
    return p->numeric != NULL && p->common.status == KLU_OK;
}

int probe_solve(Probe *p, int32_t n, int32_t nrhs, double *b) {
    if (!p || !p->symbolic || !p->numeric || !b || nrhs <= 0 || n != p->symbolic->n)
        return 0;
    return klu_solve(p->symbolic, p->numeric, n, nrhs, b, &p->common)
        && p->common.status == KLU_OK;
}
