"""Explicit (small-instance) equality model for FT-JMP.

This module is deliberately independent of the matrix-free solver. It builds the
full semantic equality system of a table group:

  * per-table non-negativity,           z^(k) >= 0
  * per-table fixed total,              1^T z^(k) = T
  * overlap consistency written with sum-marginalization operators,
      S_{k->I} z^(k) = S_{l->I} z^(l),  I = C_k cap C_l

The overlap rows are pairwise and can be linearly redundant on a transitive
region graph. ``rank`` is reported separately so the redundancy that motivates
the independent Helmert basis is visible rather than assumed away.
"""
from itertools import product

import numpy as np
import scipy.sparse as sp


class ExplicitModel:
    def __init__(self, cols, domain, workload, T):
        self.cols = list(cols)
        self.domain = dict(domain)
        # canonical clique ordering, independent of the workload's input order
        self.cliques = sorted((frozenset(C) for C in workload),
                              key=lambda C: self._key(C))
        self.T = float(T)

        self.ord_C = {C: [a for a in self.cols if a in C] for C in self.cliques}
        self.shape_C = {C: tuple(self.domain[a] for a in self.ord_C[C])
                        for C in self.cliques}
        self.size_C = {C: int(np.prod(self.shape_C[C])) for C in self.cliques}

        # contiguous slices of the concatenated vector
        self.slices, start = {}, 0
        for C in self.cliques:
            c = self.size_C[C]
            self.slices[C] = slice(start, start + c)
            start += c
        self.d = start
        self.A, self.b, self.row_kind = self._build()

    # ------------------------------------------------------------------
    def _key(self, C):
        return tuple(sorted(C))

    def _multidx_iter(self, attributes):
        return product(*(range(self.domain[a]) for a in attributes))

    def _cell_flat(self, C, values):
        """Flat offset inside a clique grid for a dict attribute->category."""
        shape = self.shape_C[C]
        idx = 0
        for axis, a in enumerate(self.ord_C[C]):
            stride = int(np.prod(shape[axis + 1:]))
            idx += values[a] * stride
        return self.slices[C].start + idx

    def _build(self):
        rows, b, kind = [], [], []

        # (a) per-table total constraints
        for C in self.cliques:
            sl = self.slices[C]
            vec = np.zeros(self.d)
            vec[sl] = 1.0
            rows.append(vec)
            b.append(self.T)
            kind.append(("total", C))

        # (b) overlap constraints via sum-marginalization
        for i in range(len(self.cliques)):
            for j in range(i + 1, len(self.cliques)):
                Ck, Cl = self.cliques[i], self.cliques[j]
                I = Ck & Cl
                if not I:
                    continue
                I_attrs = [a for a in self.cols if a in I]
                for ivals in self._multidx_iter(I_attrs):
                    fixed = dict(zip(I_attrs, ivals))
                    vec = np.zeros(self.d)
                    # +1 on every cell of Ck marginalized to this I entry
                    for full in self._multidx_iter(self.ord_C[Ck]):
                        vals = dict(zip(self.ord_C[Ck], full))
                        if all(vals[a] == fixed[a] for a in I_attrs):
                            vec[self._cell_flat(Ck, vals)] += 1.0
                    # -1 on the matching cells of Cl
                    for full in self._multidx_iter(self.ord_C[Cl]):
                        vals = dict(zip(self.ord_C[Cl], full))
                        if all(vals[a] == fixed[a] for a in I_attrs):
                            vec[self._cell_flat(Cl, vals)] -= 1.0
                    rows.append(vec)
                    b.append(0.0)
                    kind.append(("overlap", (Ck, Cl, frozenset(I_attrs))))

        A = sp.csr_matrix(np.vstack(rows))
        return A, np.asarray(b, dtype=float), kind

    # ------------------------------------------------------------------
    def flatten(self, tables):
        z = np.zeros(self.d)
        for C in self.cliques:
            z[self.slices[C]] = np.asarray(tables[C], dtype=float).reshape(-1)
        return z

    def unflatten(self, z):
        return {C: np.asarray(z[self.slices[C]]).reshape(self.shape_C[C])
                for C in self.cliques}

    def rank(self):
        return int(np.linalg.matrix_rank(self.A.toarray()))

    def primal_residuals(self, z):
        """Independent primal checks, all computed without the solver."""
        total_err = {}
        for C in self.cliques:
            table = z[self.slices[C]]
            total_err[C] = abs(float(table.sum()) - self.T)
        r = self.A @ z - self.b
        nonneg_violation = float(np.maximum(-z, 0.0).max())
        return {
            "max_total_error": max(total_err.values()),
            "total_error_by_table": total_err,
            "max_overlap_error": float(np.max(np.abs(r[len(self.cliques):]))
                                      if len(r) > len(self.cliques) else 0.0),
            "max_equality_residual": float(np.max(np.abs(r))),
            "max_nonneg_violation": nonneg_violation,
        }
