"""FT-JMP matrix-free solver: axis-contraction Helmert transforms, no Kronecker matrices.

The algorithm, block weights and restarted APG are identical to the dense
reference implementation. Forward and adjoint apply per-attribute bases by
axis contraction, so memory stays linear in the published table grids.
"""
import numpy as np
from itertools import combinations


def helmert(n):
    """Return the (n, n-1) orthonormal zero-sum basis, Q^T Q=I, zero column sums."""
    H = np.zeros((n, n - 1))
    for k in range(n - 1):
        H[:k + 1, k] = 1.0
        H[k + 1, k] = -(k + 1.0)
    Q, _ = np.linalg.qr(H)
    return Q


def _mat_axis(A, mat, axis):
    """Apply mat along axis: input axis length mat.shape[1], output mat.shape[0]."""
    A = np.moveaxis(A, axis, 0)
    out = mat @ A.reshape(A.shape[0], -1)
    out = out.reshape((mat.shape[0],) + A.shape[1:])
    return np.moveaxis(out, 0, axis)


class FTJMP:
    def __init__(self, cols, domain, workload):
        self.cols = cols
        self.domain = domain
        self.workload = workload
        self.Q = {a: helmert(domain[a]) for a in cols}
        self.u = {a: np.ones((domain[a], 1)) / domain[a] for a in cols}

        self.blocks = [frozenset()]
        for k in (1, 2, 3):
            for comb in combinations(cols, k):
                S = frozenset(comb)
                # A singleton-domain attribute has a zero-dimensional Helmert
                # contrast block.  Its only coordinate is the fixed-total mean,
                # so it must not enter tensor contractions or stationarity.
                if (any(S <= C for C in workload)
                        and all(domain[a] > 1 for a in S)):
                    self.blocks.append(S)

        self.block_shape = {}
        for S in self.blocks:
            ord_S = [a for a in cols if a in S]
            self.block_shape[S] = tuple(domain[a] - 1 for a in ord_S)

        self.w = {}
        for S in self.blocks:
            w = 0.0
            for C in workload:
                if S <= C:
                    w += np.prod([1.0 / domain[a] for a in C if a not in S])
            self.w[S] = w

    def _ord_C(self, C):
        return [a for a in self.cols if a in C]

    def _forward_contrib(self, C, S, xS):
        ord_C = self._ord_C(C)
        shape = tuple(self.domain[a] - 1 if a in S else 1 for a in ord_C)
        t = np.asarray(xS).reshape(shape)
        for i, a in enumerate(ord_C):
            mat = self.Q[a] if a in S else self.u[a]
            t = _mat_axis(t, mat, i)
        return t

    def _adjoint_contrib(self, C, S, muC):
        ord_C = self._ord_C(C)
        t = muC
        for i, a in enumerate(ord_C):
            mat = self.Q[a].T if a in S else self.u[a].T
            t = _mat_axis(t, mat, i)
        return t.reshape(self.block_shape[S])

    def forward(self, x):
        out = {}
        for C in self.workload:
            acc = np.zeros(tuple(self.domain[a] for a in self._ord_C(C)))
            for S in self.blocks:
                if S <= C:
                    acc += self._forward_contrib(C, S, x[S])
            out[C] = acc
        return out

    def adjoint(self, mu):
        out = {S: np.zeros(self.block_shape[S]) for S in self.blocks}
        for C in self.workload:
            for S in self.blocks:
                if S <= C:
                    out[S] += self._adjoint_contrib(C, S, mu[C])
        return out

    def solve(self, y, T, max_iter=50000, tol=1e-10, verbose=False,
              primal_stop=True, check_every=50, rel=1e-7, return_eta=False):
        """Restarted dual APG. y is the IVW table group, returns the FT-JMP table group.

        When T == 0, non-negativity and the per-table total force every cell to
        zero, so the all-zero table is returned directly without optimization.
        An empty workload is valid only for the zero-total empty release.
        When return_eta is True, the final non-negativity multipliers are
        returned as a third output for the independent certificate.
        """
        if not self.workload and T > 0.0:
            raise ValueError("a positive fixed total requires a nonempty workload")

        if T == 0.0:
            mu = {C: np.zeros_like(t) for C, t in y.items()}
            eta0 = {C: np.zeros_like(t) for C, t in y.items()}
            return (mu, 0, eta0) if return_eta else (mu, 0)

        eta = {C: np.zeros_like(y[C]) for C in self.workload}
        v = {C: z.copy() for C, z in eta.items()}
        t = 1.0
        ay = self.adjoint(y)

        def x_from_eta(point):
            ad = self.adjoint(point)
            x = {}
            for S in self.blocks:
                if S == frozenset():
                    x[S] = np.array([T])
                else:
                    x[S] = (ad[S] + ay[S]) / self.w[S]
            return x

        prev_mu = None
        for k in range(max_iter):
            x = x_from_eta(v)
            grad = self.forward(x)
            new_eta = {C: np.clip(v[C] - grad[C], 0.0, None)
                       for C in self.workload}

            dot = sum(np.sum((v[C] - new_eta[C]) * (new_eta[C] - eta[C]))
                      for C in self.workload)
            if dot > 0:
                t_new = 1.0
                v_new = new_eta
            else:
                t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
                v_new = {C: new_eta[C] + (t - 1.0) / t_new
                         * (new_eta[C] - eta[C]) for C in self.workload}

            chg = max(np.max(np.abs(new_eta[C] - eta[C])) for C in self.workload)
            eta, v, t = new_eta, v_new, t_new
            if verbose and k % 200 == 0:
                print(k, "chg=%.3e" % chg)

            if not primal_stop:
                if chg < tol:
                    break
            elif (k + 1) % check_every == 0:
                mu = self.forward(x_from_eta(eta))
                scale = max(np.max(np.abs(mu[C])) for C in self.workload) + 1.0
                feas = min(np.min(mu[C]) for C in self.workload)
                if prev_mu is not None:
                    pmove = max(np.max(np.abs(mu[C] - prev_mu[C]))
                                for C in self.workload)
                    if pmove <= rel * scale and feas >= -rel * scale:
                        break
                prev_mu = mu

        x = x_from_eta(eta)
        mu = self.forward(x)
        if return_eta:
            return mu, k + 1, eta
        return mu, k + 1
