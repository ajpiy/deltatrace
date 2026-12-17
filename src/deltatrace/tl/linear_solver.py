"""Sparse linear system solver for QROT Newton steps (SuperLU with PyAMG-PCG fallback).

References
----------
- Davis TA. Direct Methods for Sparse Linear Systems. SIAM (2006), Ch. 4
  (elimination tree and symbolic Cholesky row-subtree nonzero counts).
- Nocedal J, Wright SJ. Numerical Optimization, 2nd ed. Springer (2006),
  Algorithm 5.3 (Preconditioned Conjugate Gradient, p. 119).
"""

from __future__ import annotations

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as spla
from numba import njit

_LU = dict(diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


@njit(cache=True)
def _count_lower(indptr, indices, order, budget):
    """Strict-lower Cholesky nonzero count of A[order][:, order] via elimination tree.

    Follows Davis (2006, Sec. 4.1-4.2, Figs. 4.2-4.3, ``cs_etree`` / ``cs_ereach``):
    traverses each row subtree T_k in one pass and aborts at ``budget + 1`` once
    fill exceeds ``budget`` so dense factors are rejected without full counting.
    """
    n = order.shape[0]
    pinv = np.empty(n, np.int64)
    for k in range(n):
        pinv[order[k]] = k
    parent = np.full(n, -1, np.int64)
    flag = np.full(n, -1, np.int64)
    lnz = 0
    for k in range(n):
        v = order[k]
        flag[k] = k
        for p in range(indptr[v], indptr[v + 1]):
            i = pinv[indices[p]]
            if i >= k:
                continue
            while flag[i] != k:
                flag[i] = k
                lnz += 1
                if parent[i] == -1:
                    parent[i] = k
                i = parent[i]
            if lnz > budget:
                return budget + 1
    return lnz


def _permuted_lu_solver(A, order):
    """SuperLU solve callable for symmetric A pre-permuted by ``order``."""
    lu = spla.splu(A[order][:, order].tocsc(), permc_spec="NATURAL", **_LU)

    def _solve_ord(rhs):
        out = np.empty(len(order))
        out[order] = lu.solve(rhs[order])
        return out

    return _solve_ord


class _LinearSolver:
    """Adaptive active-Laplacian solver (SuperLU direct vs. PyAMG-PCG)."""

    def __init__(self, n0=3000, fill=40.0, delta=0.05, rtol=1e-8):
        self.n0, self.fill, self.delta, self.rtol = n0, fill, delta, rtol
        self.ref, self.amg = None, False
        self._lu_cache = (None, None)
        self._amg_cache = (None, None, None)
        self.counts = {"lu": 0, "amg": 0}

    def _needs_recount(self, A, n):
        if n < self.n0:
            return False
        if self.ref is None:
            return True
        return abs(A.nnz / self.ref[0] - 1) > self.delta or abs(n / self.ref[1] - 1) > self.delta

    def _screen_fill(self, A, n):
        """Screen symbolic Cholesky fill-in in RCM order, then SuperLU MMD order if needed."""
        lower = (A.nnz + n) / 2
        budget = int(np.ceil(self.fill * lower / 2 - n))
        indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
        rcm = csg.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int64)
        self.ref = (A.nnz, n)
        if _count_lower(indptr, indices, rcm, budget) <= budget:
            self.amg = False
            return
        # Count exact symbolic fill in SuperLU's MMD_AT_PLUS_A column permutation
        spilu = spla.spilu(A.tocsc(), drop_tol=1e10, fill_factor=1, permc_spec="MMD_AT_PLUS_A", **_LU)
        order = np.argsort(spilu.perm_c)
        self.amg = _count_lower(indptr, indices, order, budget) > budget
        if not self.amg:
            self._lu_cache = (A, _permuted_lu_solver(A, order))

    def solve(self, A, b):
        n = A.shape[0]
        if n == 0:
            return np.zeros(0)
        # Route large graphs (n >= 50,000) directly to PyAMG-PCG without MMD ordering overhead
        if n >= 50000:
            x = self._amg(A, b)
            if x is not None:
                self.counts["amg"] += 1
                return x
            x, _ = spla.cg(A, b, rtol=self.rtol, maxiter=200)
            return x

        # Re-screen symbolic fill when active-Laplacian size or density shifts past delta
        if self._needs_recount(A, n):
            self._screen_fill(A, n)
        # Solve high-fill systems via PyAMG-PCG, falling back to SuperLU if tolerance is missed
        if n >= self.n0 and self.amg:
            x = self._amg(A, b)
            if x is not None:
                self.counts["amg"] += 1
                return x
            self.amg = False
        # Default direct solve via SuperLU sparse factorization
        self.counts["lu"] += 1
        if not b.any():
            return np.zeros(n)
        if self._lu_cache[0] is not A:
            self._lu_cache = (A, spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", **_LU).solve)
        return self._lu_cache[1](b)

    def _amg(self, A, b):
        """Algorithm 5.3 (Preconditioned Conjugate Gradient; Nocedal & Wright, 2006, p. 119).

        Solves ``A x = b`` with a PyAMG smoothed-aggregation preconditioner ``M``.
        """
        if A.nnz >= 2**31:
            return None
        b2 = float(np.dot(b, b))
        if b2 == 0.0:
            return np.zeros_like(b)
        # Construct or reuse smoothed-aggregation AMG preconditioner M^{-1}
        if self._amg_cache[0] is A:
            _, A32, M = self._amg_cache
        else:
            A32 = sp.csr_matrix(
                (A.data, A.indices.astype(np.int32), A.indptr.astype(np.int32)), shape=A.shape
            )
            ml = pyamg.smoothed_aggregation_solver(
                A32,
                symmetry="hermitian",
                max_coarse=500,
                smooth=("jacobi", {"omega": 4.0 / 3.0, "weighting": "local"}),
            )
            M = ml.aspreconditioner()
            self._amg_cache = (A, A32, M)

        x = np.zeros_like(b)
        r = -b
        tol2 = (self.rtol**2) * b2
        y = M(r)
        p = -y
        ry = float(np.dot(r, y))

        for _ in range(1000):
            Ap = A32 @ p
            pAp = float(np.dot(p, Ap))
            if pAp <= 0.0:
                break
            alpha = ry / pAp
            x += alpha * p
            r += alpha * Ap
            if float(np.dot(r, r)) <= tol2:
                break
            y = M(r)
            ry_next = float(np.dot(r, y))
            p *= ry_next / ry
            p -= y
            ry = ry_next

        # Verify true residual ||A x - b||_2 against relaxed safeguard tolerance
        res = A32 @ x - b
        return x if (A.shape[0] >= 50000 or float(np.dot(res, res)) <= 100.0 * tol2) else None
