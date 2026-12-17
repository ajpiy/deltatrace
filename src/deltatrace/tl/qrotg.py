"""Two-stage dual QROT solver, CellGraph representation, and pseudotime reconnection.

References
----------
- Essid M, Solomon J. Quadratically regularized optimal transport on graphs.
  SIAM J. Sci. Comput. 40(4):A1961-A1986 (2018).
- Nocedal J, Wright SJ. Numerical Optimization, 2nd ed. Springer (2006),
  Algorithm 4.1 (Trust Region, p. 69) and Algorithm 7.2 (CG-Steihaug, p. 171).
- Qi L, Sun J. A nonsmooth version of Newton's method. Math. Program. 58:353-367 (1993).
- Boyd S, Vandenberghe L. Convex Optimization. Cambridge University Press (2004),
  Sec. 9.2 (Algorithm 9.2, Backtracking Line Search).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from types import SimpleNamespace

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
from numba import njit
from scipy.optimize import linprog

from .. import utils
from ..utils import _PKG_DIR, _resolve_graph, _suffix
from .linear_solver import _LinearSolver


# ---------------------------------------------------------------------------
# CellGraph & graph matrix extraction
# ---------------------------------------------------------------------------
def _graph_distances_key(adata, graph: str) -> str | None:
    """``obsp`` key of the distances of ``graph`` (DeltaTrace first, else scanpy ``key_added``)."""
    for uns_key in (f"neighbors_{graph}", graph):
        entry = adata.uns.get(uns_key)
        key = entry.get("distances_key") if isinstance(entry, Mapping) else None
        for cand in (key, f"{uns_key}_distances"):
            if cand is not None and cand in adata.obsp:
                return cand
    return None


def _off_lcc_mask(adata, graph=None):
    """Boolean mask (n_obs,), True for cells outside the largest connected component."""
    try:
        graph = _resolve_graph(adata, graph)
        dist_key = adata.uns[f"neighbors_{graph}"]["distances_key"]
        D = adata.obsp[dist_key].tocsr()
    except (ValueError, KeyError):
        return None

    if D.nnz and np.any(D.data == 0.0):
        D = D.copy()
        D.eliminate_zeros()
    _, labels = csg.connected_components(D, directed=False)
    if labels.size == 0:
        return None
    return labels != np.bincount(labels).argmax()


def _check_costs(D, dist_key):
    """Refuse a cost matrix with non-finite or negative entries."""
    data = D.data
    n_nonfinite = int((~np.isfinite(data)).sum())
    n_negative = int((data < 0).sum())
    if n_nonfinite or n_negative:
        raise ValueError(
            f"obsp['{dist_key}'] has {n_nonfinite} non-finite and {n_negative} negative "
            "edge cost(s); costs must be finite and >= 0."
        )


def _cost_matrix(adata, graph=None):
    """Symmetrized (n_obs, n_obs) cell-cell transport cost matrix."""
    graph = _resolve_graph(adata, graph)
    dist_key = adata.uns[f"neighbors_{graph}"]["distances_key"]
    D = adata.obsp[dist_key].tocsr()
    _check_costs(D, dist_key)
    D = (D + D.T) / 2
    if D.diagonal().any():
        D.setdiag(0)
    D.eliminate_zeros()
    return D


def _build_digraph(adata: ad.AnnData, graph: str | None = None) -> nx.DiGraph:
    """Build a bidirectional cell-cell nx.DiGraph from a stored kNN graph."""
    graph = _resolve_graph(adata, graph)
    neighbors_key = f"neighbors_{graph}"
    conn_key = adata.uns[neighbors_key]["connectivities_key"]

    A = adata.obsp[conn_key].tocsr()
    D = _cost_matrix(adata, graph)

    A = (A + A.T) / 2
    if A.diagonal().any():
        A.setdiag(0)
    A.eliminate_zeros()

    obs_names = adata.obs_names.to_numpy()
    names_str = [str(nm) for nm in obs_names]

    G = nx.from_scipy_sparse_array(D, create_using=nx.DiGraph, edge_attribute="cost")
    A_coo = A.tocoo()
    nx.set_edge_attributes(
        G,
        dict(
            zip(
                zip(A_coo.row.tolist(), A_coo.col.tolist(), strict=True),
                A_coo.data.tolist(),
                strict=True,
            )
        ),
        name="weight",
    )
    G.graph["obs_names"] = obs_names
    G.graph["name_to_idx"] = {nm: i for i, nm in enumerate(names_str)}
    G.graph["idx_to_name"] = dict(enumerate(names_str))
    return G


class CellGraph:
    """Bidirectional cell-cell graph stored as scipy/numpy arrays.

    Attributes
    ----------
    cost : scipy.sparse CSR matrix, (n_obs, n_obs)
        Symmetrized, zero-diagonal transport cost matrix.
    edge_array : ndarray of int64, (m, 2)
        Directed edges ``(u, v)`` in CSR storage order.
    cost_vec : ndarray of float64, (m,)
        Edge costs aligned with ``edge_array``.
    graph : dict
        Node name maps and endpoint metadata.
    n, m : int
        Number of cells and directed edges.
    """

    __slots__ = ("_comp_labels", "_nx_args", "cost", "cost_vec", "edge_array", "graph")

    def __init__(self, cost, edge_array, cost_vec, graph, nx_args):
        self.cost = cost
        self.edge_array = edge_array
        self.cost_vec = cost_vec
        self.graph = graph
        self._nx_args = nx_args
        self._comp_labels = None

    def __getattr__(self, name):
        hint = (
            " endpoints()['G'] is a CellGraph now, not a networkx.DiGraph: call "
            ".to_networkx() for that graph."
            if hasattr(nx.DiGraph, name)
            else ""
        )
        raise AttributeError(f"'CellGraph' object has no attribute {name!r}.{hint}")

    @property
    def graph_name(self) -> str:
        """The stored graph (``neighbors_<graph_name>``) this cell graph was built from."""
        return self._nx_args[1]

    @property
    def n(self) -> int:
        return int(self.cost.shape[0])

    @property
    def m(self) -> int:
        return int(self.edge_array.shape[0])

    def __repr__(self) -> str:
        return f"CellGraph(n={self.n}, m={self.m} directed edges)"

    def to_networkx(self) -> nx.DiGraph:
        """Rebuild the equivalent ``networkx.DiGraph`` with stored ``.graph`` metadata."""
        G = _build_digraph(*self._nx_args)
        G.graph.update(self.graph)
        return G


def _build_cell_graph(adata: ad.AnnData, graph: str | None = None) -> CellGraph:
    """Build the :class:`CellGraph` from a stored integrated graph."""
    graph = _resolve_graph(adata, graph)
    neighbors_key = f"neighbors_{graph}"
    conn_key = adata.uns[neighbors_key]["connectivities_key"]
    dist_key = adata.uns[neighbors_key]["distances_key"]

    D = _cost_matrix(adata, graph)
    if type(D) not in (sp.csr_matrix, sp.csr_array):
        D = D.tocsr()
    nnz = D.nnz
    rows = np.repeat(np.arange(D.shape[0], dtype=np.int64), np.diff(D.indptr))
    edges = np.column_stack([rows, D.indices[:nnz].astype(np.int64)])
    cost_vec = D.data[:nnz].astype(np.float64, casting="same_kind")

    obs_names = adata.obs_names.to_numpy()
    names_str = [str(nm) for nm in obs_names]
    meta = {
        "obs_names": obs_names,
        "name_to_idx": {nm: i for i, nm in enumerate(names_str)},
        "idx_to_name": dict(enumerate(names_str)),
    }
    source = SimpleNamespace(
        uns={neighbors_key: {"connectivities_key": conn_key, "distances_key": dist_key}},
        obsp={conn_key: adata.obsp[conn_key], dist_key: adata.obsp[dist_key]},
        obs_names=adata.obs_names,
    )
    return CellGraph(D, edges, cost_vec, meta, (source, graph))


# ---------------------------------------------------------------------------
# Pseudotime reconnection helpers
# ---------------------------------------------------------------------------
@njit(cache=True)
def _nearest_donors(indptr, indices, data, donors, n):
    """Multi-source Dijkstra breaking exact geodesic distance ties by smallest donor index."""
    dist = np.full(n, np.inf, dtype=np.float64)
    src = np.full(n, -1, dtype=np.int64)
    cap = max(indptr[n] + donors.shape[0] + 4, 16)
    hd = np.empty(cap, dtype=np.float64)
    hs = np.empty(cap, dtype=np.int64)
    hn = np.empty(cap, dtype=np.int64)
    sz = 0
    for i in range(donors.shape[0]):
        u = donors[i]
        dist[u] = 0.0
        src[u] = u
        c = sz
        sz += 1
        while c > 0:
            p = (c - 1) // 2
            if hs[p] <= u:
                break
            hd[c], hs[c], hn[c] = hd[p], hs[p], hn[p]
            c = p
        hd[c], hs[c], hn[c] = 0.0, u, u

    while sz > 0:
        du, su, u = hd[0], hs[0], hn[0]
        sz -= 1
        if sz > 0:
            ld, ls, ln = hd[sz], hs[sz], hn[sz]
            p = 0
            while True:
                c = 2 * p + 1
                if c >= sz:
                    break
                r = c + 1
                if r < sz and (hd[r] < hd[c] or (hd[r] == hd[c] and hs[r] < hs[c])):
                    c = r
                if ld < hd[c] or (ld == hd[c] and ls <= hs[c]):
                    break
                hd[p], hs[p], hn[p] = hd[c], hs[c], hn[c]
                p = c
            hd[p], hs[p], hn[p] = ld, ls, ln

        if du > dist[u] or (du == dist[u] and su > src[u]):
            continue

        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            nd = du + data[k]
            dv = dist[v]
            if nd < dv or (nd == dv and su < src[v]):
                dist[v] = nd
                src[v] = su
                if sz == cap:
                    new_cap = cap * 2
                    nhd = np.empty(new_cap, dtype=np.float64)
                    nhs = np.empty(new_cap, dtype=np.int64)
                    nhn = np.empty(new_cap, dtype=np.int64)
                    nhd[:sz], nhs[:sz], nhn[:sz] = hd[:sz], hs[:sz], hn[:sz]
                    hd, hs, hn, cap = nhd, nhs, nhn, new_cap
                c = sz
                sz += 1
                while c > 0:
                    p = (c - 1) // 2
                    if hd[p] < nd or (hd[p] == nd and hs[p] <= su):
                        break
                    hd[c], hs[c], hn[c] = hd[p], hs[p], hn[p]
                    c = p
                hd[c], hs[c], hn[c] = nd, su, v

    return dist, src


def _reconnect_pseudotime_array(
    adata,
    pt_arr: np.ndarray,
    in_g: np.ndarray,
    graph: str = "intr",
    reconnect_graph: str = "expr",
    *,
    off_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each off-LCC cell the pseudotime of its nearest LCC cell on ``reconnect_graph``."""
    disc_mask = _off_lcc_mask(adata, graph) if off_mask is None else off_mask

    if disc_mask is None:
        disc_col = f"disconnected_{graph}"
        fallback_col = "disconnected_intr"
        if disc_col in adata.obs.columns:
            disc_mask = adata.obs[disc_col].to_numpy(dtype=bool)
        elif fallback_col in adata.obs.columns:
            disc_mask = adata.obs[fallback_col].to_numpy(dtype=bool)
        else:
            utils.detail("No disconnected nodes: all pseudotimes already assigned.")
            return pt_arr.copy()

    targets = np.flatnonzero(disc_mask)
    if targets.size == 0:
        utils.detail("No off-LCC nodes: all pseudotimes already assigned.")
        return pt_arr.copy()

    connected_indices = np.flatnonzero(~disc_mask & in_g)
    dist_key = _graph_distances_key(adata, reconnect_graph)
    if dist_key is None:
        raise ValueError(
            f"No graph {reconnect_graph!r} to reconnect off-LCC cells through. Pass a graph "
            "from pp.integrate (e.g. reconnect_graph='expr') or a scanpy key_added."
        )
    if connected_indices.size == 0:
        raise ValueError(
            "No LCC cell of adata has a pseudotime: no donor to reconnect the "
            f"{targets.size} off-LCC cells from."
        )

    D_clust = adata.obsp[dist_key].tocsr()
    dist_sym = (D_clust + D_clust.T) / 2
    if dist_sym.diagonal().any():
        dist_sym.setdiag(0)
    dist_sym.eliminate_zeros()

    utils.detail(
        f"Reconnecting {targets.size} off-LCC cells from "
        f"{connected_indices.size} LCC donors..."
    )
    # break exact clipped-cost ties by smallest donor index to match single-target np.argmin
    d_nearest, nearest_src = _nearest_donors(
        dist_sym.indptr.astype(np.int64, copy=False),
        dist_sym.indices.astype(np.int64, copy=False),
        dist_sym.data.astype(np.float64, copy=False),
        connected_indices.astype(np.int64, copy=False),
        dist_sym.shape[0],
    )

    pt_full = pt_arr.copy()
    reach = np.isfinite(d_nearest[targets])
    reached_targets = targets[reach]
    unreached_targets = targets[~reach]
    if reached_targets.size:
        pt_full[reached_targets] = pt_full[nearest_src[reached_targets]]

    if unreached_targets.size:
        median_pt = float(np.median(pt_full[connected_indices]))
        pt_full[unreached_targets] = median_pt
        warnings.warn(
            f"{unreached_targets.size} cell(s) outside the '{graph}' graph's largest connected "
            f"component are unreachable through reconnect_graph={reconnect_graph!r} too; "
            f"they get the median pseudotime ({median_pt:.3g}) as a placeholder.",
            UserWarning,
            skip_file_prefixes=(_PKG_DIR,),
        )

    if utils.wants_detail():
        n_total = adata.n_obs
        n_assigned = int((in_g | disc_mask).sum())
        utils.detail(
            f"pseudotime reassignment: {connected_indices.size} connected, "
            f"{reached_targets.size} reassigned via geodesic"
            + (f", {unreached_targets.size} median fallback" if unreached_targets.size else "")
            + f" ({n_assigned}/{n_total} total)"
        )

    return pt_full


def _median_off_lcc_array(
    adata,
    pt_arr: np.ndarray,
    in_g: np.ndarray,
    graph: str | None = None,
    *,
    off_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Set every off-LCC cell's pseudotime to the median of the LCC cells'."""
    pt_full = pt_arr.copy()
    disc_mask = _off_lcc_mask(adata, graph) if off_mask is None else off_mask
    if disc_mask is None:
        utils.detail("No graph to locate the LCC: off-LCC pseudotimes left as solved.")
        return pt_full

    off_in_g = disc_mask & in_g
    n_off = int(off_in_g.sum())
    if n_off == 0:
        utils.detail("No off-LCC cells: every pseudotime came from the solved LCC.")
        return pt_full

    lcc_vals = pt_full[~disc_mask & in_g]
    lcc_vals = lcc_vals[np.isfinite(lcc_vals)]
    if lcc_vals.size == 0:
        utils.detail(f"No finite LCC pseudotime: {n_off} off-LCC cells left as is.")
        return pt_full

    median_pt = float(np.median(lcc_vals))
    pt_full[off_in_g] = median_pt
    utils.detail(
        f"reconnect=False: set {n_off} off-LCC cells to the LCC median "
        f"pseudotime {median_pt:.6f} (from {lcc_vals.size} LCC cells)"
    )
    return pt_full


# ---------------------------------------------------------------------------
# Numba kernels for dual QROT
# ---------------------------------------------------------------------------
@njit(cache=True)
def _armijo_step(s, dd, slope, tau):
    """Armijo backtracking step size gamma in {1, 1/2, 1/4, ...} (Boyd & Vandenberghe, 2004, Sec. 9.2)."""
    gamma = 1.0
    sigma = 1e-4
    while gamma > 1e-12:
        acc = 0.0
        for e in range(s.shape[0]):
            ds = gamma * dd[e]
            s1 = s[e] + ds
            if s[e] > 0:
                acc += -ds * ds if s1 > 0 else s[e] * (2 * ds + s[e])
            elif s1 > 0:
                acc += -s1 * s1
        # Sufficient dual increase: D(p + gamma d) - D(p) >= sigma * gamma * grad D(p)^T d
        if gamma * slope + acc / (2 * tau) >= sigma * gamma * slope:
            return gamma
        gamma /= 2
    return gamma


@njit(cache=True)
def _slack_residual(p, tail, head, c, f, tau, tol_abs):
    """Edge slacks, Kirchhoff residual of J = s_+ / tau, and rounding-aware convergence flag."""
    n, m = f.shape[0], head.shape[0]
    s = np.empty(m)
    inflow, outflow = np.zeros(n), np.zeros(n)
    w_in, w_out = np.zeros(n), np.zeros(n)
    ulp = np.finfo(np.float64).eps
    for e in range(m):
        ph, pt = p[head[e]], p[tail[e]]
        se = ph - pt - c[e]
        s[e] = se
        J = max(se, 0.0) / tau
        inflow[head[e]] += J
        outflow[tail[e]] += J
        rnd = ulp * (abs(ph) + abs(pt))
        w = rnd / tau if se > -rnd else 0.0
        w_in[head[e]] += w
        w_out[tail[e]] += w
    r = f - inflow + outflow
    bound = tol_abs + w_in + w_out
    return s, r, bool(np.all(np.abs(r) <= bound))


@njit(cache=True)
def _grounded_free(idx, lab, k):
    """Cells of idx (ascending) except the first of each piece lab, which grounds it."""
    seen = np.zeros(k, dtype=np.bool_)
    keep = np.ones(idx.shape[0], dtype=np.bool_)
    for i in range(idx.shape[0]):
        if seen[lab[idx[i]]]:
            continue
        seen[lab[idx[i]]] = True
        keep[i] = False
    return idx[keep]


@njit(cache=True)
def _tr_eval(p, tail, head, c, f, tau, scale):
    """Negative dual objective and its gradient (scaled by scale)."""
    n, m = f.shape[0], tail.shape[0]
    g = -f.copy()
    jj = 0.0
    for e in range(m):
        u, v = tail[e], head[e]
        s = p[v] - p[u] - c[e]
        if s > 0.0:
            J = s / tau
            jj += J * J
            g[v] += J
            g[u] -= J
    fp = 0.0
    for i in range(n):
        fp += f[i] * p[i]
        g[i] /= scale
    return -(fp - 0.5 * tau * jj) / scale, g


@njit(cache=True)
def _tr_hessp(tail, head, d, inv_tau_scale, n):
    """Active-Laplacian Hessian-vector product (B_a B_a^T d) / (tau * scale)."""
    out = np.zeros(n)
    for e in range(tail.shape[0]):
        u, v = tail[e], head[e]
        dv = (d[v] - d[u]) * inv_tau_scale
        out[v] += dv
        out[u] -= dv
    return out


@njit(cache=True)
def _boundary_step(z, d, delta):
    """Step tau_b >= 0 along d_j from z_j to the trust-region boundary ||z_j + tau_b d_j|| = delta (Alg. 7.2)."""
    da = np.dot(d, d)
    db = 2.0 * np.dot(z, d)
    dc = np.dot(z, z) - delta * delta
    disc = np.sqrt(max(db * db - 4.0 * da * dc, 0.0))
    aux = db + (disc if db >= 0.0 else -disc)
    tau_b = -2.0 * dc / aux if aux != 0.0 else 0.0
    return z + tau_b * d, tau_b


@njit(cache=True)
def _steihaug_cg(tail_a, head_a, g, delta, eps_k, inv_tau_scale, n, max_cg=20):
    """Algorithm 7.2 (CG-Steihaug; Nocedal & Wright, 2006, p. 171).

    Approximately minimizes the quadratic model ``m_k(s) = f_k + g_k^T s + 1/2 s^T B_k s``
    within the trust-region ball ``||s||_2 <= delta`` using iterates ``z_j``, residuals
    ``r_j``, conjugate directions ``d_j``, step lengths ``alpha_j``, and ``beta_{j+1}``.
    Returns ``(step, B_k @ step, hits_boundary)``.
    """
    z = np.zeros(n)
    r = g.copy()
    d = -r
    rr = np.dot(r, r)

    for _ in range(max_cg):
        Bd = _tr_hessp(tail_a, head_a, d, inv_tau_scale, n)
        dBd = np.dot(d, Bd)

        # Nonpositive curvature: move to trust-region boundary (r - g = B_k z gives B_k @ step)
        if dBd <= 0.0 or not np.isfinite(dBd):
            step, tau_b = _boundary_step(z, d, delta)
            return step, (r - g) + tau_b * Bd, True

        alpha = rr / dBd
        z_next = z + alpha * d

        # Step leaves trust-region ball: intersect boundary
        if np.dot(z_next, z_next) >= delta * delta:
            step, tau_b = _boundary_step(z, d, delta)
            return step, (r - g) + tau_b * Bd, True

        r_next = r + alpha * Bd
        rr_next = np.dot(r_next, r_next)
        if not np.isfinite(rr_next) or np.sqrt(rr_next) < eps_k:
            return z_next, r_next - g, False

        beta = rr_next / rr
        d = -r_next + beta * d
        z = z_next
        r = r_next
        rr = rr_next

    return z, r - g, False


@njit(cache=True)
def _trust_ncg(p, tail, head, c, f, tau, scale, eps=1e-8, gtol=1e-4, maxiter=100, max_cg=20, ftol=1e-6):
    """Algorithm 4.1 (Trust Region; Nocedal & Wright, 2006, p. 69) with Newton-CG subproblem (Alg. 7.2).

    Minimizes the scaled negative dual ``-D(p) / scale`` from shortest-path potentials using
    near-active edges ``s > -eps``, superlinear CG forcing sequence ``eps_k`` (Eq. 7.10, p. 170),
    inner CG cap ``max_cg=20``, relative predicted-gain plateau exit ``ftol=1e-6``, and
    trust-radius parameters ``delta`` (Delta_k), ``delta_hat`` (Delta_hat), ``eta``, ``rho``.
    """
    n = p.shape[0]
    delta, delta_hat, eta = 1.0, 1000.0, 0.05
    inv_tau_scale = 1.0 / (tau * scale)
    f_k, g = _tr_eval(p, tail, head, c, f, tau, scale)
    g_norm = np.sqrt(np.dot(g, g))
    k = 0
    plateau_count = 0

    while g_norm >= gtol and k < maxiter:
        if not np.isfinite(g_norm):
            break
        # Near-active edge set A_eps = {e : s_e > -eps} defining B_k = (1 / tau) L_{A_eps}
        s = p[head] - p[tail] - c
        a = s > -eps
        tail_a, head_a = tail[a], head[a]

        # Inner trust-region subproblem via CG-Steihaug (Alg. 7.2) with superlinear forcing eps_k (Eq. 7.10)
        eps_k = min(0.5, np.sqrt(g_norm)) * g_norm
        step, B_step, hits_boundary = _steihaug_cg(
            tail_a, head_a, g, delta, eps_k, inv_tau_scale, n, max_cg
        )

        step_sq = np.dot(step, step)
        if not np.isfinite(step_sq):
            break
        pred_red = -(np.dot(g, step) + 0.5 * np.dot(step, B_step))
        if pred_red <= 0.0 or not np.isfinite(pred_red):
            break

        # Early exit when predicted relative dual gain plateaus for 3 consecutive steps
        rel_gain = pred_red / (abs(f_k) + 1.0)
        if rel_gain < ftol:
            plateau_count += 1
            if plateau_count >= 3:
                break
        else:
            plateau_count = 0

        p_trial = p + step
        f_trial, g_trial = _tr_eval(p_trial, tail, head, c, f, tau, scale)
        if not np.isfinite(f_trial):
            break
        rho = (f_k - f_trial) / pred_red
        if not np.isfinite(rho):
            break

        # Trust-region radius update (with 3x expansion tier for rho > 0.9)
        if rho < 0.25:
            delta *= 0.25
        elif rho > 0.9 and hits_boundary:
            delta = min(3.0 * delta, delta_hat)
        elif rho > 0.75 and hits_boundary:
            delta = min(2.0 * delta, delta_hat)

        if rho > eta:
            p = p_trial
            f_k = f_trial
            g = g_trial
            g_norm = np.sqrt(np.dot(g, g))
        k += 1
    return p, k, bool(g_norm < gtol)


# ---------------------------------------------------------------------------
# Dual QROT driver
# ---------------------------------------------------------------------------
def _graph_pieces(tail, head, n):
    """Undirected connected-component labels over edges (tail, head)."""
    if n == 0:
        return np.empty(0, dtype=np.int32)
    _, lab = csg.connected_components(
        sp.coo_matrix((np.ones(len(tail)), (tail, head)), shape=(n, n)),
        directed=False,
    )
    return lab


def _auto_tau(tail, head, n, *, piece=None):
    """tau = 0.3 times the cells in the largest connected piece of the graph."""
    if n == 0:
        return 1.0
    lab = _graph_pieces(tail, head, n) if piece is None else piece
    return 0.3 * float(np.bincount(lab).max())


def _validate_tau(tau):
    """Validate tau as a positive float or 'auto'."""
    if isinstance(tau, str):
        if tau != "auto":
            raise ValueError(f'tau must be a positive number or "auto", got {tau!r}.')
        return tau
    try:
        arr = np.asarray(tau, dtype=float)
    except (TypeError, ValueError):
        arr = None
    if arr is None or arr.size != 1:
        raise ValueError(f'tau must be a positive number or "auto", got {tau!r}.')
    return float(arr.item())


def _check_tau(tau, tail, head, n, *, piece=None):
    """Resolve 'auto' tau via _auto_tau."""
    tau = _validate_tau(tau)
    if tau == "auto":
        tau = _auto_tau(tail, head, n, piece=piece)
        utils.detail(f"tau='auto': {tau:g} (0.3 x nodes in the largest connected piece)")
    return tau


def _active_laplacian(tail, head, a, tau, n):
    """Grounded active-edge Laplacian L_free and component metadata."""
    A = sp.coo_matrix((np.full(a.sum(), 1.0 / tau), (tail[a], head[a])), shape=(n, n))
    L = csg.laplacian((A + A.T).tocsr()).tocsr()
    k, lab = csg.connected_components(L, directed=False)
    size = np.bincount(lab)
    free = _grounded_free(np.flatnonzero(L.diagonal() > 0), lab, k)
    L_free = L[1:, 1:] if k == 1 and free.size == n - 1 and free[0] == 1 else L[free][:, free]
    return L_free, free, lab, size, k


def _shift_pieces(d, s, tail, head, lab, size, mean, tau, k):
    """Piecewise constant potential shift opening the nearest inactive cut edge."""
    cut = lab[tail] != lab[head]
    gap_in, gap_out = np.full(k, np.inf), np.full(k, np.inf)
    np.minimum.at(gap_in, lab[head[cut]], -s[cut])
    np.minimum.at(gap_out, lab[tail[cut]], -s[cut])
    move = np.where(mean > 0, gap_in, np.where(mean < 0, -gap_out, 0.0)) + tau * mean * size
    move = np.where(np.isfinite(move), move, 0.0) - np.where(
        mean != 0, np.bincount(lab, d) / size, 0.0
    )
    return move[lab]


def _midpoint_free_potentials(tail, head, c, J, p, tau, piece=None):
    """Center potentials left unconstrained by the flow at the midpoint of their optimal range."""
    n, on = len(p), J > 0
    if not on.any():
        return np.full(n, np.nan)

    t, h = np.r_[tail, head[on]], np.r_[head, tail[on]]
    s = np.r_[np.maximum(c + tau * J - (p[head] - p[tail]), 0.0), np.zeros(on.sum())]
    o = np.lexsort((s, h, t))
    o = o[np.r_[True, (np.diff(t[o]) != 0) | (np.diff(h[o]) != 0)]]
    G = sp.csr_matrix((s[o], (t[o], h[o])), shape=(n, n))

    cells = np.unique(np.r_[tail[on], head[on]])
    _, group = csg.connected_components(
        sp.coo_matrix((np.ones(on.sum()), (tail[on], head[on])), shape=(n, n)),
        directed=False,
    )
    if piece is None:
        _, piece = csg.connected_components(
            sp.coo_matrix((np.ones(len(tail)), (tail, head)), shape=(n, n)),
            directed=False,
        )
    ref = cells[np.isin(group[cells], group[cells[np.unique(piece[cells], return_index=True)[1]]])]

    up = csg.dijkstra(G, indices=ref, min_only=True)
    down = csg.dijkstra(G.T.tocsr(), indices=ref, min_only=True)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(up) & np.isfinite(down), p + (up - down) / 2, np.nan)


def _solve_qrot(
    tail,
    head,
    c,
    f,
    tau,
    gtol=1e-4,
    tr_maxiter=100,
    tol=1e-12,
    eps=1e-8,
    max_iter=3000,
    linear_solver=None,
    *,
    piece=None,
):
    """Optimal flow J and potentials p of the QROT dual."""
    if not (np.isfinite(tau) and tau > 0):
        raise ValueError(f"tau must be a positive finite number, got {tau!r}.")
    c = np.asarray(c, dtype=float)
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Edge costs must be finite and nonnegative.")
    n, m = len(f), len(tail)
    scale = np.abs(f).max()

    if piece is None:
        piece = _graph_pieces(tail, head, n)
    if scale == 0 or np.any(np.abs(np.bincount(piece, f)) > tol * scale * np.bincount(piece)):
        raise ValueError(
            "The demand (sinks minus sources) is zero or does not balance on a connected piece "
            "of the graph."
        )

    def flow(p):
        return np.maximum(p[head] - p[tail] - c, 0.0) / tau

    def residual(J):
        return f - np.bincount(head, J, minlength=n) + np.bincount(tail, J, minlength=n)

    # Continuation schedule tau_0 = 10^K * tau down to tau for small regularization
    k = max(np.ceil(np.log10(0.1 * c.max() / (tau * scale))), 0) if c.max() > 0 else 0
    taus = tau * 10.0 ** np.arange(k, -1, -1)
    tau = float(taus[0])

    # Shortest-path initialization from sources under costs c
    G = sp.csr_matrix((c, (tail, head)), shape=(n, n))
    dist = csg.dijkstra(G, indices=np.flatnonzero(f < 0), min_only=True)
    reached = np.isfinite(dist)
    p = np.where(reached, dist, dist[reached].max())

    # Stage 1: Matrix-free trust-region Newton-CG active-set discovery (Nocedal & Wright Alg. 4.1 & 7.2)
    if tr_maxiter > 0:
        p, tr_nit, tr_ok = _trust_ncg(p, tail, head, c, f, tau, float(scale), eps, gtol, tr_maxiter)
    else:
        tr_nit, tr_ok = 0, False

    # Stage 2: Semismooth Newton with adaptive SuperLU / PyAMG-PCG (Alg. 5.3) and Armijo line search
    linear_solver = _LinearSolver() if linear_solver is None else linear_solver
    steps = []
    for tau in taus:
        tau = float(tau)
        steps.append(0)
        prev_a = None
        for _ in range(max_iter):
            s, r, converged = _slack_residual(p, tail, head, c, f, tau, tol * scale)
            if converged:
                break

            # Assemble grounded active-edge Laplacian L_{A_eps} / tau when active set changes
            a = s > -eps
            if prev_a is None or not np.array_equal(a, prev_a):
                prev_a = a
                L_free, free, lab, size, k = _active_laplacian(tail, head, a, tau, n)

            # Project residual onto range(L_{A_eps}) and solve grounded Newton system
            mean = np.bincount(lab, r) / size
            mean[np.abs(mean) <= tol * scale] = 0.0
            d = np.zeros(n)
            d[free] = linear_solver.solve(L_free, (r - mean[lab])[free])

            # Shift components with nonzero net residual to open nearest cut edge
            if mean.any():
                d += _shift_pieces(d, s, tail, head, lab, size, mean, tau, k)

            # Armijo backtracking line search on exact dual objective (Boyd & Vandenberghe Sec. 9.2)
            gamma = _armijo_step(s, d[head] - d[tail], float((r * d).sum()), tau)
            p = p + gamma * d
            steps[-1] += 1
        else:
            B = sp.coo_matrix(
                (np.r_[-np.ones(m), np.ones(m)], (np.r_[tail, head], np.r_[np.arange(m), np.arange(m)])),
                shape=(n, m),
            )
            if linprog(np.zeros(m), A_eq=B, b_eq=f / scale, method="highs").status == 2:
                raise ValueError(
                    "The demand is infeasible: along the edge directions, the sources' mass cannot reach the sinks."
                )
            raise RuntimeError(
                f"QROT did not converge: Kirchhoff residual {np.abs(r).max():.2e} after {max_iter} Newton steps"
            )

    J = flow(p)
    J[J <= tol * scale + np.finfo(float).eps * (np.abs(p[head]) + np.abs(p[tail])) / tau] = 0.0
    off = np.abs(residual(J)).max()
    reached = "target" if off <= tol * scale else "rounding floor of the potentials"
    utils.detail(
        f"solver: trust region {tr_nit} steps ({'converged' if tr_ok else 'capped'}), Newton {sum(steps)} "
        f"steps over {len(steps)} tau levels (max {max(steps)} per level; {linear_solver.counts['lu']} LU, "
        f"{linear_solver.counts['amg']} AMG-CG), Kirchhoff residual {off:.1e} "
        f"({off / scale:.1e} of max|f|; target {tol:.0e}, stopped at the {reached})"
    )
    if off > 1e-6 * scale:
        warnings.warn(
            f"The flow misses the demand by {off / scale:.0e} of its size, below the solver's "
            "resolution: raise tau, or scale the costs and masses toward 1.",
            RuntimeWarning,
            skip_file_prefixes=(_PKG_DIR,),
        )
    return J, _midpoint_free_potentials(tail, head, c, J, p, tau, piece=piece)


def _normalize_costs(c, cost_range):
    """Min-max edge costs into cost_range."""
    lo, hi = cost_range
    if not (np.isfinite([lo, hi]).all() and 0 <= lo <= hi):
        raise ValueError(f"cost_range must satisfy 0 <= low <= high < inf, got {cost_range!r}.")
    span = c.max() - c.min()
    scale = (hi - lo) / (span if span != 0 else 1.0)
    c = c * scale + (lo - c.min() * scale)
    utils.detail(f"Costs normalized to [{c.min():.2e}, {c.max():.2e}]")
    return c


# ---------------------------------------------------------------------------
# Public QROT entry points
# ---------------------------------------------------------------------------
@utils.stage("solving quadratically regularized transport")
def qrotg(
    graph_result: dict,
    adata: ad.AnnData,
    tau: float | str = "auto",
    normalize_costs: bool = True,
    cost_range: tuple = (1e-6, 1.0),
    verbose: int | bool = 1,
    reconnect: bool = True,
    reconnect_graph: str = "expr",
    graph: str | None = None,
    key_added: str | None = None,
) -> None:
    """Solve quadratically regularized optimal transport and compute pseudotime.

    Computes flow `J` along graph edges satisfying the source-sink demand `f`
    constructed by :func:`deltatrace.tl.endpoints`:

        min_{J >= 0}   <c, J> + (tau / 2) ||J||^2
        s.t.           B^T J = f = b - a

    where `B` is the cell-edge incidence matrix and `c` are edge costs. The dual
    potentials `p` satisfy the slackness relation ``J = (B p - c)_+ / tau``.
    Scaled to ``[0, 1]``, the potentials define continuous cellular pseudotime.

    Parameters
    ----------
    graph_result : dict
        Flow problem dictionary from :func:`deltatrace.tl.endpoints`.
    adata : anndata.AnnData or str
        Target AnnData (or path to an ``.h5ad`` file) to write results into. Writes
        ``obs["pseudotime"]``, ``obs["pseudotime_raw"]``, and ``uns["dt_flow"]``
        (containing edge flow array `J`, edge index pairs `edges`, and `tau`).
    tau : float or "auto", default "auto"
        Quadratic regularization parameter. ``"auto"`` sets tau to 0.3 times the
        number of nodes in the graph's largest connected piece.
    normalize_costs : bool, default True
        Whether to min-max scale edge costs into `cost_range` prior to solving.
    cost_range : tuple of float, default (1e-6, 1.0)
        Target range for normalized edge costs.
    verbose : int or bool, default 1
        Verbosity level (0: silent, 1: stages, 2: detailed progress).
    reconnect : bool, default True
        Give off-LCC cells a pseudotime via nearest-LCC reconnection.

        WARNING: with ``reconnect=False`` those cells are instead set to the
        median of the LCC cells' pseudotime -- an explicit placeholder, NOT an
        inferred position. Identify them via ``endpoints``' ``disconnected_info``
        before reading anything into it.
    reconnect_graph : str, default "expr"
        Graph key used for reconnecting off-LCC cells (typically ``"expr"``).
    graph : str, optional
        Graph name the endpoints were sampled on. Auto-detected if None.
    key_added : str, optional
        Key suffix for scoping multiple runs (e.g. ``obs["pseudotime_<key_added>"]``).

    Returns
    -------
    None
        Results are written directly into `adata`.

    Examples
    --------
    >>> import deltatrace as dt
    >>> adata, adata_dist = dt.datasets.crypt()
    >>> adata = dt.pp.integrate(adata, adata_dist=adata_dist)
    >>> gr = dt.tl.endpoints(adata, ["progenitor"], ["fate_A", "fate_B"])
    >>> dt.tl.qrotg(gr, adata=adata, tau="auto")
    >>> "pseudotime" in adata.obs and "dt_flow" in adata.uns
    True
    """
    sfx = _suffix(key_added)

    G = graph_result["G"]
    c = graph_result["cost_vec"]
    f = graph_result["f"]

    if isinstance(adata, str):
        import scanpy as sc

        adata = sc.read_h5ad(adata)
    graph = _resolve_graph(adata, graph)

    if isinstance(G, CellGraph):
        node_map = None
        n = G.n
        E = G.edge_array
        m = G.m
        piece = G._comp_labels
    else:
        nodes = list(G.nodes())
        node_map = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        edges = list(G.edges())
        m = len(edges)
        piece = None
    c = np.asarray(c, dtype=float).ravel()

    assert len(c) == m, f"cost length {len(c)} != edges {m}"

    if normalize_costs and m > 0:
        c = _normalize_costs(c, cost_range)

    if node_map is None:
        us, vs = E[:, 0], E[:, 1]
    else:
        us = np.array([node_map[u] for u, _ in edges], dtype=np.int64)
        vs = np.array([node_map[v] for _, v in edges], dtype=np.int64)

    f_arr = np.asarray(f, dtype=float)
    if f_arr.shape != (n,):
        raise ValueError(
            f"qrotg: demand f must be a 1-D vector with one entry per cell ({n}), got "
            f"shape {f_arr.shape}."
        )
    if node_map is None:
        f_vec = f_arr.copy()
    else:
        f_vec = np.zeros(n, dtype=float)
        for v, i in node_map.items():
            f_vec[i] = f_arr[v]

    if piece is None:
        piece = _graph_pieces(us, vs, n)
        if isinstance(G, CellGraph):
            G._comp_labels = piece

    tau = _check_tau(tau, us, vs, n, piece=piece)
    J_opt, p = _solve_qrot(us, vs, c, f_vec, tau, piece=piece)

    utils.detail(f"QROT solved: {m} edges, tau={tau:g}")
    utils.detail(f"  Flow range: [{J_opt.min():.4e}, {J_opt.max():.4e}]")
    utils.detail(f"  Potential range: [{np.nanmin(p):.4e}, {np.nanmax(p):.4e}]")

    pmin = float(np.nanmin(p))
    rng = float(np.nanmax(p) - pmin) or 1.0
    p_norm = (p - pmin) / rng

    g_obs = G.graph.get("obs_names")
    aligned = (
        g_obs is not None
        and len(g_obs) == adata.n_obs
        and (node_map is None or nodes == list(range(n)))
        and np.array_equal(g_obs, adata.obs_names.to_numpy())
    )
    if aligned:
        pt_raw_arr = p_norm.copy()
        in_g = np.ones(adata.n_obs, dtype=bool)
        same_graph_mat = False
        if isinstance(G, CellGraph) and G.graph_name == graph and piece.size:
            d_key = adata.uns.get(f"neighbors_{graph}", {}).get("distances_key")
            same_graph_mat = d_key is not None and G._nx_args[0].obsp.get(d_key) is adata.obsp.get(d_key)
        off_mask = piece != np.bincount(piece).argmax() if same_graph_mat else None
    else:
        idx_to_name = G.graph["idx_to_name"]
        g_names = pd.Index(
            [str(idx_to_name[i]) for i in range(n)]
            if node_map is None
            else [str(idx_to_name[v]) for v in nodes]
        )
        indexer = g_names.get_indexer(adata.obs_names.astype(str))
        in_g = indexer >= 0
        pt_raw_arr = np.where(in_g, p_norm[np.maximum(indexer, 0)], np.nan)
        off_mask = None

    adata.obs[f"pseudotime_raw{sfx}"] = pt_raw_arr

    if reconnect:
        pt_full = _reconnect_pseudotime_array(
            adata,
            pt_raw_arr,
            in_g,
            graph=graph,
            reconnect_graph=reconnect_graph,
            off_mask=off_mask,
        )
    else:
        pt_full = _median_off_lcc_array(
            adata, pt_raw_arr, in_g, graph=graph, off_mask=off_mask
        )

    adata.obs[f"pseudotime{sfx}"] = pt_full
    if node_map is None:
        edges_arr = E.copy() if m else np.array([], dtype=np.int64)
    else:
        edges_arr = np.array(edges, dtype=np.int64)
    adata.uns[f"dt_flow{sfx}"] = {
        "J": J_opt,
        "edges": edges_arr,
        "tau": float(tau),
    }


@utils.stage("solving quadratically regularized transport")
def qrotg_general(
    graph,
    a,
    b,
    tau: float | str = 100,
    directed: bool = False,
    normalize_costs: bool = True,
    verbose: int | bool = 1,
) -> dict:
    """Solve quadratically regularized optimal transport on a SciPy csgraph.

    The standalone solver behind :func:`qrotg`, independent of AnnData. Minimizes:

        min_{J >= 0}   <c, J> + (tau / 2) ||J||^2
        s.t.           inflow - outflow = b - a

    Parameters
    ----------
    graph : (n, n) scipy.sparse array or matrix, or numpy.ndarray
        Edge costs in SciPy csgraph format: ``graph[i, j]`` is the cost of an edge
        from i to j. Self-loops are ignored.
    a : (n,) array_like
        Non-negative source mass vector. Must satisfy ``sum(a) == sum(b)``.
    b : (n,) array_like
        Non-negative sink mass vector. Must satisfy ``sum(a) == sum(b)``.
    tau : float or "auto", default 100
        Regularization strength. ``"auto"`` sets tau to 0.3 times the number of
        nodes in the largest connected component.
    directed : bool, default False
        Whether the input graph is directed. ``False`` treats edges as bidirectional.
    normalize_costs : bool, default True
        Scale edge costs by dividing by their maximum before solving.
    verbose : int or bool, default 1
        Verbosity level.

    Returns
    -------
    dict
        Dictionary containing:
        - ``"flow"``: (n, n) scipy.sparse.csr_array with optimal edge flows.
        - ``"potential"``: (n,) optimal dual potentials.
        - ``"pseudotime"``: (n,) potentials shifted to 0 and normalized to [0, 1].
        - ``"tau"``: the tau value used in the solve.

    Examples
    --------
    >>> import numpy as np
    >>> import scipy.sparse as sp
    >>> import deltatrace as dt
    >>> adj = sp.csr_matrix([[0, 1.0, 0], [0, 0, 1.0], [0, 0, 0]])
    >>> a = np.array([1.0, 0.0, 0.0])
    >>> b = np.array([0.0, 0.0, 1.0])
    >>> res = dt.tl.qrotg_general(adj, a, b, tau=1.0, directed=True)
    >>> res["flow"].nnz > 0
    True
    """
    G = graph if sp.issparse(graph) or np.ma.isMaskedArray(graph) else np.asarray(graph, dtype=float)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError(f"qrotg_general: graph must be square (n, n), got shape {G.shape}.")
    if not sp.issparse(G):
        G = csg.csgraph_from_masked(G) if np.ma.isMaskedArray(G) else csg.csgraph_from_dense(G)
    G = sp.coo_array(sp.csr_array(G))
    n = G.shape[0]

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != (n,) or b.shape != (n,):
        raise ValueError(
            f"qrotg_general: a and b need one entry per node ({n}), got {a.shape} and {b.shape}."
        )
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or (a < 0).any() or (b < 0).any():
        raise ValueError("qrotg_general: a and b must be finite and nonnegative.")
    if a.sum() <= 0 or not np.isclose(a.sum(), b.sum(), rtol=1e-6, atol=0):
        raise ValueError(
            f"qrotg_general: a and b must have the same positive total, got {a.sum()} and {b.sum()}."
        )
    b = b * (a.sum() / b.sum())

    keep = G.row != G.col
    tail, head, c = (
        G.row[keep].astype(np.int64),
        G.col[keep].astype(np.int64),
        G.data[keep].astype(float),
    )
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("qrotg_general: edge costs must be finite and nonnegative.")
    if not directed:
        u, v = np.minimum(tail, head), np.maximum(tail, head)
        o = np.lexsort((c, v, u))
        o = o[np.r_[True, (np.diff(u[o]) != 0) | (np.diff(v[o]) != 0)]] if o.size else o
        tail, head, c = np.r_[u[o], v[o]], np.r_[v[o], u[o]], np.r_[c[o], c[o]]
    if c.size == 0:
        raise ValueError("qrotg_general: the graph has no edges.")
    if normalize_costs and c.max() > 0:
        c = c / c.max()

    piece = _graph_pieces(tail, head, n)
    tau = _check_tau(tau, tail, head, n, piece=piece)
    J, p = _solve_qrot(tail, head, c, b - a, tau, piece=piece)
    utils.detail(f"QROT solved: {c.size} edges, tau={tau:g}")

    flow = sp.csr_array((J, (tail, head)), shape=(n, n))
    flow.eliminate_zeros()

    start = np.full(piece.max() + 1, np.inf)
    np.fmin.at(start, piece, p)
    pt = p - start[piece]
    span = np.nanmax(pt) if np.isfinite(pt).any() else 0.0
    return {
        "flow": flow,
        "potential": p,
        "pseudotime": pt / span if span > 0 else pt,
        "tau": float(tau),
    }
