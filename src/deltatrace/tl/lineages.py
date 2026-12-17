"""Absorbing Markov chain lineage assignment, terminality ranking, and cluster trajectory."""

from __future__ import annotations

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import bicgstab, spsolve

from .. import utils
from ..utils import _PKG_DIR, EPS, _require_flow, _suffix

FATE_FLOOR = 1e-10


def _check_terminal_cut(terminal_clusters, omega_term, n_lineages) -> None:
    """Validate mutual exclusivity and bounds of omega_term and n_lineages."""
    if n_lineages is None:
        return
    if omega_term is not None:
        raise ValueError(
            f"Pass omega_term or n_lineages, not both (got {omega_term} and {n_lineages})."
        )
    if terminal_clusters is not None:
        raise ValueError(
            "n_lineages only applies in source-only mode, but terminal_clusters="
            f"{[str(c) for c in terminal_clusters]} already names the terminals."
        )
    if (
        isinstance(n_lineages, bool)
        or not isinstance(n_lineages, (int, np.integer))
        or n_lineages < 1
    ):
        raise ValueError(f"n_lineages must be an integer >= 1, got {n_lineages!r}.")


@utils.stage("assigning lineages by absorbing chain")
def lineages(
    adata,
    source_clusters,
    terminal_clusters=None,
    *,
    cluster_key: str = "clusters",
    flow_key: str | None = None,
    pt_key: str | None = None,
    omega_term: float | None = None,
    n_lineages: int | None = None,
    edge_threshold: float = 0,
    solver: str = "auto",
    atol: float = 1e-5,
    verbose: int | bool = 1,
    key_added: str | None = None,
) -> dict:
    """Compute cellular fate probabilities using an absorbing Markov chain.

    Constructs an absorbing Markov chain from the optimal transport flow in
    ``adata.uns[flow_key]`` and solves the fundamental absorption system:

        (I - T) A = R

    where `A[i, l]` is the unconditional probability that cell `i` ends in
    terminal lineage `l`.

    Writes tradeSeq-compatible matrices into ``adata.obsm``:
    - ``"path_cellweights"``: normalized conditional fate probabilities.
    - ``"path_pseudotime"``: per-lineage pseudotime matrix.
    - ``"path_flowmass"``: unconditional flow mass `A`.
    Also writes ``adata.obs["lineage"]``, ``adata.obs["lineage_confidence"]``,
    ``adata.obs["fate_leakage"]``, and individual ``adata.obs["fate_<lineage>"]`` columns.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding the solved flow in ``uns[flow_key]`` and pseudotime in ``obs[pt_key]``.
    source_clusters : sequence of str
        Progenitor cluster label(s).
    terminal_clusters : sequence of str, optional
        Terminal cluster label(s). If None, runs source-only discovery using
        `omega_term` or `n_lineages`.
    cluster_key : str, default "clusters"
        Column in ``adata.obs`` with cluster labels.
    flow_key : str, optional
        Key in ``adata.uns`` holding the solved flow.
    pt_key : str, optional
        Key in ``adata.obs`` holding pseudotime values.
    omega_term : float, optional
        Terminality score threshold for source-only terminal discovery.
    n_lineages : int, optional
        Number of top terminal clusters to select in source-only mode.
    edge_threshold : float, default 0
        Minimum flow threshold for an edge to be included in the chain.
    solver : {"auto", "dag", "direct", "bicgstab"}, default "auto"
        Solver for ``(I - T) A = R``. ``"auto"`` uses exact reverse-topological
        substitution via Kahn's algorithm on acyclic flows (falling back to sparse
        solves only if cycles are present); ``"dag"`` requires acyclicity; ``"direct"``
        uses ``spsolve``; ``"bicgstab"`` uses iterative BiCGSTAB.
    atol : float, default 1e-5
        Absolute tolerance for iterative solves when `solver="bicgstab"`.
    verbose : int or bool, default 1
        Verbosity level.
    key_added : str, optional
        Namespace suffix for written keys.

    Returns
    -------
    dict
        Dictionary containing ``"chain"``, ``"A"``, ``"b"``, ``"F"``, and ``"names"``.
    """
    _check_terminal_cut(terminal_clusters, omega_term, n_lineages)
    sfx = _suffix(key_added)
    flow_key = flow_key or f"dt_flow{sfx}"
    pt_key = pt_key or f"pseudotime{sfx}"

    clu = adata.obs[cluster_key].astype(str).to_numpy()
    src = [str(c) for c in source_clusters]
    source_idx = np.where(np.isin(clu, src))[0]
    if source_idx.size == 0:
        raise ValueError(
            f"No source cells: none of {src} found in obs['{cluster_key}']."
        )
    if terminal_clusters is None:
        term = cluster_terminality(
            adata, cluster_key, flow_key=flow_key, edge_threshold=edge_threshold,
            source_clusters=src, _clu=clu,
        )
        if len(term) == 0:
            raise ValueError(
                "No cluster receives flow from another cluster, so there are no terminals "
                "to rank: check source_clusters and cluster_key."
            )
        if omega_term is None and n_lineages is None:
            omega, _ = suggest_omega(term["term_score"].to_numpy())
            picked = [str(c) for c in term.index[term["term_score"] >= omega]]
            raise ValueError(
                "Source-only lineages need n_lineages or omega_term; the terminality "
                f"ranking suggests {picked} (n_lineages={len(picked)}, "
                f"omega_term={omega:.3f})."
            )
        if n_lineages is not None:
            if n_lineages > len(term):
                raise ValueError(
                    f"n_lineages={n_lineages} exceeds the {len(term)} cluster(s) in the "
                    f"terminality ranking, {[str(c) for c in term.index]}."
                )
            terminal_clusters, tied = top_terminals(term, n_lineages)
            if tied:
                warnings.warn(
                    f"n_lineages={n_lineages} splits clusters {tied}, tied at term_score="
                    f"{float(term.loc[tied[0], 'term_score']):.6g}: pick an n_lineages "
                    "that keeps or drops them together.",
                    UserWarning,
                    stacklevel=3,
                )
            utils.detail(
                f"discovered terminals (top {n_lineages} by terminality): {terminal_clusters}"
            )
        else:
            terminal_clusters = [str(c) for c in term.index[term["term_score"] >= omega_term]]
            if not terminal_clusters:
                raise ValueError(
                    f"No cluster has term_score >= omega_term={omega_term} "
                    f"(max term_score = {term['term_score'].max():.3f}). Lower omega_term."
                )
            utils.detail(
                f"discovered terminals (term_score >= {omega_term}): {terminal_clusters}"
            )
    res = lineages_from_chain(
        adata, source_idx, terminal_clusters, cluster_key=cluster_key,
        flow_key=flow_key, pt_key=pt_key, edge_threshold=edge_threshold,
        suffix=sfx, solver=solver, atol=atol, _clu=clu,
    )
    adata.uns[f"path_lineages_sources{sfx}"] = list(src)
    return res


def terminality(
    adata,
    *,
    cluster_key: str = "clusters",
    source_clusters=None,
    flow_key: str | None = None,
    edge_threshold: float = 0,
    key_added: str | None = None,
    show: bool = True,
):
    """Rank clusters by net terminality based on cross-cluster flow conservation.

    Calculates ``term_score = 1 - flow_out / flow_in`` on cross-cluster flux.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding solved flow in ``uns[flow_key]``.
    cluster_key : str, default "clusters"
        Column in ``adata.obs`` with cluster labels.
    source_clusters : str or sequence of str, optional
        Progenitor cluster(s) excluded from candidate terminal rankings.
    flow_key : str, optional
        Key in ``adata.uns`` holding solved flow (defaults to ``"dt_flow"``).
    edge_threshold : float, default 0
        Minimum flow threshold for edges included in cross-cluster flux.
    key_added : str, optional
        Namespace suffix when ``flow_key`` is not provided explicitly.
    show : bool, default True
        If ``True``, prints the ranked terminality table and suggested cutoff.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by cluster name with columns ``["flow_in", "flow_out",
        "absorbed", "term_score"]``, sorted descending by ``term_score``.
    """
    flow_key = flow_key or f"dt_flow{_suffix(key_added)}"
    g = cluster_terminality(
        adata, cluster_key, flow_key=flow_key, edge_threshold=edge_threshold,
        source_clusters=source_clusters,
    )
    if show:
        omega, info = suggest_omega(g["term_score"].to_numpy())
        print("cluster terminality (term_score = 1 - flow_out/flow_in, higher = more terminal):")
        print(g[["flow_in", "flow_out", "absorbed", "term_score"]].round(4).to_string())
        above = [str(c) for c in g.index[g["term_score"] >= omega]]
        if above:
            gap = "clear gap" if info["clear"] else "no clear gap, largest"
            print(
                f"\nsuggested terminals: {above} (n_lineages={len(above)}; {gap} "
                f"{info['gap_lo']:.3f} -> {info['gap_hi']:.3f})"
            )
    return g


# ---------------------------------------------------------------------------
# DAG topological ordering and substitution
# ---------------------------------------------------------------------------
@njit(cache=True)
def _kahn_order(indptr, indices, n):
    """Upstream-to-downstream topological order via Kahn's algorithm; returns (order, is_dag)."""
    indeg = np.zeros(n, np.int64)
    for k in range(indptr[n]):
        indeg[indices[k]] += 1
    order = np.empty(n, np.int64)
    head = 0
    tail = 0
    for u in range(n):
        if indeg[u] == 0:
            order[tail] = u
            tail += 1
    while head < tail:
        u = order[head]
        head += 1
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            indeg[v] -= 1
            if indeg[v] == 0:
                order[tail] = v
                tail += 1
    return order, tail == n


@njit(cache=True)
def _dag_pull(indptr, indices, data, order, out):
    """Solve (I - W) X = R in-place on out (= R.copy()) in reverse topological order."""
    n, m = len(order), out.shape[1]
    for pos in range(n - 1, -1, -1):
        u = order[pos]
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            w = data[k]
            for j in range(m):
                out[u, j] += w * out[v, j]
    return out


@njit(cache=True)
def _dag_push(indptr, indices, data, order, out):
    """Solve (I - W.T) X = R in-place on out (= R.copy()) in forward topological order."""
    n, m = len(order), out.shape[1]
    for pos in range(n):
        u = order[pos]
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            w = data[k]
            for j in range(m):
                out[v, j] += w * out[u, j]
    return out


def _canonical_csr(W: sp.spmatrix) -> sp.csr_matrix:
    """Return W as a canonical float64 CSR matrix with explicit zeros removed."""
    W_csr = W if isinstance(W, sp.csr_matrix) else sp.csr_matrix(W)
    needs_dup = not W_csr.has_canonical_format
    needs_zero = bool(W_csr.nnz and np.any(W_csr.data == 0.0))
    if needs_dup or needs_zero or W_csr.dtype != np.float64:
        W_csr = W_csr.astype(np.float64, copy=True)
        if needs_dup:
            W_csr.sum_duplicates()
        if needs_zero:
            W_csr.eliminate_zeros()
    return W_csr


def _dag_solve(
    W: sp.spmatrix,
    rhs: np.ndarray,
    *,
    order: np.ndarray | None = None,
    transpose: bool = False,
    copy: bool = True,
) -> np.ndarray | None:
    """Solve (I - W) X = rhs (or (I - W.T) X = rhs) analytically if W is a DAG, else None."""
    n = W.shape[0]
    if order is None:
        W_csr = _canonical_csr(W)
        order, is_dag = _kahn_order(W_csr.indptr, W_csr.indices, n)
        if not is_dag:
            return None
    else:
        W_csr = W if isinstance(W, sp.csr_matrix) else sp.csr_matrix(W)
    arr = np.asarray(rhs, dtype=np.float64)
    is_1d = arr.ndim == 1
    view = arr[:, None] if is_1d else arr
    if copy or not view.flags.c_contiguous:
        out = np.ascontiguousarray(view, dtype=np.float64).copy()
    else:
        out = view
    if n > 0 and W_csr.nnz > 0 and out.shape[1] > 0:
        data = np.asarray(W_csr.data, dtype=np.float64)
        if transpose:
            _dag_push(W_csr.indptr, W_csr.indices, data, order, out)
        else:
            _dag_pull(W_csr.indptr, W_csr.indices, data, order, out)
    return out[:, 0] if is_1d else out


# ---------------------------------------------------------------------------
# Chain construction and absorption
# ---------------------------------------------------------------------------
def build_chain(adata, source_idx, flow_key="dt_flow", edge_threshold=0):
    """Turn the solved QROT flow into an absorbing Markov chain over cells."""
    fl = adata.uns[flow_key]
    J = np.asarray(fl["J"], float).ravel()
    E = np.asarray(fl["edges"], np.int64)
    n = adata.n_obs
    keep = J > edge_threshold
    u, v, j = E[keep, 0], E[keep, 1], J[keep]

    inflow = np.bincount(v, j, minlength=n)
    outflow = np.bincount(u, j, minlength=n)
    src_i = np.asarray(source_idx, np.int64)
    net_emit = np.maximum(outflow - inflow, 0.0)

    resid = net_emit.copy()
    resid[src_i] = 0.0
    src_supply = float(net_emit[src_i].sum())
    if resid.sum() > 1e-3 * max(src_supply, EPS):
        if edge_threshold > 0:
            utils.detail(
                f"Folding {resid.sum():.2e} threshold-induced residual into supply "
                f"(edge_threshold={edge_threshold:g})"
            )
        else:
            raise ValueError(
                f"The flow does not match these sources: non-source cells emit "
                f"{resid.sum():.2e} against {src_supply:.2e} from the sources. Pass the source "
                "clusters the flow was solved with."
            )
    sigma = net_emit
    theta = inflow + sigma
    delta = np.maximum(theta - outflow, 0.0)

    live = theta > EPS
    theta_safe = np.where(live, theta, 1.0)
    T = _canonical_csr(sp.csr_matrix((j / theta_safe[u], (u, v)), shape=(n, n)))
    q = np.where(live, delta / theta_safe, 0.0)

    rs = np.asarray(T.sum(1)).ravel() + q
    bad = np.abs(rs[live] - 1.0).max() if live.any() else 0.0
    assert bad < 1e-8, f"rows(T)+q != 1 (max dev {bad:.2e}): chain construction error"
    order, is_dag = _kahn_order(T.indptr, T.indices, n)
    return dict(
        T=T, q=q, theta=theta, inflow=inflow, outflow=outflow,
        supply=sigma, absorbed=delta, live=live, n=n,
        order=order if is_dag else None, _order_T=T,
    )


def absorption(
    chain,
    groups,
    *,
    solver: str = "auto",
    atol: float = 1e-5,
    order: np.ndarray | None = None,
):
    """Compute how each cell's descendants divide between the terminal groups."""
    if solver not in ("auto", "dag", "direct", "bicgstab"):
        raise ValueError(
            f"Unknown solver {solver!r}; choose from 'auto', 'dag', 'direct', or 'bicgstab'."
        )

    n, T, q = chain["n"], chain["T"], chain["q"]
    names = list(groups)
    R = np.zeros((n, len(names)), dtype=np.float64)
    for k, name in enumerate(names):
        g = np.asarray(groups[name])
        R[g, k] = q[g]

    A = None
    used_bicgstab = False

    if solver in ("auto", "dag"):
        if order is None and chain.get("_order_T") is T and chain.get("order") is not None:
            A = _dag_solve(T, R, order=chain["order"], copy=False)
        else:
            A = _dag_solve(T, R, order=order, copy=False)
        if A is None and solver == "dag":
            raise ValueError(
                "The flow graph contains a directed cycle; solver='dag' requires an acyclic flow."
            )

    if A is None:
        I_T = sp.identity(n, format="csc") - T
        try_bicgstab = (solver == "bicgstab") or (solver == "auto" and n > 50000)
        if try_bicgstab:
            A_bi = np.zeros((n, len(names)), dtype=np.float64)
            x0 = np.full(n, 1.0 / max(len(names), 1), dtype=np.float64)
            all_converged = True
            info = 0
            for k in range(len(names)):
                xk, info = bicgstab(I_T, R[:, k], x0=x0, atol=atol)
                if info == 0:
                    A_bi[:, k] = np.clip(xk, 0.0, 1.0)
                else:
                    all_converged = False
                    break
            if all_converged:
                A = A_bi
                used_bicgstab = True
            elif solver == "bicgstab":
                warnings.warn(
                    f"bicgstab did not fully converge (info={info}); falling back to direct spsolve.",
                    UserWarning,
                    skip_file_prefixes=(_PKG_DIR,),
                )
        if A is None:
            A = spsolve(I_T, R).reshape(n, len(names))

    floor = max(FATE_FLOOR, atol * 0.1) if used_bicgstab else FATE_FLOOR
    A[A < floor * A.sum(1, keepdims=True)] = 0.0
    b = A.sum(1)
    F = np.divide(A, b[:, None], out=np.full_like(A, np.nan), where=b[:, None] > EPS)
    return A, b, F


# ---------------------------------------------------------------------------
# Terminal discovery (source-only mode)
# ---------------------------------------------------------------------------
def _rank_order(term):
    """Sort terminality table deterministically by term_score desc, absorbed desc, name asc."""
    g = term.copy()
    g["_name"] = [str(i) for i in g.index]
    g = g.sort_values(["term_score", "absorbed", "_name"], ascending=[False, False, True])
    return g.drop(columns="_name")


def cluster_terminality(
    adata,
    cluster_key,
    flow_key="dt_flow",
    edge_threshold=0,
    source_clusters=None,
    *,
    _clu: np.ndarray | None = None,
):
    """Rank clusters by how much cross-cluster flow they absorb."""
    names = _flow_cluster_names(adata, cluster_key, _clu=_clu)
    F, _ = cluster_flux_matrix(
        adata, cluster_key, names, flow_key=flow_key, edge_threshold=edge_threshold, _clu=_clu
    )
    flow_in = F.sum(axis=0)
    flow_out = F.sum(axis=1)
    keep = flow_in > EPS
    if source_clusters is not None:
        src_seq = [source_clusters] if isinstance(source_clusters, str) else source_clusters
        src = {str(c) for c in src_seq}
        keep &= np.array([nm not in src for nm in names], dtype=bool)
    idx = [nm for nm, m in zip(names, keep, strict=True) if m]
    fi, fo = flow_in[keep], flow_out[keep]
    g = pd.DataFrame(
        {
            "flow_in": fi,
            "flow_out": fo,
            "absorbed": fi - fo,
            "term_score": 1.0 - fo / fi,
        },
        index=idx,
    )
    return _rank_order(g)


def suggest_omega(term_values):
    """Suggest the midpoint of the largest gap in sorted terminality scores."""
    v = np.sort(np.asarray(term_values, float))[::-1]
    if v.size == 0:
        return 0.5, dict(clear=False, gap=0.0, gap_lo=0.0, gap_hi=1.0, n_above=0)
    if v.size == 1:
        return float(v[0]) - 1e-6, dict(
            clear=True, gap=float("inf"), gap_lo=0.0, gap_hi=float(v[0]), n_above=1
        )
    gaps = v[:-1] - v[1:]
    k = int(np.argmax(gaps))
    gap, lo, hi = float(gaps[k]), float(v[k + 1]), float(v[k])
    others = np.delete(gaps, k)
    next_gap = float(others.max()) if others.size else 0.0
    return (lo + hi) / 2.0, dict(
        clear=gap >= 2.0 * max(next_gap, 1e-9),
        gap=gap, gap_lo=lo, gap_hi=hi, n_above=k + 1, next_gap=next_gap,
    )


def top_terminals(term, n_lineages):
    """Return top ``n_lineages`` terminal cluster names and any tied boundary clusters."""
    names = [str(i) for i in term.index[:n_lineages]]
    v = term["term_score"].to_numpy(float)
    tied = []
    if 0 < n_lineages < v.size and v[n_lineages - 1] == v[n_lineages]:
        tied = [str(i) for i in term.index[v == v[n_lineages]]]
    return names, tied


def terminal_cells(adata, chain, cluster_key, terminal_clusters, *, _clu: np.ndarray | None = None):
    """Collect live cells of each terminal cluster for absorption."""
    lab = adata.obs[cluster_key].astype(str).to_numpy() if _clu is None else _clu
    live = chain["live"]
    return {c: np.flatnonzero((lab == str(c)) & live) for c in terminal_clusters}


# ---------------------------------------------------------------------------
# Cluster-level trajectory
# ---------------------------------------------------------------------------
def _flow_cluster_names(adata, cluster_key, *, _clu: np.ndarray | None = None):
    """Natural-sorted cluster labels present in ``obs[cluster_key]``."""
    from natsort import natsorted

    if _clu is not None:
        labs = {str(c) for c in pd.unique(_clu)}
    else:
        labs = {str(c) for c in adata.obs[cluster_key].unique()}
    return [str(c) for c in natsorted(labs)]


def cluster_flux_matrix(
    adata,
    cluster_key,
    cluster_names,
    flow_key="dt_flow",
    edge_threshold=1e-6,
    *,
    _clu: np.ndarray | None = None,
):
    """Gross directed cross-cluster flux matrix F (K, K)."""
    names = [str(c) for c in cluster_names]
    index = {c: i for i, c in enumerate(names)}
    K = len(names)
    fl = adata.uns[flow_key]
    J = np.asarray(fl["J"], float).ravel()
    E = np.asarray(fl["edges"], np.int64)
    k = J > edge_threshold
    if K == 0 or not np.any(k):
        return np.zeros((K, K), dtype=float), index
    if _clu is not None:
        codes = pd.Categorical(_clu, categories=names).codes.astype(np.int64)
    else:
        col = adata.obs[cluster_key]
        if isinstance(col.dtype, pd.CategoricalDtype) and not col.isna().any():
            cat_map = pd.Index(names).get_indexer(col.cat.categories.astype(str))
            codes = cat_map[col.cat.codes.to_numpy()]
        else:
            codes = pd.Categorical(col.astype(str), categories=names).codes.astype(np.int64)
    cu = codes[E[k, 0]]
    cv = codes[E[k, 1]]
    valid = (cu >= 0) & (cv >= 0) & (cu != cv)
    F = (
        np.bincount(cu[valid] * K + cv[valid], weights=J[k][valid], minlength=K * K)
        .reshape(K, K)
        .astype(float, copy=False)
    )
    return F, index


def _net_from_gross(F: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Antisymmetric net flux ``NET = F - F.T`` and total transported mass ``M``."""
    NET = F - F.T
    NET[np.abs(NET) < EPS] = 0.0
    M = 0.5 * float(np.abs(NET.sum(axis=1)).sum())
    fallback = False
    if (not np.isfinite(M)) or M <= EPS:
        M = float(np.abs(NET).max()) if NET.size else 0.0
        fallback = True
    return NET, M, fallback


def _median_cluster_pt(
    adata, cluster_key, cluster_names, pt_key, *, _clu: np.ndarray | None = None
):
    """Median pseudotime per cluster (NaN if pt_key is absent)."""
    if pt_key not in adata.obs:
        return np.full(len(cluster_names), np.nan)
    lab = adata.obs[cluster_key].astype(str).to_numpy() if _clu is None else _clu
    v = adata.obs[pt_key].to_numpy(float)
    med = pd.Series(np.where(np.isfinite(v), v, np.nan)).groupby(lab).median()
    return med.reindex([str(c) for c in cluster_names]).to_numpy(float) + 0.0


def _meg(K, pairs, NET):
    """Minimum equivalent graph via DAG transitive reduction or SCC condensation."""
    G = nx.DiGraph()
    G.add_nodes_from(range(K))
    G.add_edges_from(pairs)
    if nx.is_directed_acyclic_graph(G):
        return set(nx.transitive_reduction(G).edges())

    C = nx.condensation(G)
    memb = C.graph["mapping"]
    out = []
    for a, b in nx.transitive_reduction(C).edges():
        cross = [(u, v) for u, v in pairs if memb[u] == a and memb[v] == b]
        out.append(max(cross, key=lambda e: float(NET[e])))
    for scc in nx.strongly_connected_components(G):
        if len(scc) < 2:
            continue
        sub = G.subgraph(scc)
        try:
            out += [(u, v) for u, v, *_ in nx.find_cycle(sub, orientation="original")][: len(scc)]
        except Exception:
            out += list(sub.edges())
    return set(out)


def cluster_graph(
    adata,
    cluster_key,
    flow_key="dt_flow",
    pt_key="pseudotime",
    edge_rule="meg",
    min_flux_frac=0.05,
    term_tol=0.40,
    simplify=True,
    edge_threshold=1e-6,
    enforce_acyclic=True,
    repair=True,
):
    """Abstract the cell-level flow into a directed graph over clusters."""
    clu = adata.obs[cluster_key].astype(str).to_numpy()
    names = _flow_cluster_names(adata, cluster_key, _clu=clu)
    K = len(names)
    F, _ = cluster_flux_matrix(
        adata, cluster_key, names, flow_key=flow_key, edge_threshold=edge_threshold, _clu=clu
    )
    carrier_mask = (F.sum(axis=1) > 0.0) | (F.sum(axis=0) > 0.0)
    if int(carrier_mask.sum()) < 2:
        carriers = sorted(nm for nm, m in zip(names, carrier_mask, strict=True) if m)
        raise ValueError(
            f"Only {len(carriers)} cluster(s) carry cross-cluster flux "
            f"({carriers}): cluster at a finer resolution, or lower "
            f"edge_threshold={edge_threshold:g}."
        )

    NET, M, fallback = _net_from_gross(F)
    cluster_pt = _median_cluster_pt(adata, cluster_key, names, pt_key, _clu=clu)

    pairs = [(i, j) for i in range(K) for j in range(K) if NET[i, j] > 0.0]
    if not pairs:
        raise ValueError(
            f"No net flow between any two clusters of obs['{cluster_key}']: the flow is "
            "empty or stale, so rerun tl.qrotg."
        )
    cand = sorted(
        ((i, j, float(NET[i, j])) for i, j in pairs),
        key=lambda t: (-t[2], t[0], t[1]),
    )

    if edge_rule not in ("meg", "threshold"):
        raise ValueError(f"edge_rule must be 'meg' or 'threshold', got {edge_rule!r}")

    n_leak = 0
    if term_tol is not None:
        pos = np.maximum(NET, 0.0)
        ratio = pos.sum(axis=1) / np.clip(pos.sum(axis=0), EPS, None)
        indeg = {}
        for _i, j in pairs:
            indeg[j] = indeg.get(j, 0) + 1
        keep = []
        for i, j in pairs:
            if ratio[i] < float(term_tol) and indeg.get(j, 0) >= 2:
                indeg[j] -= 1
                n_leak += 1
            else:
                keep.append((i, j))
        pairs = keep

    if not simplify:
        kept = set(pairs)
    elif edge_rule == "meg":
        kept = _meg(K, pairs, NET)
    else:
        cut = float(min_flux_frac) * M
        kept = {(i, j) for i, j in pairs if float(NET[i, j]) >= cut}
    n_pruned = len(cand) - len(kept)

    n_repair = 0
    if repair:
        parent = list(range(K))

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a, b):
            ra, rb = _find(a), _find(b)
            if ra == rb:
                return False
            parent[rb] = ra
            return True

        for i, j in kept:
            _union(i, j)
        survivors = set(pairs)
        for i, j, _w in cand:
            if (i, j) in kept or (i, j) not in survivors:
                continue
            if _union(i, j):
                kept.add((i, j))
                n_repair += 1

    n_zero_flux = int((np.abs(NET).sum(axis=1) <= 0.0).sum())

    order = sorted(kept, key=lambda ij: (-abs(float(NET[ij[0], ij[1]])), ij[0], ij[1]))
    Gd = nx.DiGraph()
    Gd.add_nodes_from(range(K))
    if enforce_acyclic:
        final, n_flipped, n_unresolved = [], 0, 0
        for src, dst in order:
            if not nx.has_path(Gd, dst, src):
                Gd.add_edge(src, dst)
                final.append((src, dst, False))
            elif not nx.has_path(Gd, src, dst):
                Gd.add_edge(dst, src)
                final.append((dst, src, True))
                n_flipped += 1
            else:
                Gd.add_edge(src, dst)
                final.append((src, dst, False))
                n_unresolved += 1
    else:
        final = [(src, dst, False) for src, dst in order]
        Gd.add_edges_from(order)
        n_flipped = n_unresolved = 0
    n_components = nx.number_weakly_connected_components(Gd)

    n_inverted = -1
    if np.isfinite(cluster_pt).all():
        n_inverted = int(sum(1 for i, j in kept if cluster_pt[i] > cluster_pt[j]))

    rows = [
        dict(
            src=names[a],
            dst=names[b],
            i=a,
            j=b,
            weight=abs(float(NET[a, b])),
            frac=abs(float(NET[a, b])) / max(M, EPS),
            flipped=bool(fl),
        )
        for a, b, fl in final
    ]
    edges = pd.DataFrame(rows, columns=["src", "dst", "i", "j", "weight", "frac", "flipped"])

    pos = np.maximum(NET, 0.0)
    out_flux = pos.sum(axis=1)
    in_flux = pos.sum(axis=0)
    return dict(
        names=names,
        cluster_key=str(cluster_key),
        pt_key=str(pt_key),
        edge_threshold=float(edge_threshold),
        net_flux=NET,
        edges=edges,
        throughput=np.maximum(in_flux, out_flux),
        in_flux=in_flux,
        out_flux=out_flux,
        cluster_pt=cluster_pt,
        M=float(M),
        edge_rule=str(edge_rule) if simplify else "none",
        min_flux_frac=float(min_flux_frac),
        simplify=bool(simplify),
        enforce_acyclic=bool(enforce_acyclic),
        n_cycle_flips=int(n_flipped),
        n_cycle_unresolved=int(n_unresolved),
        n_median_inverted=int(n_inverted),
        n_candidate_pairs=len(cand),
        n_pruned_by_threshold=int(n_pruned),
        n_leak_pruned=int(n_leak),
        n_repair_edges_added=int(n_repair),
        n_zero_flux_clusters=int(n_zero_flux),
        n_components=int(n_components),
        M_fallback=bool(fallback),
    )


def lineages_from_chain(
    adata,
    source_idx,
    terminal_clusters,
    cluster_key,
    flow_key="dt_flow",
    pt_key="pseudotime",
    edge_threshold=0,
    suffix="",
    solver="auto",
    atol=1e-5,
    *,
    _clu: np.ndarray | None = None,
):
    """Solve absorption on the cell chain and write fate columns/matrices into ``adata``."""
    chain = build_chain(adata, source_idx, flow_key=flow_key, edge_threshold=edge_threshold)
    groups = terminal_cells(adata, chain, cluster_key, terminal_clusters, _clu=_clu)
    groups = {str(k): v for k, v in groups.items() if len(v)}
    if not groups:
        raise ValueError(
            "dt_chain: no terminal cells found for "
            f"{terminal_clusters} in obs['{cluster_key}']"
        )
    names = list(groups)
    if "leakage" in names:
        raise ValueError(
            "a terminal cluster named 'leakage' would collide with obs['fate_leakage']; "
            "rename the cluster."
        )
    A, b, F = absorption(chain, groups, solver=solver, atol=atol)
    W = np.nan_to_num(F, nan=0.0)

    pt = adata.obs[pt_key].to_numpy(float)
    on_path = W.sum(1) > EPS
    adata.obsm[f"path_cellweights{suffix}"] = W
    adata.obsm[f"path_flowmass{suffix}"] = np.nan_to_num(A, nan=0.0)
    adata.obsm[f"path_pseudotime{suffix}"] = np.tile(pt[:, None], (1, W.shape[1]))
    adata.uns[f"path_lineages{suffix}"] = names
    adata.obs[f"lineage{suffix}"] = np.where(
        on_path, np.array(names, object)[W.argmax(1)], "unassigned"
    )
    adata.obs[f"lineage_confidence{suffix}"] = np.where(on_path, W.max(1), np.nan)
    adata.obs[f"fate_leakage{suffix}"] = np.where(on_path, 1.0 - b, np.nan)

    fate_cols = [f"fate_{name.replace('/', '_')}{suffix}" for name in names]
    if len(set(fate_cols)) < len(fate_cols):
        raise ValueError(
            f"terminal clusters {names} collide once '/' is replaced by '_' "
            "in their obs['fate_<lineage>'] column names; rename one."
        )
    for k, col in enumerate(fate_cols):
        adata.obs[col] = np.where(on_path, W[:, k], np.nan)

    assert np.allclose(W[on_path].sum(1), 1.0, atol=1e-6), (
        "path_cellweights rows must sum to 1 for on-path cells"
    )

    if utils.wants_detail():
        n_on = int(on_path.sum())
        utils.detail(
            f"lineages {names} | {n_on}/{adata.n_obs} on-path | "
            f"mean confidence {np.nanmean(adata.obs[f'lineage_confidence{suffix}']):.3f} | "
            f"mean leakage {np.nanmean(adata.obs[f'fate_leakage{suffix}']):.3f}"
        )
    return dict(chain=chain, A=A, b=b, F=F, names=names)


@utils.stage("abstracting the flow into a cluster graph")
def cluster_trajectory(
    adata,
    cluster_key: str = "clusters",
    *,
    flow_key: str | None = None,
    edge_rule: str = "meg",
    min_flux_frac: float = 0.05,
    term_tol: float | None = 0.40,
    simplify: bool = True,
    edge_threshold: float = 1e-6,
    enforce_acyclic: bool = True,
    repair: bool = True,
    pt_key: str | None = None,
    key_added: str | None = None,
    verbose: int | bool = 1,
) -> dict:
    """Construct a directed coarse-grained trajectory graph over clusters.

    Aggregates single-cell transport flow into net inter-cluster flux, prunes weak
    leakage edges, applies minimum equivalent graph (transitive reduction) or flux
    threshold simplification, and stores the summary in
    ``adata.uns["dt_cluster_trajectory"]``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding solved QROT flow in ``uns[flow_key]`` and pseudotime in ``obs[pt_key]``.
    cluster_key : str, default "clusters"
        Column in ``adata.obs`` defining the clusters to coarse-grain over.
    flow_key : str, optional
        Key in ``adata.uns`` holding solved flow (defaults to ``"dt_flow"``).
    edge_rule : {"meg", "threshold"}, default "meg"
        Graph simplification rule when ``simplify=True``: transitive reduction
        (``"meg"``) or flux-fraction thresholding (``"threshold"``).
    min_flux_frac : float, default 0.05
        Minimum fraction of total transported mass required when ``edge_rule="threshold"``.
    term_tol : float or None, default 0.40
        Outflow-to-inflow ratio below which residual outgoing leakage from near-terminal
        clusters is pruned (``None`` disables leak pruning).
    simplify : bool, default True
        Whether to simplify candidate net-flux edges via ``edge_rule``.
    edge_threshold : float, default 1e-6
        Minimum cell-edge flow included when summing inter-cluster flux.
    enforce_acyclic : bool, default True
        Prioritize heavier net-flux edges to prevent directed cycles.
    repair : bool, default True
        Retain weakest-necessary bridges so simplified clusters do not fragment.
    pt_key : str, optional
        Column in ``adata.obs`` used to compute median cluster pseudotime.
    key_added : str, optional
        Namespace suffix for ``uns["dt_cluster_trajectory_<key_added>"]``.
    verbose : int or bool, default 1
        Verbosity level.

    Returns
    -------
    dict
        Cluster trajectory dictionary containing ``"names"``, ``"edges"``
        (:class:`pandas.DataFrame`), ``"net_flux"``, ``"throughput"``, and ``"cluster_pt"``.
    """
    sfx = _suffix(key_added)
    flow_key = flow_key or f"dt_flow{sfx}"
    pt_key = pt_key or f"pseudotime{sfx}"

    if edge_rule not in ("meg", "threshold"):
        raise ValueError(f"edge_rule must be 'meg' or 'threshold', got {edge_rule!r}")
    if edge_rule == "threshold" and (
        isinstance(min_flux_frac, bool)
        or not isinstance(min_flux_frac, (int, float, np.integer, np.floating))
        or not 0.0 < float(min_flux_frac) < 1.0
    ):
        raise ValueError(
            f"min_flux_frac must be a number strictly inside (0, 1), got {min_flux_frac!r}."
        )
    min_flux_frac_f = float(min_flux_frac)
    _require_flow(adata, flow_key=flow_key, key_added=key_added)

    res = cluster_graph(
        adata,
        cluster_key,
        flow_key=flow_key,
        pt_key=pt_key,
        edge_rule=edge_rule,
        min_flux_frac=min_flux_frac_f,
        term_tol=term_tol,
        simplify=simplify,
        edge_threshold=edge_threshold,
        enforce_acyclic=enforce_acyclic,
        repair=repair,
    )
    adata.uns[f"dt_cluster_trajectory{sfx}"] = res

    if utils.wants_detail():
        rule = edge_rule if simplify else "prune only"
        utils.detail(
            f"{len(res['names'])} clusters, M={res['M']:.4f} | "
            f"{res['n_candidate_pairs']} candidate pairs -> {len(res['edges'])} edges "
            f"({rule}, leak-pruned {res['n_leak_pruned']}, "
            f"dropped {res['n_pruned_by_threshold']} in all, "
            f"repair +{res['n_repair_edges_added']}, "
            f"zero-flux {res['n_zero_flux_clusters']}, "
            f"{res['n_components']} component(s))"
        )
        if enforce_acyclic:
            utils.detail(
                f"acyclicity guard: {res['n_cycle_flips']} flip(s), "
                f"{res['n_cycle_unresolved']} unresolved, "
                f"{res['n_median_inverted']} median-inverted edge(s)"
            )
        else:
            utils.detail("acyclicity guard: disabled, cycles may be present")
        if res["M_fallback"]:
            utils.detail(
                "M fell back to max|NET|, so min_flux_frac is not a fraction of the transported mass"
            )
    return res
