"""Integrate single-cell expression kNN graphs with spatial cell-cell distances."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit

from .. import utils
from ..utils import _PKG_DIR, _is_positional_index

_COST_CAP_QUANTILE = 0.99


def _align_distance_matrix(names_sc, names_dist):
    """Each adata_sc cell's position in adata_dist by name, or None to read in order."""
    if isinstance(names_sc, pd.Index) and isinstance(names_dist, pd.Index) and names_sc.equals(names_dist):
        return None
    if _is_positional_index(names_dist):
        if not _is_positional_index(names_sc):
            warnings.warn(
                "adata_dist has no cell names, so its rows are read in adata's cell "
                "order. Give it adata's obs_names to match the cells by name.",
                UserWarning,
                skip_file_prefixes=(_PKG_DIR,),
            )
        return None
    sc_idx = pd.Index(names_sc).astype(str)
    d_idx = pd.Index(names_dist).astype(str)
    if sc_idx.equals(d_idx):
        return None
    if _is_positional_index(sc_idx) and set(sc_idx) != set(d_idx):
        return None

    for who, idx in (("adata_dist", d_idx), ("adata_sc", sc_idx)):
        if not idx.is_unique:
            dupes = sorted(idx[idx.duplicated()].unique())[:3]
            raise ValueError(
                f"{who}.obs_names repeats {dupes}: make the names unique "
                "(AnnData.obs_names_make_unique)."
            )

    perm = d_idx.get_indexer(sc_idx)
    if (perm < 0).any():
        missing = sc_idx[perm < 0].tolist()
        raise ValueError(
            f"adata_sc and adata_dist name different cells: {len(missing)} of adata_sc's "
            f"are missing from adata_dist, e.g. {missing[:3]}. If they are the same cells "
            "in the same order, give adata_dist a default 0, 1, 2, ... index."
        )

    n_moved = int((perm != np.arange(perm.size)).sum())
    utils.detail(
        f"Realigned adata_dist to adata_sc.obs_names ({n_moved} of {perm.size} rows moved)"
    )
    return perm


def _pair_index(n, i, j):
    """Position of pair (i, j), i < j, in scipy's condensed (pdist) order."""
    return n * i - i * (i + 1) // 2 + j - i - 1


@njit(cache=True)
def _dense_to_condensed(D):
    """Cache-tiled max-symmetrized condensed upper triangle, max value, and entry counts of dense D."""
    n = D.shape[0]
    dc = np.empty(n * (n - 1) // 2, dtype=np.float64)
    n_nonzero = n_bad = n_neg = n_diag = n_asym = 0
    top = 0.0
    tile = 64
    for bi in range(0, n, tile):
        i_end = min(bi + tile, n)
        for i in range(bi, i_end):
            dii = float(D[i, i])
            n_nonzero += dii != 0.0
            n_bad += not np.isfinite(dii)
            n_neg += dii < 0.0
            n_diag += dii > 0.0
        for bj in range(bi, n, tile):
            j_end = min(bj + tile, n)
            for i in range(bi, i_end):
                base = n * i - i * (i + 1) // 2 - i - 1
                for j in range(i + 1 if bj == bi else bj, j_end):
                    u, v = float(D[i, j]), float(D[j, i])
                    n_nonzero += (u != 0.0) + (v != 0.0)
                    n_bad += (not np.isfinite(u)) + (not np.isfinite(v))
                    n_neg += (u < 0.0) + (v < 0.0)
                    if not (u == v or (np.isnan(u) and np.isnan(v))):
                        n_asym += 2
                    val = u if (np.isnan(v) or u >= v) else v
                    dc[base + j] = val
                    if val > top and np.isfinite(val):
                        top = val
    return dc, top, n_nonzero, n_bad, n_neg, n_diag, n_asym


@njit(cache=True)
def _merge_sparse_condensed(idx_u, val_u, idx_l, val_l):
    """Merge sorted upper/lower condensed sparse pairs in O(nnz) space with max-symmetrization."""
    nu, nl = idx_u.shape[0], idx_l.shape[0]
    out_idx = np.empty(nu + nl, dtype=np.int64)
    out_val = np.empty(nu + nl, dtype=np.float64)
    p = q = k = n_asym = 0
    top = 0.0
    while p < nu and q < nl:
        iu, il = idx_u[p], idx_l[q]
        if iu < il:
            val = val_u[p]
            out_idx[k] = iu
            p += 1
            n_asym += 2
        elif il < iu:
            val = val_l[q]
            out_idx[k] = il
            q += 1
            n_asym += 2
        else:
            vu, vl = val_u[p], val_l[q]
            if vu != vl:
                n_asym += 2
            val = vu if vu >= vl else vl
            out_idx[k] = iu
            p += 1
            q += 1
        out_val[k] = val
        if val > top:
            top = val
        k += 1
    while p < nu:
        val = val_u[p]
        out_idx[k] = idx_u[p]
        out_val[k] = val
        if val > top:
            top = val
        p += 1
        k += 1
        n_asym += 2
    while q < nl:
        val = val_l[q]
        out_idx[k] = idx_l[q]
        out_val[k] = val
        if val > top:
            top = val
        q += 1
        k += 1
        n_asym += 2
    return out_idx[:k], out_val[:k], top, n_asym


def _check_square_counts(n_nonzero, n_bad, n_neg, n_diag):
    if not n_nonzero:
        raise ValueError("Distance matrix has no nonzero entries.")
    if n_bad:
        raise ValueError(
            f"Distance matrix has {n_bad} non-finite entries (NaN or inf); leave unknown "
            "pairs out of a sparse matrix instead."
        )
    if n_neg:
        raise ValueError(
            f"Distance matrix has {n_neg} negative entries; distances must be >= 0."
        )
    if n_diag:
        utils.detail(f"Dropping {n_diag} stored diagonal entries")
        if n_nonzero == n_diag:
            raise ValueError("Distance matrix has no off-diagonal nonzero entries.")


def _sparse_to_condensed(D):
    """Sparse condensed (pair_idx, values, top) in O(nnz) memory without dense O(n^2) expansion."""
    n = D.shape[0]
    D = D.tocoo(copy=True)
    D.sum_duplicates()
    rows, cols = D.row.astype(np.int64), D.col.astype(np.int64)
    vals = D.data.astype(np.float64)
    diag = rows == cols
    _check_square_counts(
        np.count_nonzero(vals),
        np.count_nonzero(~np.isfinite(vals)),
        np.count_nonzero(vals < 0),
        int((vals[diag] > 0).sum()),
    )

    r, c, v = rows[~diag], cols[~diag], vals[~diag]
    upper = r < c
    idx_u, val_u = _pair_index(n, r[upper], c[upper]), v[upper]
    idx_l, val_l = _pair_index(n, c[~upper], r[~upper]), v[~upper]
    if idx_u.size > 1 and np.any(idx_u[:-1] > idx_u[1:]):
        ou = np.argsort(idx_u)
        idx_u, val_u = idx_u[ou], val_u[ou]
    if idx_l.size > 1 and np.any(idx_l[:-1] > idx_l[1:]):
        ol = np.argsort(idx_l)
        idx_l, val_l = idx_l[ol], val_l[ol]

    sp_idx, sp_val, top, n_asym = _merge_sparse_condensed(idx_u, val_u, idx_l, val_l)
    if n_asym:
        utils.detail(f"Symmetrizing distance matrix ({n_asym} asymmetric entries)")
    return sp_idx, sp_val, top


def _fallback_to_condensed(D):
    """Condensed form of a non-standard square distance array-like, max-symmetrized."""
    n = D.shape[0]
    dc = np.empty(n * (n - 1) // 2)
    row_start = np.r_[0, np.cumsum(np.arange(n - 1, 0, -1))]
    n_nonzero = n_bad = n_neg = n_diag = n_asym = 0
    step = max(1, (1 << 22) // max(n, 1))
    for s in range(0, n, step):
        B = np.asarray(D[s : s + step], dtype=np.float64)
        n_nonzero += np.count_nonzero(B)
        n_bad += np.count_nonzero(~np.isfinite(B))
        n_neg += np.count_nonzero(B < 0)
        for r, row in enumerate(B, start=s):
            n_diag += int(row[r] > 0)
            dc[row_start[r] : row_start[r] + n - r - 1] = row[r + 1 :]
            pos = row_start[:r] + r - np.arange(r) - 1
            same = (dc[pos] == row[:r]) | (np.isnan(dc[pos]) & np.isnan(row[:r]))
            n_asym += 2 * np.count_nonzero(~same)
            dc[pos] = np.fmax(dc[pos], row[:r])
    _check_square_counts(n_nonzero, n_bad, n_neg, n_diag)
    if n_asym:
        utils.detail(f"Symmetrizing distance matrix ({n_asym} asymmetric entries)")
    return dc


@njit(cache=True)
def _hist_distances(dc, n_bins, known_top=-1.0):
    """Maximum finite value and power-of-two histogram counts over finite d >= 0 in dc."""
    if known_top >= 0.0:
        top = known_top
    else:
        top = 0.0
        for i in range(dc.shape[0]):
            x = float(dc[i])
            if x > top and np.isfinite(x):
                top = x
    counts = np.zeros(n_bins, dtype=np.int64)
    if top == 0.0:
        return 0.0, counts
    last = n_bins - 1
    inv_top = n_bins / top
    for i in range(dc.shape[0]):
        x = float(dc[i])
        if x >= 0.0 and np.isfinite(x):
            b = int(x * inv_top)
            counts[b if b < last else last] += 1
    return top, counts


@njit(cache=True)
def _collect_rank_bins(dc, top, n_bins, b0, b1, n_cands):
    """Gather all finite d >= 0 in dc falling into histogram bins b0 or b1."""
    out = np.empty(n_cands, dtype=np.float64)
    last = n_bins - 1
    inv_top = n_bins / top
    k = 0
    for i in range(dc.shape[0]):
        x = float(dc[i])
        if x >= 0.0 and np.isfinite(x):
            b = int(x * inv_top)
            if b > last:
                b = last
            if b in (b0, b1):
                out[k] = x
                k += 1
    return out[:k]


def _keep_threshold(dc, p_keep, *, _known_top=-1.0):
    """(threshold, d_max, n distances, n kept, max) of dc's finite d >= 0."""
    if not 0 <= p_keep <= 1:
        raise ValueError("Quantiles must be in the range [0, 1]")
    n_bins = 1 << 16
    dc_arr = (
        np.asarray(dc)
        if isinstance(dc, np.ndarray) and dc.dtype in (np.float64, np.float32)
        else np.asarray(dc, dtype=np.float64)
    )
    top, counts = _hist_distances(dc_arr, n_bins, float(_known_top))
    if top == 0.0:
        raise ValueError("Distance matrix has no nonzero entries.")

    n_dist = int(counts.sum())
    n_square = 2 * n_dist
    position = (n_square - 1) * float(p_keep)
    below = int(position)
    ranks = np.array([below, min(below + 1, n_square - 1)]) // 2

    cum_counts = np.cumsum(counts)
    b0, b1 = (int(x) for x in np.searchsorted(cum_counts, ranks, side="right"))
    first0 = int(cum_counts[b0] - counts[b0])
    n_cands = int(counts[b0] + (counts[b1] if b1 != b0 else 0))
    candidates = np.sort(_collect_rank_bins(dc_arr, top, n_bins, b0, b1, n_cands))

    a, b = candidates[ranks - first0]
    threshold = float(np.quantile([a, b], position - below))
    k_cand = int(np.searchsorted(candidates, threshold, side="right"))
    return threshold, float(candidates[k_cand - 1]), n_dist, first0 + k_cand, top


def _blend_with_distances(adata, adata_dist, expr_conn, alpha, p_keep, kind, _cached=None):
    """Blend expression connectivities with spatial distance similarity."""
    n_cells = expr_conn.shape[0]

    if _cached is not None and "prep" in _cached:
        threshold, d_max, d_top, n_kept, expr_conn_max, d, keep, conn = _cached["prep"]
    else:
        if isinstance(adata_dist, pd.DataFrame):
            if not adata_dist.index.equals(adata_dist.columns):
                raise ValueError(
                    "adata_dist's row and column labels must name the same cells in the "
                    "same order."
                )
            names, D = adata_dist.index, adata_dist.to_numpy()
        elif "distances" in adata_dist.uns:
            names, D = adata_dist.obs_names, np.asarray(adata_dist.uns["distances"])
        else:
            names, D = adata_dist.obs_names, adata_dist.X
        n_dist = len(names) if D.ndim == 1 else D.shape[0]
        if n_dist != n_cells:
            raise ValueError(f"Cell count mismatch: sc={n_cells}, dist={n_dist}")
        if D.ndim == 1 and D.size != n_cells * (n_cells - 1) // 2:
            raise ValueError(
                f"adata_dist.uns['distances'] holds {D.size} distances; {n_cells} cells "
                f"have {n_cells * (n_cells - 1) // 2} pairs."
            )
        if D.ndim == 2 and D.shape[1] != n_cells:
            raise ValueError(
                f"Distance matrix must be square over the cells: got {D.shape[0]}x"
                f"{D.shape[1]} for {n_cells} cells."
            )
        perm = _align_distance_matrix(adata.obs_names, names)
        sp_idx = None
        known_top = -1.0
        if D.ndim == 1:
            dc = D
        elif sp.issparse(D):
            sp_idx, dc, known_top = _sparse_to_condensed(D)
        elif isinstance(D, np.ndarray) and D.dtype in (
            np.float64,
            np.float32,
            np.int64,
            np.int32,
        ):
            dc, known_top, n_nonzero, n_bad, n_neg, n_diag, n_asym = _dense_to_condensed(
                np.asarray(D)
            )
            _check_square_counts(n_nonzero, n_bad, n_neg, n_diag)
            if n_asym:
                utils.detail(f"Symmetrizing distance matrix ({n_asym} asymmetric entries)")
        else:
            dc = _fallback_to_condensed(D)

        threshold, d_max, n_pos, n_kept, d_top = _keep_threshold(
            dc, p_keep, _known_top=known_top
        )
        utils.detail(
            f"Distance filtering: kept {2 * n_kept} / {2 * n_pos} edges "
            f"(p_keep={p_keep}, threshold={threshold:.4g})"
        )
        expr_conn_max = expr_conn.data.max()
        utils.detail(
            f"Normalization - expr_conn_max: {expr_conn_max:.4g}, "
            f"ext_dist_max: {d_max:.4g}"
        )

        u = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(expr_conn.indptr))
        v = expr_conn.indices.astype(np.int64)
        if perm is not None:
            u, v = perm[u], perm[v]
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        off_diag = lo < hi
        d = np.full(expr_conn.nnz, np.nan)
        pair_ids = _pair_index(n_cells, lo[off_diag], hi[off_diag])
        if sp_idx is not None:
            # query sorted sparse pairs directly to avoid an O(n^2) dense NaN expansion
            if sp_idx.size:
                pos = np.searchsorted(sp_idx, pair_ids)
                hit = (pos < sp_idx.size) & (
                    sp_idx[np.minimum(pos, sp_idx.size - 1)] == pair_ids
                )
                d_off = np.full(pair_ids.size, np.nan)
                d_off[hit] = dc[pos[hit]]
                d[off_diag] = d_off
        else:
            d[off_diag] = dc[pair_ids]

        keep = (d >= 0) & (d <= threshold)
        conn = (expr_conn.data / expr_conn_max).astype(np.float64)

        if _cached is not None:
            _cached["prep"] = (threshold, d_max, d_top, n_kept, expr_conn_max, d, keep, conn)

    blended = (1 - alpha) * conn + alpha * (1.0 - d / (d_max or 1.0))
    not_kept = 0.0 if kind == "intr" else (1 - alpha) * conn
    int_conn_csr = sp.csr_matrix(
        (np.where(keep, blended, not_kept), expr_conn.indices, expr_conn.indptr),
        shape=expr_conn.shape,
        copy=True,
    )
    int_conn_csr.eliminate_zeros()

    info = {
        "alpha": alpha,
        "p_keep": p_keep,
        "expr_conn_max": float(expr_conn_max),
        "ext_dist_max": float(d_max),
    }
    if kind == "expr":
        n_both = int(keep.sum())
        n_expr_only = int(np.count_nonzero(conn[~keep]))
        utils.detail(f"Integration: {n_both} edges in both, {n_expr_only} expr-only")
        utils.detail(f"Integrated graph: {int_conn_csr.nnz} total edges")
        info.update(n_edges_both=n_both, n_edges_expr_only=n_expr_only)
    else:
        utils.detail(
            f"Intersection: {int(keep.sum())} edges "
            f"(from expr={expr_conn.nnz}, dist={2 * n_kept})"
        )
        info.update(
            ext_dist_threshold_raw=float(threshold),
            ext_dist_unfiltered_max=float(d_top),
            n_edges_intersection=int(int_conn_csr.nnz),
            n_edges_expr=int(expr_conn.nnz),
            n_edges_dist_filtered=2 * n_kept,
        )
    return int_conn_csr, info


def _integrate_message(a) -> str:
    graph = a.get("key_added") or a.get("kind", "intr")
    return (
        f"building the '{graph}' graph"
        + (" from expression alone" if a.get("adata_dist") is None else "")
    )


@utils.stage(_integrate_message)
def _integrate_single(
    adata_sc,
    adata_dist=None,
    alpha: float = 0.3,
    p_keep: float = 0.3,
    kind: str = "intr",
    neighbors_key: str = "neighbors",
    key_added: str | None = None,
    verbose: int | bool = 1,
    *,
    _dist_cache=None,
    _copy: bool = True,
) -> ad.AnnData:
    """Build one integrated graph (``intr`` or ``expr``) into ``adata_sc``."""
    from collections.abc import Mapping

    import scanpy as sc

    if isinstance(adata_sc, str):
        adata_sc = sc.read_h5ad(adata_sc)
        _copy = False
    if isinstance(adata_dist, str) and not (_dist_cache and "prep" in _dist_cache):
        adata_dist = sc.read_h5ad(adata_dist)

    graph = key_added if key_added is not None else kind
    adata = adata_sc.copy() if _copy else adata_sc

    nb = adata.uns.get(neighbors_key)
    nb = nb if isinstance(nb, Mapping) else {}
    cands = [f"{neighbors_key}_connectivities"]
    if nb.get("connectivities_key"):
        cands.append(nb["connectivities_key"])
    if neighbors_key == "neighbors":
        cands.append("connectivities")
    conn_key = next((k for k in cands if k in adata.obsp), None)
    if conn_key is None:
        raise ValueError(
            f"No kNN graph under neighbors_key={neighbors_key!r} (checked obsp {cands}). "
            "Run sc.pp.neighbors(adata"
            + ("" if neighbors_key == "neighbors" else f", key_added={neighbors_key!r}")
            + ") first."
        )
    expr_conn = sp.csr_matrix(adata.obsp[conn_key])
    n_neighbors = nb.get("params", {}).get("n_neighbors")
    n_cells = expr_conn.shape[0]
    utils.detail(f"Expression graph: {n_cells} cells, {expr_conn.nnz} connectivity edges")

    if adata_dist is None:
        expr_conn_max = expr_conn.data.max()
        int_conn_csr = expr_conn.astype(np.float64, copy=True)
        int_conn_csr.data /= expr_conn_max
        int_conn_csr.eliminate_zeros()
        info = {
            "alpha": 0.0,
            "p_keep": None,
            "expr_conn_max": float(expr_conn_max),
            "spatial": False,
        }
        utils.detail("No adata_dist: storing the expression graph alone (alpha=0)")
    else:
        int_conn_csr, info = _blend_with_distances(
            adata, adata_dist, expr_conn, alpha, p_keep, kind, _cached=_dist_cache
        )

    conn_sym = int_conn_csr.maximum(int_conn_csr.T).tocsr()
    conn_sym.eliminate_zeros()
    if conn_sym.nnz == 0:
        raise ValueError(
            f"Integration left no edges at alpha={alpha}, p_keep={p_keep}: "
            "lower alpha or raise p_keep."
        )
    raw_cost = -np.log(conn_sym.data)
    pos = raw_cost[raw_cost > 0.0]
    cost_floor = float(0.5 * pos.min()) if pos.size else 1e-6
    cost_cap = max(float(np.quantile(raw_cost, _COST_CAP_QUANTILE)), cost_floor)
    int_cost_csr = conn_sym.copy()
    int_cost_csr.data = np.clip(raw_cost, cost_floor, cost_cap)

    neighbors_graph = f"neighbors_{graph}"
    adata.obsp[f"{neighbors_graph}_distances"] = int_cost_csr
    adata.obsp[f"{neighbors_graph}_connectivities"] = int_conn_csr
    adata.uns[neighbors_graph] = {
        "connectivities_key": f"{neighbors_graph}_connectivities",
        "distances_key": f"{neighbors_graph}_distances",
        "params": {
            "n_neighbors": None if n_neighbors is None else int(np.asarray(n_neighbors).squeeze()),
            "method": graph,
            **info,
            "cost_cap": cost_cap,
            "cost_floor": cost_floor,
            "cost_cap_quantile": _COST_CAP_QUANTILE,
        },
    }

    if kind == "intr":
        disconnected_mask = np.diff(conn_sym.indptr) == 0
        disconnected_indices = np.flatnonzero(disconnected_mask)
        n_disc = len(disconnected_indices)
        n_conn = n_cells - n_disc
        utils.detail(f"Connected nodes: {n_conn} / {n_cells}")
        utils.detail(
            f"Disconnected nodes: {n_disc} / {n_cells} ({100 * n_disc / n_cells:.1f}%)"
        )
        adata.uns[f"disconnected_{graph}"] = {
            "indices": disconnected_indices,
            "names": adata.obs_names[disconnected_indices].tolist(),
            "mask": disconnected_mask,
            "n_disconnected": n_disc,
            "n_connected": n_conn,
        }
        adata.obs[f"disconnected_{graph}"] = disconnected_mask

    utils.detail(f"Stored graph under key '{neighbors_graph}'")
    return adata


def integrate(
    adata_sc,
    adata_dist=None,
    alpha: float = 0.3,
    p_keep: float = 0.3,
    neighbors_key: str = "neighbors",
    key_added: str | None = None,
    verbose: int | bool = 1,
) -> ad.AnnData:
    """Integrate a single-cell expression kNN graph with spatial cell-cell distances.

    Combines transcriptomic similarities and physical/Wasserstein distances:

        conn = (1 - alpha) * expr_conn + alpha * spatial_sim
        cost = clip(-ln(conn), floor, cap)

    When ``adata_dist`` is provided, builds both the spatially pruned intersection
    graph (``"intr"``, keeping only edges within the ``p_keep`` spatial distance
    quantile) and the full expression graph (``"expr"``, retaining all expression kNN
    edges for off-LCC reconnection or baseline comparison). When ``adata_dist=None``,
    builds the normalized expression graph (``"expr"``) alone.

    Parameters
    ----------
    adata_sc : anndata.AnnData or str
        Single-cell AnnData with a kNN graph in ``.obsp``, or path to an ``.h5ad`` file.
    adata_dist : anndata.AnnData, pandas.DataFrame or str, optional
        Cell-cell spatial distance output from :func:`wasserstein` (condensed vector
        in ``uns["distances"]``) or square distance matrix. If None, builds the
        expression graph alone.
    alpha : float, default 0.3
        Spatial blending weight in ``[0, 1]``. ``alpha=0`` uses expression only.
    p_keep : float, default 0.3
        Distance quantile cutoff for ``"intr"`` filtering. Edges with distance
        above this quantile are pruned.
    neighbors_key : str, default "neighbors"
        Key in `adata_sc` for the base expression kNN graph.
    key_added : str, optional
        Custom key suffix to store a single graph under (``neighbors_<key_added>``).
    verbose : int or bool, default 1
        Verbosity level (0: silent, 1: stages, 2: detailed progress).

    Returns
    -------
    anndata.AnnData
        Updated AnnData object carrying the integrated graph(s) under
        ``obsp["neighbors_<graph>_connectivities"]`` and
        ``obsp["neighbors_<graph>_distances"]``.

    Examples
    --------
    Spatial integration combining expression and spatial distances:

    >>> import deltatrace as dt
    >>> adata, adata_dist = dt.datasets.crypt()
    >>> adata = dt.pp.integrate(adata, adata_dist=adata_dist, alpha=0.3, p_keep=0.3)
    >>> "neighbors_intr" in adata.uns and "neighbors_expr" in adata.uns
    True

    Expression-only baseline (no spatial data):

    >>> adata = dt.pp.integrate(adata)
    """
    if key_added is not None:
        return _integrate_single(
            adata_sc,
            adata_dist,
            alpha=alpha,
            p_keep=p_keep,
            kind="expr" if adata_dist is None else "intr",
            neighbors_key=neighbors_key,
            key_added=key_added,
            verbose=verbose,
        )

    kinds = ("expr", "intr") if adata_dist is not None else ("expr",)
    _dist_cache = {} if len(kinds) > 1 else None
    out = None
    for k in kinds:
        out = _integrate_single(
            adata_sc if out is None else out,
            adata_dist,
            alpha=alpha,
            p_keep=p_keep,
            kind=k,
            neighbors_key=neighbors_key,
            verbose=verbose,
            _dist_cache=_dist_cache,
            _copy=out is None,
        )

    utils.detail(f"integrated graph(s) {list(kinds)} built into one object")
    return out
