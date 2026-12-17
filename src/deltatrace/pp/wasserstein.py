"""Earth Mover's distance between single-cell spatial spot distributions."""

from __future__ import annotations

import math
import warnings
from itertools import pairwise

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from numba import njit

from .. import utils
from ..utils import _PKG_DIR, _is_positional_index


@njit(cache=True)
def _pair_cost(xy_i, coords, idx_j):
    """Pairwise Euclidean ground-cost matrix (k_i, k_j) without temporary coordinate slices."""
    k_i = xy_i.shape[0]
    k_j = idx_j.shape[0]
    ndim = coords.shape[1]
    cost = np.empty((k_i, k_j), dtype=np.float64)
    for a in range(k_i):
        for b in range(k_j):
            jb = idx_j[b]
            acc = 0.0
            for d in range(ndim):
                diff = xy_i[a, d] - coords[jb, d]
                acc += diff * diff
            cost[a, b] = math.sqrt(acc)
    return cost


@njit(cache=True)
def _point_to_dist_emd(pt, w_pt, coords, idx_other, w_other):
    """Closed-form W1 when one distribution is supported on a single spot (returns -1 on invalid weights)."""
    if not (np.isfinite(w_pt) and abs(w_pt - 1.0) <= 1e-12):
        return -1.0
    ndim = coords.shape[1]
    for d in range(ndim):
        if not np.isfinite(pt[d]):
            return np.nan
    w_sum = 0.0
    emd = 0.0
    for b in range(idx_other.shape[0]):
        wb = w_other[b]
        if not (np.isfinite(wb) and wb >= 0.0):
            return -1.0
        w_sum += wb
        jb = idx_other[b]
        acc = 0.0
        for d in range(ndim):
            c_bd = coords[jb, d]
            if not np.isfinite(c_bd):
                return np.nan
            diff = pt[d] - c_bd
            acc += diff * diff
        emd += wb * math.sqrt(acc)
    if abs(w_sum - 1.0) > 1e-9:
        return -1.0
    return emd if np.isfinite(emd) else np.nan


@njit(cache=True)
def _same_support(xy_i, idx_i, w_i, idx_j, w_j):
    """True if two cells share identical finite spot support and normalized weights."""
    k = idx_i.shape[0]
    if k != idx_j.shape[0]:
        return False
    w_sum = 0.0
    for a in range(k):
        wa = w_i[a]
        if idx_i[a] != idx_j[a] or wa != w_j[a] or not np.isfinite(wa) or wa < 0.0:
            return False
        w_sum += wa
    if abs(w_sum - 1.0) > 1e-9:
        return False
    ndim = xy_i.shape[1]
    for a in range(k):
        for d in range(ndim):
            if not np.isfinite(xy_i[a, d]):
                return False
    return True


def _emd_rows(r_start, r_stop, indptr, indices, weights, coords):
    """EMDs from each cell in [r_start, r_stop) to every later cell (condensed order, nan if undefined)."""
    import ot

    n_cells = len(indptr) - 1
    n_rows = r_stop - r_start
    total_block = n_rows * (2 * n_cells - 1 - r_start - r_stop) // 2
    out = np.full(total_block, np.nan, dtype=np.float64)
    n_dropped = n_unconverged = 0
    offset = 0
    with warnings.catch_warnings():
        # convergence is read from POT's result code, so its per-pair warning is noise
        warnings.filterwarnings("ignore", "numItermax reached", UserWarning)
        for i in range(r_start, r_stop):
            row_len = n_cells - i - 1
            s_i, e_i = indptr[i], indptr[i + 1]
            k_i = e_i - s_i
            if k_i == 0:
                offset += row_len
                continue
            idx_i = indices[s_i:e_i]
            w_i = weights[s_i:e_i]
            xy_i = coords[idx_i]
            for j in range(i + 1, n_cells):
                s_j, e_j = indptr[j], indptr[j + 1]
                k_j = e_j - s_j
                if k_j == 0:
                    continue
                idx_j = indices[s_j:e_j]
                w_j = weights[s_j:e_j]
                if _same_support(xy_i, idx_i, w_i, idx_j, w_j):
                    out[offset + j - i - 1] = 0.0
                    continue
                if k_i == 1:
                    # -1 falls back to ot.emd2 on unnormalized weights; nan counts a dropped pair
                    fast = _point_to_dist_emd(xy_i[0], w_i[0], coords, idx_j, w_j)
                    if fast >= 0.0:
                        out[offset + j - i - 1] = fast
                        continue
                    if np.isnan(fast):
                        n_dropped += 1
                        continue
                elif k_j == 1:
                    fast = _point_to_dist_emd(coords[idx_j[0]], w_j[0], coords, idx_i, w_i)
                    if fast >= 0.0:
                        out[offset + j - i - 1] = fast
                        continue
                    if np.isnan(fast):
                        n_dropped += 1
                        continue
                cost = _pair_cost(xy_i, coords, idx_j)
                emd, log = ot.emd2(w_i, w_j, cost, log=True)
                # the network simplex can land a hair below 0 for near-identical distributions
                emd = np.maximum(emd, 0.0)
                if not np.isfinite(emd) or log.get("result_code") == 2:
                    n_dropped += 1
                # POT's MAX_ITER_REACHED: an early-stopped plan can miss the marginals, bounding nothing
                elif log.get("result_code") == 3:
                    n_unconverged += 1
                else:
                    out[offset + j - i - 1] = emd
            offset += row_len
    return out, n_dropped, n_unconverged


@utils.stage("computing cell-cell Wasserstein distances")
def wasserstein(
    M,
    adata_sp: ad.AnnData,
    pxl_to_um: float = 1.0,
    mass_threshold: float = 0.9,
    verbose: int | bool = 1,
    n_jobs: int = -1,
) -> ad.AnnData:
    """Compute pairwise Wasserstein-1 distances between single-cell spot-mapping distributions.

    Treats each cell as a probability distribution over spatial spots (e.g. from
    Tangram or Cell2location deconvolution), using Euclidean distance between
    spatial spots as ground metric:

        W1(a, b) = min_{P >= 0}  <D, P>
        s.t.                     P 1 = a,  P^T 1 = b

    Only the top `mass_threshold` fraction of each cell's spot mass is retained
    and renormalized to keep all-pairs EMD computation tractable. Cells with identical
    distributions have distance 0.

    Parameters
    ----------
    M : anndata.AnnData or str
        Cell-to-spot mapping of shape ``(n_cells, n_spots)``, or path to an ``.h5ad``
        file. Each row is a distribution over spots. Columns are matched to
        `adata_sp` by spot name or positional index.
    adata_sp : anndata.AnnData
        Spatial reference object with spot coordinates in ``obsm["spatial"]`` of shape
        ``(n_spots, 2)``.
    pxl_to_um : float, default 1.0
        Conversion factor scaling spatial coordinates to microns.
    mass_threshold : float, default 0.9
        Per-cell cumulative mass threshold; only spots within this top fraction
        are kept for EMD calculation.
    verbose : int or bool, default 1
        Verbosity level (0: silent, 1: stages, 2: detailed progress).
    n_jobs : int, default -1
        Joblib parallel workers. ``-1`` uses all available CPU cores.

    Returns
    -------
    anndata.AnnData
        AnnData indexed by cell names where ``uns["distances"]`` contains the
        condensed pairwise distance vector (SciPy ``pdist`` order).
        Can be passed directly as `adata_dist` to :func:`deltatrace.pp.integrate`.

    Examples
    --------
    >>> import deltatrace as dt
    >>> # M: AnnData (cells x spots) from Tangram / Cell2location
    >>> # adata_sp: AnnData (spots) with obsm["spatial"]
    >>> adata_dist = dt.pp.wasserstein(M, adata_sp, pxl_to_um=1.0)
    """
    import scanpy as sc
    from joblib import Parallel, delayed, effective_n_jobs

    if isinstance(M, str):
        M = sc.read_h5ad(M)

    if "spatial" not in adata_sp.obsm:
        raise KeyError(
            "adata_sp.obsm['spatial'] not found: set it to the spot coordinates, "
            "shape (n_spots, 2)."
        )
    n_spots = adata_sp.n_obs
    if M.shape[1] != n_spots:
        raise ValueError(
            f"M has {M.shape[1]} spot columns but adata_sp has {n_spots} spots; "
            "M.X must be (n_cells, n_spots)."
        )

    coords = np.asarray(adata_sp.obsm["spatial"])
    if (
        not M.var_names.equals(adata_sp.obs_names)
        and not _is_positional_index(M.var_names)
        and not _is_positional_index(adata_sp.obs_names)
    ):
        m_spots = M.var_names.astype(str)
        sp_spots = adata_sp.obs_names.astype(str)
        if not m_spots.equals(sp_spots):
            if not sp_spots.is_unique or not m_spots.is_unique:
                raise ValueError(
                    "M.var_names or adata_sp.obs_names repeats a spot name: make the names "
                    "unique."
                )
            m_set, sp_set = set(m_spots), set(sp_spots)
            if m_set != sp_set:
                raise ValueError(
                    "M.var_names and adata_sp.obs_names name different spots, e.g. "
                    f"{sorted(m_set - sp_set)[:3]} vs "
                    f"{sorted(sp_set - m_set)[:3]}. Pass the spatial object the "
                    "mapping was made on, or give M a default 0, 1, 2, ... var index to match "
                    "by position."
                )
            coords = coords[sp_spots.get_indexer(m_spots)]
            utils.detail("Matched M's spot columns to adata_sp's spots by name")
    coords = np.ascontiguousarray(coords * pxl_to_um, dtype=np.float64)
    if coords.ndim == 1:
        coords = coords[:, None]

    X = M.X
    is_sparse = sp.issparse(X)
    if is_sparse:
        X = X.tocsr()

    n_cells = X.shape[0]
    nbrs = []
    weights = []
    nbr_lens = np.zeros(n_cells, dtype=np.int64)
    for i in range(n_cells):
        if is_sparse:
            s, e = X.indptr[i], X.indptr[i + 1]
            indices_i = X.indices[s:e]
            w = X.data[s:e]
        else:
            indices_i = np.flatnonzero(X[i])
            w = X[i, indices_i]

        if w.size == 0:
            continue

        order = np.argsort(-w)
        w_sorted = w[order]
        idx_sorted = indices_i[order]

        cumsum = np.cumsum(w_sorted)
        k = int(np.searchsorted(cumsum, mass_threshold * cumsum[-1])) + 1

        top_w = w_sorted[:k]
        nbrs.append(idx_sorted[:k].astype(np.int64, copy=False))
        weights.append((top_w / top_w.sum()).astype(np.float64, copy=False))
        nbr_lens[i] = k

    total_pairs = n_cells * (n_cells - 1) // 2
    if n_cells and np.median(nbr_lens) > n_spots / 2:
        warnings.warn(
            "Mapping nearly uniform; consider a different mapping (a better-matched dataset "
            "or algorithm).",
            UserWarning,
            skip_file_prefixes=(_PKG_DIR,),
        )

    if utils.wants_detail():
        utils.detail(
            f"{mass_threshold * 100:.0f}% mass-threshold spots per cell: "
            f"min {np.min(nbr_lens)}, mean {np.mean(nbr_lens):.1f}, "
            f"median {np.median(nbr_lens):.0f}, max {np.max(nbr_lens)}"
        )
    utils.detail(f"{n_cells} cells, {total_pairs} pairs (n_jobs={n_jobs})")

    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(nbr_lens, out=indptr[1:])
    if nbrs:
        indices_flat = np.concatenate(nbrs)
        weights_flat = np.concatenate(weights)
    else:
        indices_flat = np.empty(0, dtype=np.int64)
        weights_flat = np.empty(0, dtype=np.float64)
    del nbrs, weights

    pairs_before = np.r_[0, np.cumsum(np.arange(n_cells - 1, 0, -1))]
    n_blocks = 8 * effective_n_jobs(n_jobs)
    cuts = np.unique(np.searchsorted(pairs_before, np.linspace(0, total_pairs, n_blocks + 1)))
    blocks = list(pairwise(int(c) for c in cuts))

    distances = np.empty(total_pairs, dtype=np.float64)
    n_dropped = n_unconverged = 0
    gen = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(
        delayed(_emd_rows)(a, b, indptr, indices_flat, weights_flat, coords) for a, b in blocks
    )
    for (a, b), (d, rdrop, runconv) in zip(blocks, gen, strict=True):
        distances[pairs_before[a] : pairs_before[a] + d.size] = d
        n_dropped += rdrop
        n_unconverged += runconv
        utils.detail(f"processed cells up to {b}/{n_cells}")

    notes = []
    if n_dropped:
        notes.append(
            f"{n_dropped} of {total_pairs} cell pairs had a non-finite EMD (often an "
            "empty spot distribution) and get no edge."
        )
    if n_unconverged:
        notes.append(
            f"{n_unconverged} of {total_pairs} cell pairs hit the EMD iteration cap and were "
            f"left undefined (NaN)."
        )
    if notes:
        warnings.warn(" ".join(notes), RuntimeWarning, skip_file_prefixes=(_PKG_DIR,))

    if utils.wants_detail():
        valid = distances[np.isfinite(distances)]
        utils.detail(
            f"valid pairs: {valid.size}/{total_pairs} "
            f"({100 * valid.size / total_pairs:.2f}%)"
        )
        if valid.size > 0:
            utils.detail(
                f"distance (microns): min {valid.min():.4g}, mean {valid.mean():.4g}, "
                f"median {np.median(valid):.4g}, max {valid.max():.4g}"
            )

    return ad.AnnData(
        obs=pd.DataFrame(index=M.obs_names),
        uns={
            "distances": distances,
            "d_max": float(np.fmax.reduce(distances, initial=0.0)),
            "mass_threshold": mass_threshold,
            "cost": "euclidean",
        },
    )
