"""Flow-weighted lineage expression and signaling profiles."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import utils
from ..utils import EPS, _require_flow, _suffix


# ---------------------------------------------------------------------------
# Feature matrix & weighted moment helpers
# ---------------------------------------------------------------------------
def _feature_matrix(
    adata,
    features: list[str] | str | None,
    layer: str | None,
    obsm: str | None = None,
) -> tuple[
    sp.csr_matrix | np.ndarray | None,
    np.ndarray | None,
    list[str],
]:
    """Extract expression matrix, obs/obsm block, and feature names."""
    if isinstance(features, str):
        features = [features]

    obs_features: list[str] = []
    var_features: list[str] = []
    obsm_mat = None
    obsm_cols: list[str] = []

    if obsm is not None:
        if obsm not in adata.obsm:
            avail = list(adata.obsm.keys())
            raise KeyError(f"obsm key {obsm!r} not found in adata.obsm. Available keys: {avail}")
        raw_obsm = adata.obsm[obsm]
        if isinstance(raw_obsm, pd.DataFrame):
            if features is not None:
                wanted = [f for f in features if f in raw_obsm.columns]
                if not wanted:
                    raise KeyError(f"None of {features!r} found in adata.obsm[{obsm!r}].")
                raw_obsm = raw_obsm[wanted]
            obsm_cols = list(raw_obsm.columns)
            obsm_mat = raw_obsm.to_numpy(dtype=float)
        else:
            obsm_mat = np.asarray(raw_obsm, dtype=float)
            if obsm_mat.ndim == 1:
                obsm_mat = obsm_mat[:, None]
            all_cols = [f"{obsm}_{i}" for i in range(obsm_mat.shape[1])]
            if features is not None:
                feat_set = set(features)
                keep = [i for i, c in enumerate(all_cols) if c in feat_set]
                if not keep:
                    raise KeyError(
                        f"None of {features!r} found in adata.obsm[{obsm!r}]; array columns are "
                        f"named '{obsm}_0' ... '{obsm}_{obsm_mat.shape[1] - 1}'."
                    )
                obsm_mat = obsm_mat[:, keep]
                all_cols = [all_cols[i] for i in keep]
            obsm_cols = all_cols

    if features is not None:
        obsm_set = set(obsm_cols)
        for f in features:
            if f in obsm_set:
                continue
            elif f in adata.obs.columns:
                obs_features.append(f)
            elif f in adata.var_names:
                var_features.append(f)
            else:
                extra = f" or adata.obsm[{obsm!r}]" if obsm else ""
                raise KeyError(f"Feature {f!r} not found in adata.var_names, adata.obs{extra}.")
    elif obsm is None:
        var_features = list(adata.var_names)

    X_mat = None
    if var_features:
        if layer is not None:
            if layer not in adata.layers:
                raise KeyError(f"Layer {layer!r} not found in adata.layers.")
            raw_X = adata.layers[layer]
        else:
            raw_X = adata.X
        if sp.issparse(raw_X):
            X_mat = raw_X.tocsr()
            if len(var_features) < adata.n_vars:
                X_mat = X_mat[:, adata.var_names.get_indexer(var_features)]
        else:
            if len(var_features) < adata.n_vars:
                idx = adata.var_names.get_indexer(var_features)
                X_mat = np.asarray(raw_X[:, idx], dtype=float)
            else:
                X_mat = np.asarray(raw_X, dtype=float)

    obs_parts = []
    if obs_features:
        obs_parts.append(adata.obs[obs_features].to_numpy(dtype=float))
    if obsm_mat is not None:
        obs_parts.append(obsm_mat)

    all_obs_mat = np.hstack(obs_parts) if obs_parts else None
    feat_names = var_features + obs_features + obsm_cols
    return X_mat, all_obs_mat, feat_names


# ---------------------------------------------------------------------------
# Flow-weighted lineage profiles
# ---------------------------------------------------------------------------
def _resolve_edge_threshold(J: np.ndarray, edge_threshold: float | str) -> float:
    """Resolve explicit or ``'auto'`` edge threshold from solved flow array ``J``."""
    if isinstance(edge_threshold, str):
        if edge_threshold.lower() != "auto":
            raise ValueError(
                f"edge_threshold must be a non-negative float or 'auto', got {edge_threshold!r}."
            )
        if J.size == 0:
            return 0.0
        j_max = float(np.max(J))
        return 1e-12 * j_max if (np.isfinite(j_max) and j_max > 0.0) else 0.0
    if isinstance(edge_threshold, bool) or not isinstance(
        edge_threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"edge_threshold must be a non-negative float or 'auto', got {edge_threshold!r}."
        )
    thr = float(edge_threshold)
    if not np.isfinite(thr) or thr < 0.0:
        raise ValueError(
            f"edge_threshold must be finite and >= 0, got {edge_threshold!r}."
        )
    return thr


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted linear-interpolated quantile over positive-weight observations."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    wts = np.asarray(weights, dtype=np.float64).ravel()
    pos = np.isfinite(vals) & np.isfinite(wts) & (wts > 0.0)
    if not np.any(pos):
        return 0.0
    v = vals[pos]
    w = wts[pos]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    tot = float(w.sum())
    if tot <= 0.0:
        return float(v[0])
    cdf = (np.cumsum(w) - 0.5 * w) / tot
    return float(np.interp(float(q), cdf, v))


def _parse_align_pseudotime(
    align_pseudotime: bool | tuple[float, float],
) -> tuple[float, float] | None:
    """Validate and normalize the ``align_pseudotime`` parameter."""
    if isinstance(align_pseudotime, bool):
        return (0.005, 0.995) if align_pseudotime else None
    if isinstance(align_pseudotime, (tuple, list)) and len(align_pseudotime) == 2:
        q_lo = float(align_pseudotime[0])
        q_hi = float(align_pseudotime[1])
        if (
            np.isfinite(q_lo)
            and np.isfinite(q_hi)
            and 0.0 <= q_lo < q_hi <= 1.0
        ):
            return (q_lo, q_hi)
    raise ValueError(
        "align_pseudotime must be bool or a (q_lo, q_hi) tuple with 0 <= q_lo < q_hi <= 1, "
        f"got {align_pseudotime!r}."
    )


def _resolve_lineage_weights(adata, lineage_name: str, sfx: str) -> np.ndarray:
    """Resolve non-negative cell lineage weights from obs or path_cellweights."""
    fate_col = f"fate_{lineage_name}{sfx}"
    if fate_col in adata.obs:
        w = np.nan_to_num(adata.obs[fate_col].to_numpy(dtype=np.float64), nan=0.0)
        return np.clip(w, 0.0, None)

    cw_key = f"path_cellweights{sfx}"
    pl_key = f"path_lineages{sfx}"
    if cw_key in adata.obsm and pl_key in adata.uns:
        names = list(adata.uns[pl_key])
        if lineage_name in names:
            idx = names.index(lineage_name)
            cw = np.asarray(adata.obsm[cw_key], dtype=np.float64)
            w = np.nan_to_num(cw[:, idx], nan=0.0)
            return np.clip(w, 0.0, None)

    avail = list(adata.uns.get(pl_key, []))
    raise KeyError(
        f"Lineage {lineage_name!r} not found in adata.obs[{fate_col!r}] or "
        f"adata.uns[{pl_key!r}]. Available lineages: {avail}."
    )


def _resolve_lineage_specs(
    adata,
    lineages: list[str] | str | None,
    sfx: str,
) -> list[tuple[str, np.ndarray]]:
    """Resolve requested lineages (or ``'all'``) into ``(name, weight_vector)`` pairs."""
    pl_key = f"path_lineages{sfx}"
    if lineages is None:
        stored = list(adata.uns.get(pl_key, []))
        req: list[str] | str = stored if stored else "all"
    else:
        req = lineages

    if isinstance(req, str):
        if req.lower() == "all":
            return [("all", np.ones(adata.n_obs, dtype=np.float64))]
        req_list = [req]
    else:
        req_list = [str(name) for name in req]
        if len(req_list) == 1 and req_list[0].lower() == "all":
            return [("all", np.ones(adata.n_obs, dtype=np.float64))]

    return [(name, _resolve_lineage_weights(adata, name, sfx)) for name in req_list]


@utils.stage("computing flow-weighted lineage profiles")
def lineage_profiles(
    adata,
    features: list[str] | str | None = None,
    *,
    lineages: list[str] | str | None = None,
    align_pseudotime: bool | tuple[float, float] = True,
    n_grid: int = 201,
    bandwidth: float = 0.05,
    layer: str | None = None,
    obsm: str | None = None,
    flow_key: str | None = None,
    pt_key: str | None = None,
    edge_threshold: float | str = "auto",
    key_added: str | None = None,
    return_se: bool = False,
    verbose: int | bool = 1,
) -> pd.DataFrame:
    r"""Compute flow-weighted lineage expression or signaling profiles in feature units.

    Evaluates a Gaussian-smoothed flow-weighted mean of each feature along pseudotime
    for each lineage, weighting cell :math:`i` in lineage :math:`k` by
    :math:`w_{i,k} = \theta_i\, F_{i,k}` with Markov throughput
    :math:`\theta_i = \max(\mathrm{inflow}_i, \mathrm{outflow}_i)`:

    .. math::
        \bar{x}_{g,k}(t) = \frac{\sum_{i} K_h(t - \tilde{t}_{i,k})\, w_{i,k}\, x_{i,g}}
                                {\sum_{i} K_h(t - \tilde{t}_{i,k})\, w_{i,k}}.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding solved QROT flow in ``uns[flow_key]``, pseudotime in
        ``obs[pt_key]``, and (unless ``lineages="all"``) fate probabilities from
        :func:`deltatrace.tl.lineages`.
    features : str or sequence of str, optional
        Gene, ``obs`` column, or ``obsm`` column names to evaluate. When ``None``,
        evaluates all features in ``adata.var_names`` (or ``adata.obsm[obsm]``).
    lineages : str or sequence of str, optional
        Lineage name(s) from ``uns["path_lineages"]``, ``obs`` weight column(s), or
        ``"all"`` for a single global throughput-weighted curve. Defaults to all stored
        lineages (or ``"all"`` if lineages have not been computed).
    align_pseudotime : bool or tuple of (float, float), default True
        When ``True``, stretches each lineage's pseudotime onto ``[0, 1]`` using its
        flow-weighted ``(0.005, 0.995)`` quantiles so asynchronous branches compare at
        matched developmental progression. Pass a ``(q_low, q_high)`` tuple for custom
        quantiles, or ``False`` to evaluate on raw global pseudotime.
    n_grid : int, default 201
        Number of uniform pseudotime evaluation grid points (at least 2).
    bandwidth : float, default 0.05
        Gaussian kernel standard deviation :math:`h` in pseudotime units.
    layer : str, optional
        Expression layer in ``adata.layers`` (defaults to ``adata.X``).
    obsm : str, optional
        Optional matrix or DataFrame key in ``adata.obsm`` (e.g., CellChat or CommOT
        ligand-receptor signaling scores).
    flow_key : str, optional
        Key in ``adata.uns`` holding the solved QROT flow (defaults to ``"dt_flow"``).
    pt_key : str, optional
        Column in ``adata.obs`` holding pseudotime (defaults to ``"pseudotime"``).
    edge_threshold : float or "auto", default "auto"
        Minimum flow magnitude to retain edges when computing cell throughput.
        ``"auto"`` uses ``1e-12 * max(J)``.
    key_added : str, optional
        Namespace suffix matching prior :func:`deltatrace.tl.trajectory` calls.
    return_se : bool, default False
        If ``True``, appends ``"se"`` (weighted local standard error) and ``"n_eff"``
        (Kish effective sample size) columns to the returned DataFrame.
    verbose : int or bool, default 1
        Verbosity level (0: silent, 1: stages, 2: detailed progress).

    Returns
    -------
    pandas.DataFrame
        Tidy profile table with columns ``["feature", "lineage", "pseudotime", "value"]``
        (plus ``["se", "n_eff"]`` when ``return_se=True``).
    """
    if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)) or int(n_grid) < 2:
        raise ValueError(f"n_grid must be an integer >= 2, got {n_grid!r}.")
    n_grid_int = int(n_grid)

    if (
        isinstance(bandwidth, bool)
        or not isinstance(bandwidth, (int, float, np.integer, np.floating))
        or not np.isfinite(float(bandwidth))
        or float(bandwidth) <= 0.0
    ):
        raise ValueError(f"bandwidth must be a positive finite float, got {bandwidth!r}.")
    bw = float(bandwidth)
    align_q = _parse_align_pseudotime(align_pseudotime)

    sfx = _suffix(key_added)
    fk = flow_key or f"dt_flow{sfx}"
    pt_col = pt_key or f"pseudotime{sfx}"

    fl = _require_flow(adata, flow_key=fk, key_added=key_added)
    if pt_col not in adata.obs:
        avail_obs = list(adata.obs.columns)
        raise KeyError(
            f"Pseudotime column {pt_col!r} not found in adata.obs. Available columns: {avail_obs}."
        )

    J = np.asarray(fl["J"], dtype=np.float64).ravel()
    thr = _resolve_edge_threshold(J, edge_threshold)
    X_mat, obs_mat, feat_names = _feature_matrix(adata, features, layer, obsm=obsm)

    cols = ["feature", "lineage", "pseudotime", "value"]
    if return_se:
        cols.extend(["se", "n_eff"])
    n_feat = len(feat_names)
    if n_feat == 0:
        return pd.DataFrame(columns=cols)

    n = adata.n_obs
    E = np.asarray(fl["edges"], dtype=np.int64).reshape(-1, 2)
    keep = J > thr
    u, v, j = E[keep, 0], E[keep, 1], J[keep]
    inflow = np.bincount(v, weights=j, minlength=n)
    outflow = np.bincount(u, weights=j, minlength=n)
    theta = np.maximum(inflow, outflow)
    lin_weights = _resolve_lineage_specs(adata, lineages, sfx)

    pt = np.nan_to_num(adata.obs[pt_col].to_numpy(dtype=np.float64), nan=0.0)
    pt_min, pt_max = float(pt.min()), float(pt.max())
    t_grid_glob = (
        np.linspace(pt_min, pt_max, n_grid_int, dtype=np.float64)
        if pt_max > pt_min
        else np.linspace(0.0, 1.0, n_grid_int, dtype=np.float64)
    )
    t_grid_unit = np.linspace(0.0, 1.0, n_grid_int, dtype=np.float64)

    feat_arr = np.asarray(feat_names, dtype=object)
    frames: list[pd.DataFrame] = []
    chunk_cols = 1024
    for lin_name, h_k in lin_weights:
        w_k = theta * h_k
        nz = w_k > 0.0
        if np.any(nz):
            if align_q is not None:
                t_lo = _weighted_quantile(pt[nz], w_k[nz], align_q[0])
                t_hi = _weighted_quantile(pt[nz], w_k[nz], align_q[1])
                t_k = (
                    np.clip((pt[nz] - t_lo) / (t_hi - t_lo), 0.0, 1.0)
                    if t_hi > t_lo
                    else np.full(int(nz.sum()), 0.5, dtype=np.float64)
                )
                t_grid = t_grid_unit
            else:
                t_k = pt[nz]
                t_grid = t_grid_glob

            K = np.exp(-0.5 * np.square((t_grid[:, None] - t_k[None, :]) / bw)) * w_k[None, nz]
            row_sum = K.sum(axis=1, keepdims=True)
            W_ker = np.divide(K, row_sum, out=np.zeros_like(K), where=row_sum > EPS)
            has_row = row_sum.ravel() > EPS
            all_rows = bool(np.all(has_row))
            if return_se:
                neff_grid = np.divide(
                    1.0,
                    np.square(W_ker).sum(axis=1),
                    out=np.zeros(n_grid_int, dtype=np.float64),
                    where=has_row,
                )
                neff_grid[~has_row] = np.nan
                se_ok = has_row & (neff_grid > 0.0)

            val_parts: list[np.ndarray] = []
            se_parts: list[np.ndarray] = []
            neff_parts: list[np.ndarray] = []
            for mat in (X_mat, obs_mat):
                if mat is None or mat.shape[1] == 0:
                    continue
                if sp.issparse(mat):
                    mat_nz = mat[nz]
                    # .T on CSR is a zero-copy CSC view and W_ker.T is already F-contiguous
                    prof_fg = np.asarray(mat_nz.T @ W_ker.T, dtype=np.float64)
                    if not all_rows:
                        prof_fg[:, ~has_row] = np.nan
                    val_parts.append(prof_fg.ravel())
                    if return_se:
                        mat_sq = sp.csr_matrix(
                            (
                                np.square(np.asarray(mat_nz.data, dtype=np.float64)),
                                mat_nz.indices,
                                mat_nz.indptr,
                            ),
                            shape=mat_nz.shape,
                            copy=False,
                        )
                        se_fg = np.asarray(mat_sq.T @ W_ker.T, dtype=np.float64)
                        del mat_sq
                        se_fg -= np.square(prof_fg)
                        np.maximum(se_fg, 0.0, out=se_fg)
                        if not np.all(se_ok):
                            se_fg[:, se_ok] /= neff_grid[se_ok]
                            se_fg[:, ~se_ok] = np.nan
                        else:
                            se_fg /= neff_grid[None, :]
                        np.sqrt(se_fg, out=se_fg)
                        se_parts.append(se_fg.ravel())
                        neff_parts.append(np.tile(neff_grid, mat.shape[1]))
                else:
                    mat_t = np.array(mat[nz].T, dtype=np.float64, order="C")
                    W_ker_T = W_ker.T
                    prof_fg = mat_t @ W_ker_T
                    if not all_rows:
                        prof_fg[:, ~has_row] = np.nan
                    val_parts.append(prof_fg.ravel())
                    if return_se:
                        n_cols, n_nz = mat_t.shape
                        se_fg = np.empty((n_cols, n_grid_int), dtype=np.float64)
                        sq_buf = np.empty((min(n_cols, chunk_cols), n_nz), dtype=np.float64)
                        all_se_ok = bool(np.all(se_ok))
                        for start in range(0, n_cols, chunk_cols):
                            end = min(start + chunk_cols, n_cols)
                            buf = sq_buf[: end - start]
                            np.square(mat_t[start:end], out=buf)
                            se_blk = se_fg[start:end]
                            np.matmul(buf, W_ker_T, out=se_blk)
                            se_blk -= np.square(prof_fg[start:end])
                            np.maximum(se_blk, 0.0, out=se_blk)
                            if all_se_ok:
                                se_blk /= neff_grid[None, :]
                            else:
                                se_blk[:, se_ok] /= neff_grid[se_ok]
                                se_blk[:, ~se_ok] = np.nan
                            np.sqrt(se_blk, out=se_blk)
                        se_parts.append(se_fg.ravel())
                        neff_parts.append(np.tile(neff_grid, n_cols))
        else:
            t_grid = t_grid_unit if align_q is not None else t_grid_glob
            val_parts = [np.full(n_feat * n_grid_int, np.nan, dtype=np.float64)]
            se_parts = [np.full(n_feat * n_grid_int, np.nan, dtype=np.float64)]
            neff_parts = [np.full(n_feat * n_grid_int, np.nan, dtype=np.float64)]

        frame_dict: dict[str, Any] = {
            "feature": np.repeat(feat_arr, n_grid_int),
            "lineage": lin_name,
            "pseudotime": np.tile(t_grid, n_feat),
            "value": np.concatenate(val_parts),
        }
        if return_se:
            frame_dict["se"] = np.concatenate(se_parts)
            frame_dict["n_eff"] = np.concatenate(neff_parts)
        frames.append(pd.DataFrame(frame_dict))

    df_out = pd.concat(frames, ignore_index=True)
    utils.detail(
        f"{n_feat} feature(s) across {len(lin_weights)} lineage(s) -> {len(df_out)} profile point(s)"
    )
    return df_out
