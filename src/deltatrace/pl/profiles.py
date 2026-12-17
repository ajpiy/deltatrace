"""Flow-weighted lineage profile curves and multi-lineage cascade heatmaps."""

from __future__ import annotations

import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..tl.profiles import lineage_profiles as _compute_lineage_profiles
from .lineages import _resolve_lineage_palette
from .trajectory import _finish_plot


def _validate_window(
    window: tuple[float, float] | None,
    t_min: float,
    t_max: float,
) -> tuple[float, float] | None:
    """Validate optional ``(t_lo, t_hi)`` pseudotime window."""
    if window is None:
        return None
    if not isinstance(window, (tuple, list)) or len(window) != 2:
        raise ValueError(f"window must be a (t_lo, t_hi) pair, got {window!r}.")
    lo, hi = float(window[0]), float(window[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
        raise ValueError(
            f"window=(t_lo, t_hi) requires finite t_lo < t_hi, got {window!r}."
        )
    lo_c = max(lo, t_min)
    hi_c = min(hi, t_max)
    if lo_c >= hi_c:
        raise ValueError(
            f"window={window!r} does not overlap profile pseudotime range [{t_min:.3g}, {t_max:.3g}]."
        )
    return (lo, hi)


def _pivot_profiles(
    df: pd.DataFrame,
    features: list[str] | str | None,
    lineages: list[str] | str | None,
) -> tuple[
    list[str],
    list[str],
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray] | None,
]:
    """Pivot tidy ``lineage_profiles`` output into ``(n_lineages, n_grid)`` arrays per feature."""
    required = {"feature", "lineage", "pseudotime", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Profile DataFrame is missing required columns {sorted(missing)}; "
            f"expected output of deltatrace.tl.lineage_profiles()."
        )
    if df.empty:
        raise ValueError("Profile DataFrame is empty; nothing to plot.")

    feat_col = df["feature"]
    lin_col = df["lineage"]
    all_feats = list(dict.fromkeys(str(x) for x in pd.unique(feat_col)))
    if features is not None:
        req_f = (
            [features]
            if isinstance(features, str)
            else list(dict.fromkeys(str(f) for f in features))
        )
        all_feat_set = set(all_feats)
        missing_f = [f for f in req_f if f not in all_feat_set]
        if missing_f:
            raise KeyError(f"Features {missing_f} not found in profile DataFrame.")
        feat_list = req_f
    else:
        feat_list = all_feats

    all_lins = list(dict.fromkeys(str(x) for x in pd.unique(lin_col)))
    if lineages is not None:
        req_l = (
            [lineages]
            if isinstance(lineages, str)
            else list(dict.fromkeys(str(x) for x in lineages))
        )
        all_lin_set = set(all_lins)
        missing_l = [x for x in req_l if x not in all_lin_set]
        if missing_l:
            raise KeyError(
                f"Lineages {missing_l} not found in profile DataFrame; available: {all_lins}."
            )
        lin_list = req_l
    else:
        lin_list = all_lins

    feat_is_str = pd.api.types.is_string_dtype(feat_col)
    lin_is_str = pd.api.types.is_string_dtype(lin_col)
    need_f_filter = len(feat_list) < len(all_feats)
    need_l_filter = len(lin_list) < len(all_lins)
    if need_f_filter or need_l_filter:
        mask = np.ones(len(df), dtype=bool)
        if need_f_filter:
            fc = feat_col if feat_is_str else feat_col.astype(str)
            mask &= fc.isin(feat_list).to_numpy()
        if need_l_filter:
            lc = lin_col if lin_is_str else lin_col.astype(str)
            mask &= lc.isin(lin_list).to_numpy()
        sub = df.loc[mask]
    else:
        sub = df

    sub_pt = sub["pseudotime"].to_numpy(dtype=float)
    t_grid = np.sort(pd.unique(sub_pt))
    if t_grid.size < 2:
        raise ValueError("Need at least 2 pseudotime grid points to plot profiles.")

    n_f, n_l, n_k = len(feat_list), len(lin_list), t_grid.size
    has_se = "se" in sub.columns
    sub_val = sub["value"].to_numpy(dtype=float)

    # fast-path canonical (lineage, feature, t_grid) blocks to skip DataFrame.pivot on 10M+ rows
    canonical = len(sub) == n_l * n_f * n_k
    if canonical:
        block = n_f * n_k
        sub_feat = sub["feature"].to_numpy()
        sub_lin = sub["lineage"].to_numpy()
        exp_feat = np.asarray(feat_list, dtype=object)
        t_block = np.broadcast_to(t_grid, (n_f, n_k))
        for li, lin in enumerate(lin_list):
            s0, s1 = li * block, (li + 1) * block
            if (
                str(sub_lin[s0]) != lin
                or not np.all(sub_lin[s0:s1] == sub_lin[s0])
                or not np.array_equal(sub_pt[s0:s1].reshape(n_f, n_k), t_block)
            ):
                canonical = False
                break
            sampled_f = sub_feat[s0:s1:n_k]
            if not (
                (feat_is_str and np.array_equal(sampled_f, exp_feat))
                or [str(x) for x in sampled_f] == feat_list
            ):
                canonical = False
                break
            if not np.array_equal(
                sub_feat[s0:s1].reshape(n_f, n_k),
                np.broadcast_to(sampled_f[:, None], (n_f, n_k)),
            ):
                canonical = False
                break

    if canonical:
        val_3d = np.ascontiguousarray(np.swapaxes(sub_val.reshape(n_l, n_f, n_k), 0, 1))
        curves = {feat: val_3d[gi] for gi, feat in enumerate(feat_list)}
        if has_se:
            se_3d = np.ascontiguousarray(
                np.swapaxes(sub["se"].to_numpy(dtype=float).reshape(n_l, n_f, n_k), 0, 1)
            )
            ses: dict[str, np.ndarray] | None = {
                feat: se_3d[gi] for gi, feat in enumerate(feat_list)
            }
        else:
            ses = None
        return feat_list, lin_list, t_grid, curves, ses

    fc_arr = (
        sub["feature"].to_numpy()
        if feat_is_str
        else sub["feature"].astype(str).to_numpy()
    )
    lc_arr = (
        sub["lineage"].to_numpy()
        if lin_is_str
        else sub["lineage"].astype(str).to_numpy()
    )
    gi = pd.Index(feat_list).get_indexer(fc_arr)
    li = pd.Index(lin_list).get_indexer(lc_arr)
    ti = np.searchsorted(t_grid, sub_pt)
    flat_idx = (gi * n_l + li) * n_k + ti
    seen = np.zeros(n_f * n_l * n_k, dtype=bool)
    seen[flat_idx] = True
    if int(seen.sum()) != flat_idx.size:
        raise ValueError("Duplicate (feature, lineage, pseudotime) entries in profile DataFrame.")
    val_flat = np.full(n_f * n_l * n_k, np.nan, dtype=float)
    val_flat[flat_idx] = sub_val
    val_3d = val_flat.reshape(n_f, n_l, n_k)
    curves = {feat: val_3d[g] for g, feat in enumerate(feat_list)}
    if has_se:
        se_flat = np.full(n_f * n_l * n_k, np.nan, dtype=float)
        se_flat[flat_idx] = sub["se"].to_numpy(dtype=float)
        se_3d = se_flat.reshape(n_f, n_l, n_k)
        ses = {feat: se_3d[g] for g, feat in enumerate(feat_list)}
    else:
        ses = None
    return feat_list, lin_list, t_grid, curves, ses


def _score_features(
    feat_list: list[str],
    curves: dict[str, np.ndarray],
    t_grid: np.ndarray,
    window: tuple[float, float] | None,
) -> dict[str, float]:
    """Mean pairwise L1 divergence across lineages (or dynamic range for 1 lineage)."""
    if not feat_list:
        return {}
    if window is not None:
        mask = (t_grid >= window[0]) & (t_grid <= window[1])
        if int(mask.sum()) < 2:
            idx = np.argsort(np.abs(t_grid - 0.5 * (window[0] + window[1])))[:2]
            mask = np.zeros_like(t_grid, dtype=bool)
            mask[idx] = True
    else:
        mask = np.ones_like(t_grid, dtype=bool)

    tg = t_grid[mask]
    span = max(float(tg[-1] - tg[0]), 1e-12)
    C = np.nan_to_num(np.stack([curves[f][:, mask] for f in feat_list], axis=0), nan=0.0)
    n_lin = C.shape[1]
    if n_lin >= 2:
        total = np.zeros(len(feat_list), dtype=np.float64)
        n_pairs = 0
        for i in range(n_lin):
            for j in range(i + 1, n_lin):
                total += np.trapezoid(np.abs(C[:, i, :] - C[:, j, :]), tg, axis=-1)
                n_pairs += 1
        vals = total / (n_pairs * span)
    else:
        vals = C[:, 0, :].max(axis=-1) - C[:, 0, :].min(axis=-1)
    return {feat: float(v) for feat, v in zip(feat_list, vals, strict=True)}


def _scale_cascade_rows(mat: np.ndarray, scale: str) -> tuple[np.ndarray, float | None, float | None, str]:
    """Scale rows of a concatenated cascade matrix ``(n_features, n_lineages * n_grid)``."""
    mode = scale.lower()
    out = np.array(mat, dtype=float, copy=True)
    if mode == "none":
        return out, None, None, "Profile"
    if mode not in ("max", "minmax", "zscore"):
        raise ValueError(
            f"scale must be one of 'max', 'minmax', 'zscore', or 'none', got {scale!r}."
        )
    finite = np.isfinite(out)
    has_fin = finite.any(axis=1)
    if mode == "max":
        mx = np.where(finite, np.abs(out), 0.0).max(axis=1)
        ok = has_fin & (mx > 1e-12)
        if ok.any():
            out[ok] /= mx[ok, None]
        fin_vals = out[np.isfinite(out)]
        vmin = 0.0 if (fin_vals.size == 0 or float(fin_vals.min()) >= -1e-12) else -1.0
        return out, vmin, 1.0, "Row-scaled profile"
    if mode == "minmax":
        lo = np.where(finite, out, np.inf).min(axis=1)
        hi = np.where(finite, out, -np.inf).max(axis=1)
        span = np.where(has_fin, hi - lo, 0.0)
        ok = has_fin & (span > 1e-12)
        flat = has_fin & ~ok
        if ok.any():
            out[ok] = (out[ok] - lo[ok, None]) / span[ok, None]
        if flat.any():
            out[flat] = np.where(finite[flat], 0.0, out[flat])
        return out, 0.0, 1.0, "Normalized profile"
    cnt = finite.sum(axis=1)
    safe_cnt = np.maximum(cnt, 1)
    mu = np.where(finite, out, 0.0).sum(axis=1) / safe_cnt
    diff = np.where(finite, out - mu[:, None], 0.0)
    sd = np.sqrt((diff * diff).sum(axis=1) / safe_cnt)
    ok = has_fin & (sd > 1e-12)
    flat = has_fin & ~ok
    if ok.any():
        out[ok] = (out[ok] - mu[ok, None]) / sd[ok, None]
    if flat.any():
        out[flat] = 0.0
    fin_abs = np.abs(out[np.isfinite(out)])
    vlim = max(float(fin_abs.max()) if fin_abs.size else 0.0, 1e-6)
    return out, -vlim, vlim, "Row z-score"


def _order_cascade_rows(
    mat: np.ndarray,
    t_grid: np.ndarray,
    n_lin: int,
    order: str,
) -> np.ndarray:
    """Compute row permutation ordering cascade features early-to-late."""
    mode = order.lower()
    n_rows = mat.shape[0]
    if mode == "none" or n_rows < 2:
        return np.arange(n_rows, dtype=int)
    clean = np.nan_to_num(mat, nan=0.0)
    shift = clean - np.minimum(clean.min(axis=1, keepdims=True), 0.0)
    t_cat = np.tile(t_grid, n_lin)
    row_t_mean = (shift @ t_cat) / np.maximum(shift.sum(axis=1), 1e-12)

    if mode == "peak":
        peaks = (np.argmax(shift, axis=1) % len(t_grid)).astype(float)
        return np.argsort(peaks, kind="mergesort")
    if mode == "pc1":
        centered = clean - clean.mean(axis=0, keepdims=True)
        u_svd, s_svd, _ = np.linalg.svd(centered, full_matrices=False)
        pc1 = u_svd[:, 0] * s_svd[0]
        if (
            np.std(pc1) > 1e-12
            and np.std(row_t_mean) > 1e-12
            and float(np.corrcoef(pc1, row_t_mean)[0, 1]) < 0.0
        ):
            pc1 = -pc1
        return np.argsort(pc1, kind="mergesort")
    raise ValueError(f"order must be 'pc1', 'peak', or 'none', got {order!r}.")


def lineage_profiles(
    data,
    features: list[str] | str | None = None,
    *,
    kind: str = "curves",
    lineages: list[str] | str | None = None,
    n_top: int = 20,
    window: tuple[float, float] | None = None,
    show_window: bool = False,
    scale: str = "max",
    order: str = "pc1",
    show_scores: bool = False,
    ci: float | None = 1.96,
    ncols: int = 3,
    lineage_colors: dict[str, Any] | None = None,
    cmap: str | None = None,
    align_pseudotime: bool | tuple[float, float] = True,
    n_grid: int = 201,
    bandwidth: float = 0.05,
    layer: str | None = None,
    obsm: str | None = None,
    flow_key: str | None = None,
    pt_key: str | None = None,
    edge_threshold: float | str = "auto",
    key_added: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    ax=None,
    save: str | None = None,
    show: bool = True,
) -> tuple | None:
    """Plot flow-weighted lineage profiles as trajectory curves or a cascade heatmap.

    Parameters
    ----------
    data
        Solved ``AnnData`` object or the tidy ``DataFrame`` returned by
        :func:`deltatrace.tl.lineage_profiles`.
    features
        Feature name(s) to plot. When ``None``, ranks features by between-lineage
        divergence (restricted to ``window`` if provided) and plots the top
        ``min(n_top, 6)`` for ``kind='curves'`` or ``n_top`` for ``kind='heatmap'``.
    kind
        ``'curves'`` for per-feature trajectory curves (with optional standard-error
        ribbons) or ``'heatmap'`` for a multi-lineage pseudotime cascade with plain
        lineage column headers.
    lineages
        Subset/order of lineages to include (defaults to all lineages in ``data``).
    n_top
        Maximum number of top diverging features selected when ``features=None``.
    window
        Optional ``(t_lo, t_hi)`` pseudotime interval used to score feature divergence
        when ``features=None`` (and drawn as dashed vertical bounds if ``show_window=True``).
    show_window
        Whether to mark ``window`` with dashed vertical boundaries on the plot.
    scale
        Row scaling for ``kind='heatmap'``: ``'max'`` (default), ``'minmax'``,
        ``'zscore'``, or ``'none'``.
    order
        Row ordering for ``kind='heatmap'``: ``'pc1'`` (early-to-late PC1, default),
        ``'peak'``, or ``'none'``.
    show_scores
        If ``True`` on ``kind='heatmap'``, append ``(D_g)`` divergence scores to row labels.
    ci
        Standard-error multiplier for ``kind='curves'`` ribbons (default ``1.96``;
        pass ``None`` or ``0`` to omit ribbons).
    ncols
        Maximum columns in the ``kind='curves'`` subplot grid.
    lineage_colors
        Optional ``{lineage: color}`` overrides for ``kind='curves'``.
    cmap
        Palette name for ``kind='curves'`` (default ``'okabe_ito'``) or colormap for
        ``kind='heatmap'`` (default ``'cividis'``, or ``'RdBu_r'`` when ``scale='zscore'``).
    align_pseudotime, n_grid, bandwidth, layer, obsm, flow_key, pt_key, edge_threshold, key_added
        Forwarded to :func:`deltatrace.tl.lineage_profiles` when ``data`` is an ``AnnData``.
    xlabel, ylabel, title
        Optional axis and figure labels.
    figsize
        Optional ``(width, height)`` figure dimensions in inches.
    ax
        Optional ``matplotlib.axes.Axes`` (or sequence of ``Axes`` matching the panel count).
    save
        Optional path to save the figure at 300 DPI.
    show
        If ``True`` (default), displays the figure and returns ``None``.

    Returns
    -------
    tuple of (Figure, Axes or ndarray of Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    mode = kind.lower()
    if mode not in ("curves", "heatmap"):
        raise ValueError(f"kind must be 'curves' or 'heatmap', got {kind!r}.")
    if isinstance(n_top, bool) or not isinstance(n_top, (int, np.integer)) or int(n_top) < 1:
        raise ValueError(f"n_top must be a positive integer, got {n_top!r}.")
    if isinstance(ncols, bool) or not isinstance(ncols, (int, np.integer)) or int(ncols) < 1:
        raise ValueError(f"ncols must be a positive integer, got {ncols!r}.")

    want_se = mode == "curves" and ci is not None and float(ci) > 0.0
    if isinstance(data, pd.DataFrame):
        feat_list, lin_list, t_grid, curves, ses = _pivot_profiles(data, features, lineages)
        t_min, t_max = float(t_grid[0]), float(t_grid[-1])
        win = _validate_window(window, t_min, t_max)
        scores = _score_features(feat_list, curves, t_grid, win)
        if features is None:
            cap = min(int(n_top), 6) if mode == "curves" else int(n_top)
            feat_list = sorted(feat_list, key=lambda f: scores[f], reverse=True)[:cap]
    else:
        prof_kw = dict(
            lineages=lineages,
            align_pseudotime=align_pseudotime,
            n_grid=n_grid,
            bandwidth=bandwidth,
            layer=layer,
            obsm=obsm,
            flow_key=flow_key,
            pt_key=pt_key,
            edge_threshold=edge_threshold,
            key_added=key_added,
            verbose=0,
        )
        defer_se = features is None and want_se
        df = _compute_lineage_profiles(
            data,
            features=features,
            return_se=want_se and not defer_se,
            **prof_kw,
        )
        req_feats = (
            [features]
            if isinstance(features, str)
            else (list(features) if features is not None else None)
        )
        req_lins = (
            [lineages]
            if isinstance(lineages, str)
            else (list(lineages) if lineages is not None else None)
        )
        feat_list, lin_list, t_grid, curves, ses = _pivot_profiles(df, req_feats, req_lins)
        t_min, t_max = float(t_grid[0]), float(t_grid[-1])
        win = _validate_window(window, t_min, t_max)
        scores = _score_features(feat_list, curves, t_grid, win)
        if features is None:
            cap = min(int(n_top), 6) if mode == "curves" else int(n_top)
            feat_list = sorted(feat_list, key=lambda f: scores[f], reverse=True)[:cap]
            if defer_se and feat_list:
                df_se = _compute_lineage_profiles(
                    data, features=feat_list, return_se=True, **prof_kw
                )
                _, _, _, curves, ses = _pivot_profiles(df_se, feat_list, req_lins)

    is_unit = abs(t_min) < 1e-9 and abs(t_max - 1.0) < 1e-9
    default_xlabel = "Normalized lineage pseudotime" if is_unit else "Pseudotime"

    # ------------------------------------------------------------------
    # Mode 1: Trajectory curves (+ optional SE ribbons)
    # ------------------------------------------------------------------
    if mode == "curves":
        palette = _resolve_lineage_palette(lin_list, cmap, lineage_colors)
        n_f = len(feat_list)
        if ax is not None:
            if n_f != 1:
                raise ValueError(
                    f"Passing ax= is supported only for a single feature, got {n_f} features."
                )
            owns_fig = False
            fig = ax.get_figure()
            axes_list = [ax]
            ncols_eff, nrows = 1, 1
        else:
            owns_fig = True
            ncols_eff = min(n_f, int(ncols))
            nrows = math.ceil(n_f / ncols_eff)
            fsize = figsize or (3.2 * ncols_eff, 2.6 * nrows)
            fig, axes_grid = plt.subplots(nrows, ncols_eff, figsize=fsize, squeeze=False)
            axes_list = list(axes_grid.ravel())

        for idx, feat in enumerate(feat_list):
            ax_i = axes_list[idx]
            c_mat = curves[feat]
            se_mat = ses[feat] if (want_se and ses is not None and feat in ses) else None
            nonneg = bool(np.nanmin(c_mat) >= -1e-12)

            if win is not None and show_window:
                ax_i.axvspan(win[0], win[1], color="#E2E8F0", alpha=0.35, lw=0, zorder=0)
                for bound in win:
                    ax_i.axvline(bound, color="#64748B", ls="--", lw=0.9, zorder=1)

            for li, lin in enumerate(lin_list):
                col = palette[lin]
                yv = c_mat[li]
                if se_mat is not None:
                    se_v = se_mat[li]
                    lo = yv - float(ci) * se_v
                    if nonneg:
                        lo = np.maximum(lo, 0.0)
                    hi = yv + float(ci) * se_v
                    ax_i.fill_between(t_grid, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
                ax_i.plot(
                    t_grid,
                    yv,
                    color=col,
                    lw=1.7,
                    label=lin if idx == 0 else None,
                    zorder=3,
                )

            ax_i.set_xlim(t_min, t_max)
            if nonneg:
                ymax = float(np.nanmax(c_mat))
                if se_mat is not None:
                    ymax = max(ymax, float(np.nanmax(c_mat + float(ci) * se_mat)))
                ax_i.set_ylim(0.0, max(ymax * 1.12, 1e-3))
            ax_i.spines["top"].set_visible(False)
            ax_i.spines["right"].set_visible(False)
            ax_i.set_title(title if (n_f == 1 and title is not None) else feat)

            row_i, col_i = divmod(idx, ncols_eff)
            if row_i == nrows - 1 or (idx + ncols_eff >= n_f):
                ax_i.set_xlabel(xlabel if xlabel is not None else default_xlabel)
            if col_i == 0:
                ax_i.set_ylabel(ylabel if ylabel is not None else "Profile")
            if idx == 0 and len(lin_list) > 1:
                ax_i.legend(frameon=False)

        if owns_fig:
            for extra_ax in axes_list[n_f:]:
                extra_ax.set_visible(False)
            if title is not None and n_f > 1:
                fig.suptitle(title)

        ret_axes = axes_list[0] if n_f == 1 else tuple(axes_list[:n_f])
        return _finish_plot(fig, ret_axes, owns_fig=owns_fig, save=save, show=show)

    # ------------------------------------------------------------------
    # Mode 2: Multi-lineage cascade heatmap
    # ------------------------------------------------------------------
    raw_cat = np.vstack([curves[f].reshape(-1) for f in feat_list])
    scaled_mat, vmin, vmax, default_cb_label = _scale_cascade_rows(raw_cat, scale)
    perm = _order_cascade_rows(scaled_mat, t_grid, len(lin_list), order)
    scaled_mat = scaled_mat[perm]
    ordered_feats = [feat_list[i] for i in perm]

    hm_cmap = cmap or ("RdBu_r" if scale.lower() == "zscore" else "cividis")
    owns_fig = ax is None
    if owns_fig:
        h_auto = max(2.6, 0.24 * len(ordered_feats) + 1.1)
        w_auto = max(4.6, 1.85 * len(lin_list) + 1.6)
        fig, ax = plt.subplots(figsize=figsize or (w_auto, h_auto))
    else:
        fig = ax.get_figure()

    im = ax.imshow(
        scaled_mat,
        aspect="auto",
        cmap=hm_cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    n_k = len(t_grid)
    n_lin = len(lin_list)
    for li in range(1, n_lin):
        ax.axvline(li * n_k - 0.5, color="#FFFFFF", lw=1.3, zorder=4)

    if win is not None and show_window and t_max > t_min:
        f_lo = (win[0] - t_min) / (t_max - t_min) * (n_k - 1)
        f_hi = (win[1] - t_min) / (t_max - t_min) * (n_k - 1)
        for li in range(n_lin):
            for off in (f_lo, f_hi):
                ax.axvline(li * n_k + off, color="#FFFFFF", ls="--", lw=0.85, alpha=0.85, zorder=4)

    hdr_trans = ax.get_xaxis_transform()
    for li, lin in enumerate(lin_list):
        x_mid = (li + 0.5) * n_k - 0.5
        ax.text(
            x_mid,
            1.02,
            lin,
            transform=hdr_trans,
            ha="center",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )

    pad_idx = max(1, round(0.05 * n_k))
    xticks: list[int] = []
    xtick_labels: list[str] = []
    lo_lbl = "0" if is_unit else f"{t_min:.2g}"
    hi_lbl = "1" if is_unit else f"{t_max:.2g}"
    for li in range(n_lin):
        xticks.extend([li * n_k + pad_idx, (li + 1) * n_k - 1 - pad_idx])
        xtick_labels.extend([lo_lbl, hi_lbl])
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlabel(xlabel if xlabel is not None else default_xlabel)

    ax.set_yticks(np.arange(len(ordered_feats)))
    if show_scores and n_lin >= 2:
        ylabels = [f"{f} ({scores[f]:.2f})" for f in ordered_feats]
    else:
        ylabels = ordered_feats
    ax.set_yticklabels(ylabels)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title, pad=20)

    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    if vmin is not None and vmax is not None and scale.lower() in ("max", "minmax") and vmin == 0.0:
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["0", "1"])
    cb.set_label(default_cb_label)

    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)
