"""Lineage and coarse-grained cluster trajectory plots."""

from __future__ import annotations

import itertools

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon

from ..utils import _resolve_basis, _suffix
from .trajectory import _auto_size, _default_grid_basis, _finish_plot, _require_uns

_OKABE_ITO = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00",
    "#CC79A7", "#56B4E9", "#F0E442", "#000000",
)


def _resolve_lineage_palette(
    names: list[str],
    cmap: str | None,
    lineage_colors: dict | None,
) -> dict:
    """Build a categorical or continuous lineage-to-color mapping."""
    scheme = cmap or ("okabe_ito" if len(names) <= len(_OKABE_ITO) else "tab20")
    if scheme == "okabe_ito":
        if len(names) <= len(_OKABE_ITO):
            palette: dict = dict(zip(names, _OKABE_ITO, strict=False))
        else:
            palette = dict(zip(names, itertools.cycle(mpl.colormaps["tab20"].colors)))
    elif hasattr(mpl.colormaps[scheme], "colors"):
        palette = dict(zip(names, itertools.cycle(mpl.colormaps[scheme].colors)))
    else:
        palette = {
            n: mpl.colormaps[scheme](i / max(len(names) - 1, 1))
            for i, n in enumerate(names)
        }
    if lineage_colors:
        str_map = {str(k): v for k, v in lineage_colors.items()}
        unknown = [k for k in str_map if k not in names]
        if unknown:
            raise ValueError(
                f"lineage_colors names {unknown} which are not plotted lineages; "
                f"available: {names}"
            )
        palette.update(str_map)
    return palette


def lineages(
    adata,
    basis: str | None = None,
    lineage_colors: dict | None = None,
    key_added: str | None = None,
    cmap: str = "okabe_ito",
    unassigned_color: str = "lightgray",
    confidence_alpha: bool = True,
    alpha_range: tuple = (0.25, 1.0),
    coord_scale: float = 1.0,
    node_size: float | None = None,
    unassigned_size: float | None = None,
    legend: bool = True,
    title: str | None = None,
    ax=None,
    save: str | None = None,
    show: bool = True,
) -> tuple | None:
    """Scatter cells colored by their committed terminal lineage.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData populated by :func:`deltatrace.tl.lineages`.
    basis : str, optional
        2D embedding in ``adata.obsm`` (defaults to ``uns["dt_grid"]["basis"]``).
    lineage_colors : dict, optional
        Custom ``{lineage_name: color}`` mapping overriding ``cmap``.
    key_added : str, optional
        Namespace suffix matching :func:`deltatrace.tl.lineages`.
    cmap : str, default "okabe_ito"
        Categorical palette name (defaults to colorblind-safe Okabe-Ito up to 8 lineages).
    unassigned_color : str, default "lightgray"
        Marker color for cells with ``obs["lineage"] == "unassigned"``.
    confidence_alpha : bool, default True
        Modulate point opacity by ``obs["lineage_confidence"]`` across ``alpha_range``.
    alpha_range : tuple of (float, float), default (0.25, 1.0)
        Minimum and maximum marker opacity when ``confidence_alpha=True``.
    coord_scale : float, default 1.0
        Multiplicative coordinate scale factor.
    node_size : float, optional
        Marker area for assigned cells (defaults to ``120000 / n_obs``).
    unassigned_size : float, optional
        Marker area for unassigned cells (defaults to ``node_size``).
    legend : bool, default True
        Whether to show the lineage legend.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Target axes.
    save : str, optional
        File path to save the figure.
    show : bool, default True
        If ``True``, displays the plot and returns ``None``.

    Returns
    -------
    tuple of (Figure, Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    sfx = _suffix(key_added)
    lin_key, conf_key = f"lineage{sfx}", f"lineage_confidence{sfx}"
    if lin_key not in adata.obs:
        raise KeyError(
            f"obs['{lin_key}'] not found: run deltatrace.tl.lineages"
            + (f" with key_added={key_added!r}" if key_added else "")
            + " first."
        )
    names = [str(n) for n in adata.uns[f"path_lineages{sfx}"]]

    if basis is None:
        basis = _default_grid_basis(adata, sfx)
        if basis is None:
            raise KeyError(
                "basis is None and no uns['dt_grid'] to read it from: pass basis= "
                "explicitly (e.g. basis='spatial')."
            )
    coords = _resolve_basis(adata, basis) * coord_scale

    palette = _resolve_lineage_palette(names, cmap, lineage_colors)

    lab = adata.obs[lin_key].astype(str).to_numpy()
    if confidence_alpha and conf_key in adata.obs:
        conf = adata.obs[conf_key].to_numpy(float)
        lo, hi = alpha_range
        finite = np.isfinite(conf)
        span = (np.nanmax(conf[finite]) - np.nanmin(conf[finite])) if finite.any() else 0.0
        if span > 0:
            a = lo + (conf - np.nanmin(conf[finite])) / span * (hi - lo)
        else:
            a = np.full(conf.shape, hi)
        alpha_vec = np.where(finite, a, lo)
    else:
        alpha_vec = np.full(lab.shape, alpha_range[1], dtype=float)

    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(constrained_layout=True)
    else:
        fig = ax.get_figure()

    if node_size is None:
        node_size = _auto_size(adata.n_obs)

    un = lab == "unassigned"
    if un.any():
        ax.scatter(
            coords[un, 0],
            coords[un, 1],
            c=unassigned_color,
            s=unassigned_size if unassigned_size is not None else node_size,
            edgecolors="none",
            zorder=1,
        )
    drawn = []
    for name in names:
        m = lab == name
        if not m.any():
            continue
        ax.scatter(
            coords[m, 0],
            coords[m, 1],
            color=palette[name],
            s=node_size,
            alpha=alpha_vec[m],
            edgecolors="none",
            zorder=2,
        )
        drawn.append(name)

    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    if legend and (drawn or un.any()):
        from matplotlib.lines import Line2D

        handles = [
            Line2D([], [], marker="o", linestyle="", color=palette[n], label=n)
            for n in drawn
        ]
        if un.any():
            handles.append(
                Line2D([], [], marker="o", linestyle="", color=unassigned_color, label="unassigned")
            )
        ax.legend(
            handles=handles,
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
            borderaxespad=0,
            framealpha=0.6,
        )

    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)


def _graph_layout(res, n, layout, seed, kwds=None):
    """Node positions from the cluster graph itself."""
    fns = {
        "kamada_kawai": nx.kamada_kawai_layout,
        "spring": nx.spring_layout,
        "fr": nx.spring_layout,
        "forceatlas2": getattr(nx, "forceatlas2_layout", None),
        "spectral": nx.spectral_layout,
        "circular": nx.circular_layout,
        "planar": nx.planar_layout,
        "shell": nx.shell_layout,
    }
    if layout not in ("dag", "subway", "pseudotime") and (
        layout not in fns or fns[layout] is None
    ):
        avail = [*sorted(k for k, v in fns.items() if v is not None), "dag", "subway", "pseudotime"]
        raise ValueError(f"layout must be one of {avail} or None, got {layout!r}")

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from((int(r.i), int(r.j)) for r in res["edges"].itertuples())

    if layout in ("dag", "subway", "pseudotime"):
        pt = np.asarray(res["cluster_pt"], float)
        if not np.isfinite(pt).any():
            raise ValueError(f"layout={layout!r} needs finite cluster_pt; none present.")
        lo, hi = np.nanmin(pt[np.isfinite(pt)]), np.nanmax(pt[np.isfinite(pt)])
        x = (pt - lo) / (hi - lo) if hi > lo else np.zeros_like(pt)
        x = np.where(np.isfinite(x), x, 0.0)
        pos = nx.kamada_kawai_layout(G)
        y = np.array([pos[i][1] for i in range(n)], float)

        if layout in ("dag", "subway"):
            min_y_dist = kwds.get("min_y_dist", 0.28) if kwds else 0.28
            dx_window = kwds.get("dx_window", 0.18) if kwds else 0.18
            for _ in range(80):
                moved = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if abs(x[i] - x[j]) < dx_window:
                            dy = y[j] - y[i]
                            dist_y = abs(dy)
                            if dist_y < min_y_dist:
                                overlap = (min_y_dist - dist_y) / 2.0
                                direction = 1.0 if dy >= 0 else -1.0
                                y[j] += direction * overlap
                                y[i] -= direction * overlap
                                moved = True
                if not moved:
                    break
            y -= (y.max() + y.min()) / 2.0

        return np.column_stack([x, y])

    fn = fns[layout]
    kw = dict(kwds or {})
    try:
        pos = fn(G, seed=seed, **kw)
    except TypeError:
        pos = fn(G, **kw)
    return np.array([pos[i] for i in range(n)], dtype=float)


def _span_norm(v, lo, hi):
    """Map values onto ``[lo, hi]``, centering constant inputs at the midpoint."""
    v = np.asarray(v, float)
    span = float(v.max() - v.min()) if v.size else 0.0
    if not np.isfinite(span) or span <= 1e-12:
        return np.full(v.shape, (lo + hi) / 2.0)
    return lo + (v - v.min()) / span * (hi - lo)


def _eval_bezier(
    p1: np.ndarray,
    p2: np.ndarray,
    curvature: float,
    n_points: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a quadratic Bezier curve between ``p1`` and ``p2``."""
    delta = p2 - p1
    dist = float(np.linalg.norm(delta))
    if dist < 1e-12:
        return np.tile(p1, (n_points, 1)), p1, np.array([1.0, 0.0]), np.array([0.0, 1.0])
    u = delta / dist
    n = np.array([-u[1], u[0]])
    c = 0.5 * (p1 + p2) + curvature * dist * n
    t = np.linspace(0.0, 1.0, n_points)[:, None]
    curve = (1.0 - t) ** 2 * p1 + 2.0 * (1.0 - t) * t * c + t**2 * p2
    apex = 0.25 * p1 + 0.5 * c + 0.25 * p2
    return curve, apex, u, n


def _render_cluster_graph(
    ax: plt.Axes,
    coords: np.ndarray,
    names: list[str],
    node_sizes: np.ndarray,
    node_colors,
    edges: pd.DataFrame,
    lws: np.ndarray,
    *,
    flag_flipped: bool,
    arrow_placement: str,
    arrow_size: float,
    edge_labels: bool | dict | None,
    node_pad: float,
) -> None:
    """Render cluster nodes, radius-clipped edges, and polygon arrowheads onto ``ax``."""
    n_nodes = len(names)
    if coords.ndim == 2 and coords.shape[0] > 0:
        dx = float(coords[:, 0].max() - coords[:, 0].min())
        dy = float(coords[:, 1].max() - coords[:, 1].min())
        span = max(dx, dy, 1e-4)
    else:
        span = 1.0

    med_s = float(np.median(node_sizes)) if node_sizes.size and float(np.median(node_sizes)) > 0 else 400.0
    radii = (0.080 * span) * np.sqrt(node_sizes / med_s)

    rows = list(edges.itertuples(index=False))
    pair_set = {(int(r.i), int(r.j)) for r in rows}
    bidir = {(u, v) for u, v in pair_set if u != v and (v, u) in pair_set}

    arrow_len = arrow_size * span
    arrow_w = arrow_len * 0.65
    edge_col = "gray"
    edge_alp = 0.65

    for idx, row in enumerate(rows):
        iu, iv = int(row.i), int(row.j)
        if not (0 <= iu < n_nodes and 0 <= iv < n_nodes):
            continue
        p1, p2 = coords[iu], coords[iv]
        delta = p2 - p1
        dist = float(np.linalg.norm(delta))
        if dist < 1e-12:
            continue

        r1, r2 = float(radii[iu]), float(radii[iv])
        lw = float(lws[idx])
        ls = "--" if (flag_flipped and row.flipped) else "-"

        if (iu, iv) not in bidir:
            u_dir = delta / dist
            n_dir = np.array([-u_dir[1], u_dir[0]])
            if arrow_placement == "terminal":
                arrow_tip = p2 - r2 * u_dir
                p_end = arrow_tip - arrow_len * u_dir
                p_start = p1 + 0.4 * r1 * u_dir
                cap, z_line, z_arr = "butt", 2, 4
                arrow_u = u_dir
                label_pos = 0.5 * (p_start + p_end)
            else:
                p_mid = 0.5 * (p1 + p2)
                p_start = p1 + r1 * u_dir
                p_end = p2 - r2 * u_dir
                cap, z_line, z_arr = "round", 1, 2
                arrow_tip = p_mid + 0.5 * arrow_len * u_dir
                arrow_u = u_dir
                label_pos = p_mid + 0.05 * span * n_dir

            ax.plot(
                [p_start[0], p_end[0]],
                [p_start[1], p_end[1]],
                color=edge_col,
                lw=lw,
                linestyle=ls,
                alpha=edge_alp,
                zorder=z_line,
                solid_capstyle=cap,
            )
        else:
            curve_pts, apex, u_tan, n_tan = _eval_bezier(p1, p2, 0.20, n_points=50)
            valid = (np.linalg.norm(curve_pts - p1, axis=1) >= r1 * 0.4) & (
                np.linalg.norm(curve_pts - p2, axis=1) >= r2
            )
            fc = curve_pts[valid] if valid.sum() >= 2 else curve_pts
            z_line, z_arr = 2, 4
            if arrow_placement == "terminal":
                end_t = fc[-1] - fc[-2]
                end_len = float(np.linalg.norm(end_t))
                plot_fc = fc[:-1]
                arrow_tip = fc[-1]
                arrow_u = end_t / end_len if end_len > 1e-12 else u_tan
                label_pos = apex
            else:
                plot_fc = fc
                arrow_tip = apex + 0.5 * arrow_len * u_tan
                arrow_u = u_tan
                label_pos = apex + 0.05 * span * n_tan

            ax.plot(
                plot_fc[:, 0],
                plot_fc[:, 1],
                color=edge_col,
                lw=lw,
                linestyle=ls,
                alpha=edge_alp,
                zorder=z_line,
            )

        n_perp = np.array([-arrow_u[1], arrow_u[0]])
        p_base = arrow_tip - arrow_len * arrow_u
        ax.add_patch(
            Polygon(
                np.array([arrow_tip, p_base + 0.5 * arrow_w * n_perp, p_base - 0.5 * arrow_w * n_perp]),
                closed=True,
                facecolor=edge_col,
                edgecolor=edge_col,
                alpha=edge_alp,
                zorder=z_arr,
            )
        )

        lbl = None
        if edge_labels is True:
            lbl = f"{float(row.weight):.2f}"
        elif isinstance(edge_labels, dict):
            lbl = edge_labels.get((names[iu], names[iv]))
        if lbl is not None:
            ax.text(
                label_pos[0],
                label_pos[1],
                lbl,
                ha="center",
                va="center",
                fontsize=5.8,
                fontweight="bold",
                color="#1E293B",
                bbox=dict(
                    boxstyle="round,pad=0.15,rounding_size=0.12",
                    facecolor="#FFFFFF",
                    edgecolor=edge_col,
                    linewidth=0.75,
                    alpha=0.96,
                ),
                zorder=5,
            )

    for i in range(n_nodes):
        ax.add_patch(
            Circle(
                (coords[i, 0], coords[i, 1]),
                radius=float(radii[i]),
                facecolor=node_colors[i],
                edgecolor="#334155",
                linewidth=1.2,
                alpha=0.95,
                zorder=3,
            )
        )
        ax.text(
            coords[i, 0],
            coords[i, 1],
            names[i],
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#000000",
            zorder=6,
        )

    pad = (node_pad + 0.08) * span
    ax.set_xlim(coords[:, 0].min() - pad, coords[:, 0].max() + pad)
    ax.set_ylim(coords[:, 1].min() - pad, coords[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def cluster_trajectory(
    adata,
    basis: str | None = None,
    *,
    cluster_key: str = "clusters",
    key_added: str | None = None,
    color_by: str = "pseudotime",
    cmap: str = "coolwarm",
    edge_lw_range: tuple = (0.8, 4.0),
    node_size_range: tuple = (150, 1400),
    arrow_size: float = 0.04,
    node_pad: float = 0.15,
    flag_flipped: bool = True,
    layout: str | None = None,
    layout_seed: int = 0,
    layout_kwds: dict | None = None,
    edge_labels: bool | dict | None = None,
    arrow_placement: str = "midpoint",
    title: str | None = None,
    save: str | None = None,
    show: bool = True,
    ax=None,
) -> tuple | None:
    """Draw the coarse-grained cluster trajectory graph directed by net transport.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData populated by :func:`deltatrace.tl.cluster_trajectory`.
    basis : str, optional
        2D embedding in ``adata.obsm`` used for cluster-median node positions when
        ``layout=None``.
    cluster_key : str, default "clusters"
        Cluster column in ``adata.obs`` matching the stored cluster trajectory.
    key_added : str, optional
        Namespace suffix matching :func:`deltatrace.tl.cluster_trajectory`.
    color_by : {"pseudotime", "cluster"}, default "pseudotime"
        Color cluster nodes by median pseudotime or ``adata.uns["<cluster_key>_colors"]``.
    cmap : str, default "coolwarm"
        Colormap used when ``color_by="pseudotime"``.
    edge_lw_range : tuple of (float, float), default (0.8, 4.0)
        Linewidth range scaled linearly across net edge flux weights.
    node_size_range : tuple of (float, float), default (150, 1400)
        Node size range scaled across cluster flow throughput.
    arrow_size : float, default 0.04
        Arrowhead length as a fraction of the coordinate span.
    node_pad : float, default 0.15
        Fractional axes margin around node centers.
    flag_flipped : bool, default True
        Render cycle-flipped edges with dashed lines.
    layout : str, optional
        Abstract graph layout (e.g. ``"dag"``, ``"subway"``, ``"kamada_kawai"``,
        ``"spring"``) instead of embedding medians.
    layout_seed : int, default 0
        Random seed for stochastic NetworkX layouts.
    layout_kwds : dict, optional
        Extra keyword arguments forwarded to the layout routine.
    edge_labels : bool or dict, optional
        Pass ``True`` to annotate edges with net flux weights, or a ``{(src, dst): label}`` dict.
    arrow_placement : {"midpoint", "terminal"}, default "midpoint"
        Position of arrowheads along directed edges.
    title : str, optional
        Axes title.
    save : str, optional
        File path to save the figure.
    show : bool, default True
        If ``True``, displays the plot and returns ``None``.
    ax : matplotlib.axes.Axes, optional
        Target axes.

    Returns
    -------
    tuple of (Figure, Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    import matplotlib.colors as mcolors

    sfx = _suffix(key_added)
    if color_by not in ("pseudotime", "cluster"):
        raise ValueError(f"color_by must be 'pseudotime' or 'cluster', got {color_by!r}.")
    if arrow_placement not in ("midpoint", "terminal"):
        raise ValueError(
            f"arrow_placement must be 'midpoint' or 'terminal', got {arrow_placement!r}."
        )
    res = _require_uns(adata, f"dt_cluster_trajectory{sfx}", key_added, "cluster_trajectory")

    coords = None
    if layout is None:
        if basis is None:
            basis = _default_grid_basis(adata, sfx)
            if basis is None:
                raise ValueError(
                    f"basis is None and uns['dt_grid{sfx}'] records none: pass basis= "
                    "(e.g. 'umap') or layout=."
                )
        coords = np.asarray(_resolve_basis(adata, basis), float)

    graph_key = res.get("cluster_key")
    if graph_key is not None and str(graph_key) != str(cluster_key):
        raise ValueError(
            f"cluster_key={cluster_key!r}, but the cluster trajectory was computed on "
            f"{str(graph_key)!r}: pass cluster_key={str(graph_key)!r}, or rerun "
            f"tl.cluster_trajectory on {cluster_key!r}."
        )

    names = [str(c) for c in res["names"]]
    col_obs = adata.obs[cluster_key]
    present = {str(c) for c in col_obs.unique()}
    missing = [n for n in names if n not in present]
    if missing:
        raise ValueError(
            f"The cluster trajectory's clusters {missing[:5]} are not in "
            f"obs['{cluster_key}']: pass the cluster_key it was computed on, or rerun "
            "tl.cluster_trajectory."
        )

    if layout is None:
        labels = col_obs.astype(str).to_numpy()
        node_pos = (
            pd.DataFrame(coords).groupby(labels, sort=False).median().loc[names].to_numpy()
        )
    else:
        node_pos = _graph_layout(res, len(names), layout, layout_seed, layout_kwds)

    node_sizes = _span_norm(res["throughput"], *node_size_range)

    pt_vals = np.asarray(res["cluster_pt"], float)
    cmap_fn = mpl.colormaps[cmap]
    if color_by == "cluster" and f"{cluster_key}_colors" in adata.uns:
        cluster_col = adata.obs[cluster_key]
        if hasattr(cluster_col, "cat"):
            cats = list(cluster_col.cat.categories)
            c_colors = list(adata.uns[f"{cluster_key}_colors"])
            cat_to_col = {cat: c_colors[i] for i, cat in enumerate(cats) if i < len(c_colors)}
            node_colors = [cat_to_col.get(str(n), "lightgray") for n in names]
        else:
            node_colors = ["lightgray"] * len(names)
    elif np.isfinite(pt_vals).any():
        finite = pt_vals[np.isfinite(pt_vals)]
        norm = mcolors.Normalize(vmin=float(finite.min()), vmax=float(finite.max()))
        node_colors = cmap_fn.with_extremes(bad="lightgray")(norm(np.ma.masked_invalid(pt_vals)))
    else:
        node_colors = ["lightgray"] * len(names)

    edges = res["edges"]
    lws = _span_norm(edges["weight"].to_numpy(float), *edge_lw_range)

    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    _render_cluster_graph(
        ax,
        node_pos,
        names,
        node_sizes,
        node_colors,
        edges,
        lws,
        flag_flipped=flag_flipped,
        arrow_placement=arrow_placement,
        arrow_size=arrow_size,
        edge_labels=edge_labels,
        node_pad=node_pad,
    )

    if title:
        ax.set_title(title)
    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)
