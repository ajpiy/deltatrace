"""Trajectory plots: velocity, pseudotime, and sampled endpoints."""

from __future__ import annotations

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from ..tl.qrotg import CellGraph
from ..utils import _PKG_DIR, _resolve_basis, _resolve_graph, _suffix

_ENDPOINT_CLASSES = ("source", "intermediate", "sink")


class _PlotResult(tuple):
    """A (fig, ax) tuple that forwards attribute access to ``ax``."""

    def __new__(cls, fig, ax):
        return super().__new__(cls, (fig, ax))

    def __getnewargs__(self):
        return tuple(self)

    @property
    def fig(self):
        return self[0]

    @property
    def ax(self):
        return self[1]

    def __getattr__(self, name):
        return getattr(self[1], name)


def _root_fig(ax):
    """Walk up from a SubFigure to the owning root Figure."""
    fig = ax.get_figure()
    while not hasattr(fig, "savefig"):
        fig = fig.figure
    return fig


def _require_uns(adata, key: str, key_added: str | None, produced_by: str):
    """Fetch ``adata.uns[key]`` or raise a clear ValueError naming the ``tl`` function."""
    value = adata.uns.get(key)
    if value is None:
        raise ValueError(
            f"No data in adata.uns['{key}']: run deltatrace.tl.{produced_by}()"
            + (f" with key_added={key_added!r}" if key_added else "")
            + " first."
        )
    return value


def _default_grid_basis(adata, sfx: str = "", *, fallback_obsm: bool = False) -> str | None:
    """Read default embedding basis from ``uns['dt_grid<sfx>']`` (with optional obsm fallback)."""
    grid = adata.uns.get(f"dt_grid{sfx}")
    if isinstance(grid, dict) and grid.get("basis"):
        return str(grid["basis"])
    if fallback_obsm:
        return next(
            (b for b in ("spatial", "umap") if f"X_{b}" in adata.obsm or b in adata.obsm),
            None,
        )
    return None


def _finish_plot(
    fig,
    ax_or_axes,
    *,
    owns_fig: bool = False,
    save: str | None = None,
    show: bool = False,
):
    """Apply tight layout when needed, optional save, show, or return ``_PlotResult``."""
    if owns_fig and not fig.get_constrained_layout():
        fig.tight_layout()
    if save:
        ref_ax = ax_or_axes[0] if isinstance(ax_or_axes, tuple) else ax_or_axes
        _root_fig(ref_ax).savefig(save, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
        return None
    return _PlotResult(fig, ax_or_axes)


def _auto_size(n_obs: int) -> float:
    """Scanpy default marker area (``120000 / n_obs``)."""
    return 120000.0 / max(int(n_obs), 1)


def _draw_edges(ax, coords, edges, alpha, width, color="gray", zorder=1):
    """Draw graph edges as a LineCollection."""
    from matplotlib.collections import LineCollection

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if edges.shape[0] == 0:
        return None
    segs = np.stack((coords[edges[:, 0]], coords[edges[:, 1]]), axis=1)
    lc = LineCollection(segs, colors=color, alpha=alpha, linewidths=width, zorder=zorder)
    ax.add_collection(lc)
    return lc


def _warn_if_scanpy_resolves_basis_differently(adata, basis):
    """Warn if both ``X_<basis>`` and ``<basis>`` exist in obsm with differing arrays."""
    x_key, bare = f"X_{basis}", str(basis)
    if x_key in adata.obsm and bare in adata.obsm:
        a, b = np.asarray(adata.obsm[x_key]), np.asarray(adata.obsm[bare])
        if a.shape != b.shape or not np.array_equal(a, b):
            warnings.warn(
                f"obsm[{x_key!r}] and obsm[{bare!r}] differ, and the velocity grid uses "
                f"{x_key!r}. Pass basis={x_key!r} to scanpy too.",
                UserWarning,
                stacklevel=3,
            )


def _scatter_values(
    ax, coords, values, *, cmap, vmin, vmax, size, na_color, zorder=2, **kwargs
):
    """Scatter cells colored by ``values``, drawing non-finite values underneath in ``na_color``."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        ax.scatter(
            coords[:, 0], coords[:, 1], c=na_color, s=size,
            edgecolors="none", zorder=zorder - 0.5, **kwargs,
        )
        return None
    if finite.all():
        x, y, c_vals, s = coords[:, 0], coords[:, 1], values, size
    else:
        o = np.argsort(finite, kind="stable")
        x, y, c_vals = coords[o, 0], coords[o, 1], values[o]
        s = np.asarray(size)[o] if np.ndim(size) > 0 else size
    return ax.scatter(
        x,
        y,
        c=c_vals,
        cmap=mpl.colormaps.get_cmap(cmap).with_extremes(bad=na_color),
        vmin=vmin,
        vmax=vmax,
        s=s,
        edgecolors="none",
        zorder=zorder,
        plotnonfinite=True,
        **kwargs,
    )


def _draw_velocity(
    ax,
    adata,
    grid,
    *,
    kind,
    coord_scale,
    arrow_scale,
    arrow_width,
    stream_density,
    stream_linewidth,
    stream_arrowsize,
    raw_subsample,
    raw_seed,
    color,
    alpha,
    zorder,
    key_added,
):
    """Render quiver, streamline, or raw cell velocity arrows onto ``ax``."""
    quiver_kw = dict(
        color=color,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=arrow_width,
        headwidth=3.5,
        headlength=5,
        alpha=alpha,
        zorder=zorder,
    )
    if kind in ("quiver", "stream"):
        Xg, Yg = grid["Xg"] * coord_scale, grid["Yg"] * coord_scale
        U, V = grid["U"] * coord_scale, grid["V"] * coord_scale
        m = grid["mask"]
        if kind == "quiver":
            ax.quiver(Xg[m], Yg[m], arrow_scale * U[m], arrow_scale * V[m], **quiver_kw)
        else:
            ax.streamplot(
                Xg[0, :],
                Yg[:, 0],
                np.where(m, U, np.nan),
                np.where(m, V, np.nan),
                density=stream_density,
                color=color,
                linewidth=stream_linewidth,
                arrowsize=stream_arrowsize,
                zorder=zorder,
            )
    else:
        raw = _require_uns(
            adata, f"dt_raw_arrows{_suffix(key_added)}", key_added, "compute_velocity_grid"
        )
        idx = np.where(raw["mask"])[0]
        if raw_subsample is not None:
            rng = np.random.default_rng(raw_seed)
            n_keep = (
                int(raw_subsample * len(idx))
                if isinstance(raw_subsample, float)
                else int(raw_subsample)
            )
            idx = rng.choice(idx, size=min(n_keep, len(idx)), replace=False)
        ax.quiver(
            raw["X"][idx] * coord_scale,
            raw["Y"][idx] * coord_scale,
            arrow_scale * raw["U"][idx] * coord_scale,
            arrow_scale * raw["V"][idx] * coord_scale,
            **quiver_kw,
        )


def velocity(
    adata,
    basis: str | None = None,
    *,
    ax=None,
    kind: str = "quiver",
    coord_scale: float = 1.0,
    arrow_scale: float = 1.0,
    arrow_width: float = 0.005,
    stream_density: float = 1.5,
    stream_linewidth: float = 1.0,
    stream_arrowsize: float = 1.0,
    raw_subsample=None,
    raw_seed: int | None = None,
    color: str = "black",
    alpha: float = 0.9,
    zorder: float = 4,
    key_added: str | None = None,
    save: str | None = None,
    show: bool = False,
) -> tuple | None:
    """Draw the velocity vector field computed by :func:`deltatrace.tl.compute_velocity_grid`.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData with velocity vectors in ``uns["dt_grid"]``.
    basis : str, optional
        Embedding name checked against the stored velocity grid basis.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw onto (creates a new figure when ``None``).
    kind : {"quiver", "stream", "raw"}, default "quiver"
        Vector rendering style: regular grid arrows, streamlines, or per-cell arrows.
    coord_scale : float, default 1.0
        Multiplicative coordinate scale factor.
    arrow_scale : float, default 1.0
        Arrow length multiplier for ``"quiver"`` and ``"raw"`` modes.
    arrow_width : float, default 0.005
        Shaft width for ``"quiver"`` and ``"raw"`` arrows.
    stream_density : float, default 1.5
        Streamline density when ``kind="stream"``.
    stream_linewidth : float, default 1.0
        Streamline width multiplier when ``kind="stream"``.
    stream_arrowsize : float, default 1.0
        Streamline arrowhead size when ``kind="stream"``.
    raw_subsample : int or float, optional
        Subsample count or fraction in ``(0, 1]`` when ``kind="raw"``.
    raw_seed : int, optional
        Random seed for ``raw_subsample``.
    color : str, default "black"
        Arrow/streamline color.
    alpha : float, default 0.9
        Vector opacity.
    zorder : float, default 4
        Matplotlib drawing order.
    key_added : str, optional
        Namespace suffix matching :func:`deltatrace.tl.compute_velocity_grid`.
    save : str, optional
        Output file path to save the figure at 300 DPI.
    show : bool, default False
        If ``True``, calls :func:`matplotlib.pyplot.show` and returns ``None``.

    Returns
    -------
    tuple of (Figure, Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    if kind not in ("quiver", "stream", "raw"):
        raise ValueError(f"kind must be 'quiver', 'stream' or 'raw'; got {kind!r}")

    sfx = _suffix(key_added)
    grid_key = f"dt_grid{sfx}"
    grid = _require_uns(adata, grid_key, key_added, "compute_velocity_grid")
    grid_basis = str(grid["basis"])
    if basis is not None and str(basis) not in (grid_basis, f"X_{grid_basis}"):
        raise ValueError(
            f"The velocity grid was computed on basis={grid_basis!r}, not {basis!r}: run "
            f"tl.compute_velocity_grid(adata, basis={basis!r}) first."
        )

    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(constrained_layout=True)
        ax.set_aspect("equal")
        ax.axis("off")
    else:
        fig = ax.get_figure()
        if str(basis) != f"X_{grid_basis}":
            _warn_if_scanpy_resolves_basis_differently(adata, grid_basis)

    _draw_velocity(
        ax,
        adata,
        grid,
        kind=kind,
        coord_scale=coord_scale,
        arrow_scale=arrow_scale,
        arrow_width=arrow_width,
        stream_density=stream_density,
        stream_linewidth=stream_linewidth,
        stream_arrowsize=stream_arrowsize,
        raw_subsample=raw_subsample,
        raw_seed=raw_seed,
        color=color,
        alpha=alpha,
        zorder=zorder,
        key_added=key_added,
    )

    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)


def pseudotime(
    adata,
    basis: str | None = None,
    coord_scale: float = 1.0,
    cmap: str = "coolwarm",
    arrows: str = "quiver",
    arrow_scale: float = 1.0,
    arrow_width: float = 0.005,
    stream_density: float = 1.5,
    stream_linewidth: float = 1.0,
    stream_arrowsize: float = 1.0,
    raw_subsample=None,
    raw_seed: int | None = None,
    node_size: float | None = None,
    show_edges: bool = False,
    edge_alpha: float = 0.15,
    edge_width: float = 0.3,
    ax=None,
    save: str | None = None,
    show: bool = True,
    key_added: str | None = None,
    *,
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    na_color: str = "lightgray",
    title: str | None = None,
) -> tuple | None:
    """Scatter cells colored by pseudotime, with optional velocity vector overlay.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding ``obs["pseudotime"]`` and (when ``arrows != "none"``) ``uns["dt_grid"]``.
    basis : str, optional
        2D embedding in ``adata.obsm`` (defaults to ``uns["dt_grid"]["basis"]``).
    coord_scale : float, default 1.0
        Multiplicative scale factor applied to 2D coordinates.
    cmap : str, default "coolwarm"
        Colormap for continuous pseudotime values.
    arrows : {"quiver", "stream", "raw", "none"}, default "quiver"
        Velocity overlay style, or ``"none"`` for scatter only.
    arrow_scale : float, default 1.0
        Arrow length multiplier.
    arrow_width : float, default 0.005
        Quiver arrow shaft width.
    stream_density : float, default 1.5
        Streamline density when ``arrows="stream"``.
    stream_linewidth : float, default 1.0
        Streamline width multiplier when ``arrows="stream"``.
    stream_arrowsize : float, default 1.0
        Streamline arrowhead size when ``arrows="stream"``.
    raw_subsample : int or float, optional
        Subsample count or fraction when ``arrows="raw"``.
    raw_seed : int, optional
        Random seed for ``raw_subsample``.
    node_size : float, optional
        Marker area in points squared (defaults to ``120000 / n_obs``).
    show_edges : bool, default False
        Whether to draw underlying transport graph edges beneath cells.
    edge_alpha : float, default 0.15
        Edge opacity when ``show_edges=True``.
    edge_width : float, default 0.3
        Edge linewidth when ``show_edges=True``.
    ax : matplotlib.axes.Axes, optional
        Target axes (creates a new figure when ``None``).
    save : str, optional
        File path to save the figure.
    show : bool, default True
        If ``True``, displays the plot and returns ``None``.
    key_added : str, optional
        Namespace suffix matching :func:`deltatrace.tl.trajectory`.
    vmin, vmax : float or None, default (0.0, 1.0)
        Color scale bounds for pseudotime.
    colorbar : bool, default True
        Whether to attach a pseudotime colorbar.
    colorbar_label : str, optional
        Label drawn alongside the colorbar.
    na_color : str, default "lightgray"
        Color for cells with ``NaN`` pseudotime.
    title : str, optional
        Axes title.

    Returns
    -------
    tuple of (Figure, Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    if arrows not in ("quiver", "stream", "raw", "none"):
        raise ValueError(
            f"arrows must be 'quiver', 'stream', 'raw', or 'none'; got {arrows!r}"
        )

    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(constrained_layout=True)
    else:
        fig = ax.get_figure()

    sfx = _suffix(key_added)
    grid_key = f"dt_grid{sfx}"
    if basis is None:
        basis = _require_uns(adata, grid_key, key_added, "compute_velocity_grid")["basis"]
    coords = np.asarray(_resolve_basis(adata, basis), float) * coord_scale
    pt = adata.obs[f"pseudotime{sfx}"].to_numpy(dtype=float)
    size = _auto_size(adata.n_obs) if node_size is None else node_size
    scat = _scatter_values(
        ax, coords, pt, cmap=cmap, vmin=vmin, vmax=vmax, size=size, na_color=na_color, zorder=2
    )
    ax.axis("off")

    if show_edges:
        grid = _require_uns(adata, grid_key, key_added, "compute_velocity_grid")
        _draw_edges(ax, coords, grid.get("edges", []), edge_alpha, edge_width)

    if arrows != "none":
        grid = _require_uns(adata, grid_key, key_added, "compute_velocity_grid")
        _draw_velocity(
            ax,
            adata,
            grid,
            kind=arrows,
            coord_scale=coord_scale,
            arrow_scale=arrow_scale,
            arrow_width=arrow_width,
            stream_density=stream_density,
            stream_linewidth=stream_linewidth,
            stream_arrowsize=stream_arrowsize,
            raw_subsample=raw_subsample,
            raw_seed=raw_seed,
            color="black",
            alpha=0.9,
            zorder=4,
            key_added=key_added,
        )

    if colorbar and scat is not None:
        cb = fig.colorbar(scat, ax=ax, shrink=0.7, pad=0.02)
        if colorbar_label:
            cb.set_label(colorbar_label)

    ax.set_aspect("equal")
    if title is not None:
        ax.set_title(title)

    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)


def endpoints(
    adata,
    graph_result: dict,
    basis: str | None = None,
    coord_scale: float = 1.0,
    graph: str | None = None,
    source_color: str = "#3B4CC0",
    sink_color: str = "#B40426",
    bg_color: str = "lightgray",
    node_size_endpoint: float = 60,
    node_size_other: float | None = 10,
    show_edges: bool = True,
    edge_alpha: float = 0.15,
    edge_width: float = 0.3,
    title: str | None = None,
    save: str | None = None,
    show: bool = True,
    ax=None,
    *,
    legend: bool = True,
) -> tuple | None:
    """Highlight sampled source and sink endpoint cells on an embedding.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object used to sample endpoints.
    graph_result : dict
        Dictionary returned by :func:`deltatrace.tl.endpoints` (or ``res["endpoints"]``
        from :func:`deltatrace.tl.trajectory`).
    basis : str, optional
        2D embedding in ``adata.obsm`` (auto-detects ``"spatial"`` or ``"umap"``).
    coord_scale : float, default 1.0
        Multiplicative coordinate scale factor.
    graph : str, optional
        Graph name for title/edge lookup (defaults to ``graph_result["G"].graph_name``).
    source_color : str, default "#3B4CC0"
        Color for sampled source cells.
    sink_color : str, default "#B40426"
        Color for sampled sink cells.
    bg_color : str, default "lightgray"
        Color for unsampled intermediate cells.
    node_size_endpoint : float, default 60
        Marker area for sampled source/sink cells.
    node_size_other : float or None, default 10
        Marker area for intermediate cells (``None`` uses ``120000 / n_obs``).
    show_edges : bool, default True
        Whether to draw graph edges underneath the cells.
    edge_alpha : float, default 0.15
        Graph edge opacity.
    edge_width : float, default 0.3
        Graph edge linewidth.
    title : str, optional
        Axes title (defaults to ``"Endpoints: <graph>"``).
    save : str, optional
        File path to save the figure.
    show : bool, default True
        If ``True``, displays the plot and returns ``None``.
    ax : matplotlib.axes.Axes, optional
        Target axes.
    legend : bool, default True
        Whether to draw an endpoint class legend.

    Returns
    -------
    tuple of (Figure, Axes) or None
        ``(fig, ax)`` when ``show=False``, otherwise ``None``.
    """
    from matplotlib.lines import Line2D

    G_res = graph_result.get("G")
    if graph is None and isinstance(G_res, CellGraph):
        graph = G_res.graph_name
    graph = _resolve_graph(adata, graph)

    G = graph_result["G"]
    source_idx = np.asarray(graph_result["source_indices"], dtype=np.int64)
    sink_idx = np.asarray(graph_result["sink_indices"], dtype=np.int64)

    if basis is None:
        basis = _default_grid_basis(adata, fallback_obsm=True)
    try:
        if basis is None:
            raise KeyError("no embedding")
        coords = np.asarray(_resolve_basis(adata, basis), float) * coord_scale
    except KeyError:
        warnings.warn(
            f"No embedding {basis!r} in obsm: using a spring layout, which is slow on "
            "large data. Pass basis= to choose an embedding.",
            UserWarning,
            skip_file_prefixes=(_PKG_DIR,),
        )
        G_nx = G.to_networkx() if isinstance(G, CellGraph) else G
        pos = nx.spring_layout(G_nx.to_undirected(), seed=42)
        coords = np.array([pos[i] for i in range(adata.n_obs)]) * coord_scale

    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(constrained_layout=True)
    else:
        fig = ax.get_figure()

    ep_class = np.full(adata.n_obs, "intermediate", dtype=object)
    ep_class[source_idx] = "source"
    ep_class[sink_idx] = "sink"
    class_colors = {"source": source_color, "intermediate": bg_color, "sink": sink_color}
    size_other = _auto_size(adata.n_obs) if node_size_other is None else node_size_other

    inter = np.flatnonzero(ep_class == "intermediate")
    if inter.size:
        ax.scatter(
            coords[inter, 0], coords[inter, 1], c=bg_color, s=size_other,
            edgecolors="none", zorder=2,
        )

    for idx, color in ((source_idx, source_color), (sink_idx, sink_color)):
        if idx.size:
            ax.scatter(
                coords[idx, 0], coords[idx, 1], c=color, s=node_size_endpoint,
                alpha=0.9, zorder=3, edgecolors="none",
            )

    if show_edges:
        edges = G.edge_array if isinstance(G, CellGraph) else np.array(list(G.edges()))
        _draw_edges(ax, coords, edges, edge_alpha, edge_width)

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title if title is not None else f"Endpoints: {graph}")

    if legend:
        present = [c for c in _ENDPOINT_CLASSES if (ep_class == c).any()]
        ax.legend(
            [
                Line2D([], [], marker="o", linestyle="", color=class_colors[c], label=c)
                for c in present
            ],
            present,
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
            borderaxespad=0,
            framealpha=0.6,
        )

    return _finish_plot(fig, ax, owns_fig=owns_fig, save=save, show=show)
