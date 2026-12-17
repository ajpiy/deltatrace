"""Endpoint sampling, 2D velocity grid interpolation, and the top-level trajectory pipeline."""

from __future__ import annotations

import hashlib
import math
import random as _random
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

from .. import utils
from ..utils import (
    _PKG_DIR,
    _as_labels,
    _check_labels,
    _resolve_basis,
    _resolve_graph,
    _suffix,
)
from .lineages import _check_terminal_cut, lineages, suggest_omega, terminality
from .qrotg import _build_cell_graph, _validate_tau, qrotg


# ---------------------------------------------------------------------------
# tl.endpoints
# ---------------------------------------------------------------------------
def _cluster_rng(seed, role, cluster) -> _random.Random:
    """Fresh random stream keyed by (seed, role, cluster), independent of draw order."""
    key = f"{seed}|{role}|{cluster}".encode()
    return _random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


@utils.stage("sampling source and sink endpoints")
def endpoints(
    adata,
    source_clusters,
    sink_clusters=None,
    p_end: float = 0.15,
    *,
    p_basis: str = "cluster",
    alloc_power: float = 1.0,
    sampling_mode: str | dict[str, str] = "centered",
    directed_metric: str = "cost",
    cluster_key: str = "clusters",
    graph: str | None = None,
    seed: int = 42,
    verbose: int | bool = 1,
) -> dict:
    """Sample source and sink cells and construct the flow demand vector for QROT.

    Extracts the largest connected component (LCC) of the specified graph,
    samples representative cells from declared source and sink clusters according
    to `p_end` and `p_basis`, and sets up the balanced flow demand:

        f[source] = -1 / n_source
        f[sink]   = +1 / n_sink

    Also annotates `adata.obs["endpoint_<graph>"]` with categorical labels
    (``"source"``, ``"intermediate"``, ``"sink"``).

    Parameters
    ----------
    adata : anndata.AnnData or str
        AnnData with an integrated or expression neighbor graph in ``.obsp`` (or path
        to an ``.h5ad`` file).
    source_clusters : str or sequence of str
        Progenitor cluster label(s) in ``adata.obs[cluster_key]``.
    sink_clusters : str or sequence of str, optional
        Terminal cluster label(s). If ``None``, runs in source-only mode where every
        non-source LCC cell receives uniform absorbing sink demand.
    p_end : float, default 0.15
        Fraction of cells sampled as endpoints (per cluster when ``p_basis="cluster"``,
        or of the LCC when ``p_basis="lcc"``).
    p_basis : {"cluster", "lcc"}, default "cluster"
        Pool over which ``p_end`` is measured.
    alloc_power : float, default 1.0
        Exponent in ``[0, 1]`` reallocating endpoint quotas across unequal clusters
        when ``p_basis="cluster"`` (``1.0`` proportional, ``0.0`` equal split).
    sampling_mode : {"centered", "random", "directed"} or dict, default "centered"
        Strategy for picking cells within each endpoint cluster, or a
        ``{"source": ..., "sink": ...}`` dictionary.
    directed_metric : {"cost", "hops"}, default "cost"
        Graph metric used when ``sampling_mode`` uses ``"centered"`` or ``"directed"``.
    cluster_key : str, default "clusters"
        Column in ``adata.obs`` containing cluster annotations.
    graph : str, optional
        Graph name to build on (e.g. ``"intr"`` or ``"expr"``). Auto-resolved if unique.
    seed : int, default 42
        Random seed for reproducible endpoint sampling.
    verbose : int or bool, default 1
        Verbosity level.

    Returns
    -------
    dict
        Problem dictionary passed to :func:`deltatrace.tl.qrotg`, containing ``"G"``
        (:class:`~deltatrace.tl.CellGraph`), ``"cost_vec"``, ``"f"``,
        ``"source_cells"``, ``"sink_cells"``, ``"source_indices"``, ``"sink_indices"``,
        ``"disconnected_info"``, and ``"sink_cluster_map"``.
    """
    import scanpy as sc

    if isinstance(adata, str):
        adata = sc.read_h5ad(adata)

    if seed is None:
        seed = _random.Random().randrange(2**32)
        utils.detail(f"seed=None: drew {seed}")

    valid_source = {"random", "centered"}
    valid_sink = {"random", "centered", "directed"}
    if isinstance(sampling_mode, str):
        if sampling_mode == "directed":
            source_mode, sink_mode = "centered", "directed"
        elif sampling_mode in ("random", "centered"):
            source_mode = sink_mode = sampling_mode
        else:
            raise ValueError(f"Unknown sampling_mode: {sampling_mode!r}")
    elif isinstance(sampling_mode, dict):
        unknown = set(sampling_mode) - {"source", "sink"}
        if unknown:
            raise ValueError(
                f"sampling_mode dict keys must be 'source' and/or 'sink', got {sorted(unknown)}."
            )
        source_mode = sampling_mode.get("source", "centered")
        sink_mode = sampling_mode.get("sink", "centered")
    else:
        raise TypeError(
            f"sampling_mode must be str or dict, got {type(sampling_mode).__name__}"
        )
    if source_mode not in valid_source:
        raise ValueError(
            f"Invalid source sampling mode: {source_mode!r}. "
            f"Source supports {valid_source} only ('directed' is sink-only)."
        )
    if sink_mode not in valid_sink:
        raise ValueError(
            f"Invalid sink sampling mode: {sink_mode!r}. Must be one of {valid_sink}."
        )
    if directed_metric not in ("cost", "hops"):
        raise ValueError(
            f"Invalid directed_metric: {directed_metric!r}. Must be 'cost' or 'hops'."
        )
    hop_metric = directed_metric == "hops"

    if p_basis not in ("lcc", "cluster"):
        raise ValueError(f"p_basis must be 'lcc' or 'cluster', got {p_basis!r}.")

    if (
        isinstance(alloc_power, bool)
        or not isinstance(alloc_power, (int, float, np.integer, np.floating))
        or not 0.0 <= float(alloc_power) <= 1.0
    ):
        raise ValueError(
            f"alloc_power must be a number in [0, 1] (0 = equal split, 1 = proportional), "
            f"got {alloc_power!r}."
        )
    alloc_power = float(alloc_power)

    source_clusters = _as_labels(source_clusters, "source_clusters")
    if sink_clusters is not None:
        sink_clusters = _as_labels(sink_clusters, "sink_clusters")
    _check_labels(
        adata, cluster_key, source_clusters=source_clusters, sink_clusters=sink_clusters
    )

    graph = _resolve_graph(adata, graph)

    G_full = _build_cell_graph(adata, graph=graph)
    idx_to_name = G_full.graph["idx_to_name"]
    cost_csr = G_full.cost
    n_nodes = G_full.n

    utils.detail(f"Full graph: {n_nodes} nodes, {G_full.m} directed edges")

    n_comp, comp_labels = csg.connected_components(cost_csr, directed=False)
    G_full._comp_labels = comp_labels
    comp_sizes = np.bincount(comp_labels, minlength=n_comp)
    lcc_mask = comp_labels == comp_sizes.argmax()
    n_lcc = int(lcc_mask.sum())
    disconnected_indices = np.flatnonzero(~lcc_mask).tolist()

    utils.detail(
        f"LCC: {n_lcc} nodes, "
        f"{len(disconnected_indices)} disconnected, "
        f"{n_comp} components"
    )

    disconnected_info = {
        "indices": disconnected_indices,
        "names": [idx_to_name[i] for i in disconnected_indices],
        "component_sizes": sorted(comp_sizes.tolist(), reverse=True),
    }

    lab_name = adata.obs[cluster_key].astype(str).to_numpy()

    def _get_eligible(clusters):
        out = {}
        for c in clusters:
            m = lab_name == c
            idxs = np.flatnonzero(lcc_mask & m).tolist()
            out[c] = idxs
            if utils.wants_detail():
                utils.detail(f"cluster '{c}': {int(m.sum())} total, {len(idxs)} in LCC")
        return out

    utils.detail("source eligibility:")
    elig_source = _get_eligible(source_clusters)
    if sink_clusters is not None:
        utils.detail("sink eligibility:")
        elig_sink = _get_eligible(sink_clusters)
    else:
        elig_sink = {}

    def _split_quota(role, N, clusters):
        base = N // len(clusters)
        rem = N % len(clusters)
        shuffled = sorted(clusters)
        _cluster_rng(seed, "quota", role).shuffle(shuffled)
        quotas = {c: base for c in clusters}
        for c in shuffled[:rem]:
            quotas[c] += 1
        return quotas

    def _pool_quota(role, clusters, elig):
        pools = {}
        for c in clusters:
            pool = len(elig.get(c, []))
            if pool == 0:
                raise ValueError(
                    f"{role} cluster '{c}': none of its {int((lab_name == c).sum())} cells "
                    f"are in the largest connected component of the '{graph}' graph. "
                    "Drop the cluster, or raise p_keep in pp.integrate."
                )
            pools[c] = pool
        proportional = {
            c: min(max(1, int(np.round(p_end * p))), p) for c, p in pools.items()
        }
        if alloc_power == 1.0:
            return proportional
        budget = sum(proportional.values())
        weights = {c: float(p) ** alloc_power for c, p in pools.items()}
        w_total = sum(weights.values())
        exact = {c: budget * w / w_total for c, w in weights.items()}
        quotas = {c: math.floor(v) for c, v in exact.items()}
        names = list(pools)
        order = sorted(names, key=lambda c: (-(exact[c] - math.floor(exact[c])), c))
        for i in range(budget - sum(quotas.values())):
            quotas[order[i % len(order)]] += 1
        return {c: min(max(1, quotas[c]), pools[c]) for c in names}

    if p_basis == "lcc":
        N = max(1, int(np.round(p_end * n_lcc)))
        src_quotas = _split_quota("source", N, source_clusters)
        snk_quotas = {} if sink_clusters is None else _split_quota("sink", N, sink_clusters)
        utils.detail(f"\nN per group: {N} (p_end={p_end}, LCC={n_lcc})")
        for role, quotas, elig in (
            ("source", src_quotas, elig_source),
            ("sink", snk_quotas, elig_sink),
        ):
            for c, q in quotas.items():
                pool = len(elig.get(c, []))
                if not 0 < pool < q:
                    continue
                quotas[c] = pool
                warnings.warn(
                    f"p_end={p_end} asks {role} cluster {c!r} for {q} cells, but only "
                    f"{pool} are in the largest connected component; sampling all {pool}, "
                    "so the source and sink totals no longer match. Lower p_end to "
                    f"{p_end * pool / q:.3g}, or pass p_basis='cluster'.",
                    UserWarning,
                    skip_file_prefixes=(_PKG_DIR,),
                )
        for role, quotas in (("source", src_quotas), ("sink", snk_quotas)):
            empty = [c for c, q in quotas.items() if q == 0]
            if empty:
                warnings.warn(
                    f"p_end={p_end} gives {N} {role} cell(s) for {len(quotas)} {role} "
                    f"clusters, so {empty} get none"
                    + (" and will have empty lineages" if role == "sink" else "")
                    + f". Raise p_end to at least {len(quotas) / n_lcc:.3g}, or pass "
                    "p_basis='cluster'.",
                    UserWarning,
                    skip_file_prefixes=(_PKG_DIR,),
                )
    else:
        src_quotas = _pool_quota("Source", source_clusters, elig_source)
        snk_quotas = (
            {} if sink_clusters is None else _pool_quota("Sink", sink_clusters, elig_sink)
        )
        utils.detail(
            f"\nper-cluster quotas (p_end={p_end} of each role's own pool, "
            f"alloc_power={alloc_power})"
        )
    utils.detail(f"Source quotas: {src_quotas}")
    utils.detail(f"Sink quotas: {snk_quotas}")

    for role, quotas, elig in (
        ("Source", src_quotas, elig_source),
        ("Sink", snk_quotas, elig_sink),
    ):
        for c, q in quotas.items():
            if q == 0:
                continue
            pool = elig.get(c, [])
            if len(pool) < q:
                raise ValueError(
                    f"{role} cluster '{c}' needs {q} cells, but only {len(pool)} of its "
                    f"{int((lab_name == c).sum())} are in the largest connected component of "
                    f"the '{graph}' graph. Lower p_end, or raise p_keep in pp.integrate."
                )

    def _medoid(eligible, rng):
        eligible = list(eligible)
        if len(eligible) <= 1:
            return eligible[0]
        cells = eligible
        if len(eligible) > 400:
            cells = sorted(rng.sample(eligible, 400))
        idx = np.asarray(cells, dtype=np.int64)
        sub = np.vstack(
            [
                csg.dijkstra(
                    cost_csr, directed=True, indices=idx[s : s + 50], unweighted=hop_metric
                )[:, idx]
                for s in range(0, idx.size, 50)
            ]
        )
        sub[~np.isfinite(sub)] = 1e9
        return int(idx[int(np.argmin(sub.sum(axis=1)))])

    def _degree_center(eligible):
        eligible = list(eligible)
        if len(eligible) <= 1:
            return eligible[0]
        idx = np.asarray(eligible, dtype=np.int64)
        in_pool = np.zeros(n_nodes, dtype=bool)
        in_pool[idx] = True
        R = cost_csr[idx]
        owner = np.repeat(np.arange(idx.size), np.diff(R.indptr))
        counts = np.bincount(owner, weights=in_pool[R.indices], minlength=idx.size)
        return eligible[int(np.argmax(counts))]

    def _sssp(src):
        return csg.dijkstra(cost_csr, directed=True, indices=int(src), unweighted=hop_metric)

    def _sssp_within(eligible, center, unweighted):
        idx = np.asarray(eligible, dtype=np.int64)
        sub = cost_csr[idx][:, idx]
        at = int(np.searchsorted(idx, center))
        return csg.dijkstra(sub, directed=True, indices=at, unweighted=unweighted)

    geodesic_cache = {}

    def _source_geodesics(centers):
        key = tuple(centers)
        if key not in geodesic_cache:
            geodesic_cache[key] = csg.dijkstra(
                cost_csr,
                directed=True,
                indices=np.asarray(centers, dtype=np.int64),
                unweighted=hop_metric,
            )
        return geodesic_cache[key]

    def _find_sink_anchor(eligible, sink_center, source_centers, core_quantile=0.90):
        if not source_centers:
            return sink_center
        idx = np.asarray(eligible, dtype=np.int64)
        dm = _sssp(sink_center)[idx]
        finite = dm[np.isfinite(dm)]
        if not finite.size:
            return sink_center
        in_core = dm <= np.quantile(finite, core_quantile)
        if not in_core.any():
            in_core[:] = True
        core_pos = np.flatnonzero(in_core)
        nearest = _source_geodesics(source_centers)[:, idx[core_pos]].min(axis=0)
        return eligible[int(core_pos[int(np.argmax(nearest))])]

    def _sample_shells(eligible, quota, rng, center, unweighted):
        d = _sssp_within(eligible, center, unweighted=unweighted)
        shells = {}
        for n, dn in zip(eligible, d.tolist(), strict=True):
            shells.setdefault(dn, []).append(n)
        out = []
        for dist in sorted(shells.keys()):
            shell = shells[dist]
            rng.shuffle(shell)
            out.extend(shell[: quota - len(out)])
            if len(out) >= quota:
                break
        return out[:quota], center

    source_cells_idx = []
    source_centers = []
    need_src_centers = sink_mode == "directed"
    for c, q in src_quotas.items():
        if q == 0:
            continue
        pool = elig_source[c]
        rng = _cluster_rng(seed, "source", c)
        if source_mode == "random":
            sampled = rng.sample(pool, q)
            if need_src_centers:
                source_centers.append(_degree_center(pool))
        else:
            center = _degree_center(pool)
            sampled, center = _sample_shells(pool, q, rng, center, unweighted=True)
            source_centers.append(center)
            utils.detail(f"Source center for '{c}': {idx_to_name[center]}")
        source_cells_idx.extend(sampled)

    sink_cells_idx = []
    sink_cluster_map = {}
    for c, q in snk_quotas.items():
        if q == 0:
            continue
        pool = elig_sink[c]
        rng = _cluster_rng(seed, "sink", c)
        if sink_mode == "random":
            sampled = rng.sample(pool, q)
        elif sink_mode == "centered":
            center = _medoid(pool, rng)
            sampled, center = _sample_shells(pool, q, rng, center, unweighted=hop_metric)
            utils.detail(f"Sink center for '{c}': {idx_to_name[center]}")
        else:
            sink_center = _medoid(pool, rng)
            anchor = _find_sink_anchor(pool, sink_center, source_centers)
            sampled, _ = _sample_shells(pool, q, rng, anchor, unweighted=hop_metric)
            utils.detail(f"Sink anchor for '{c}': {idx_to_name[anchor]}")
        sink_cells_idx.extend(sampled)
        for idx in sampled:
            sink_cluster_map[idx] = c

    source_names = [idx_to_name[i] for i in source_cells_idx]
    sink_names = [idx_to_name[i] for i in sink_cells_idx]

    utils.detail(
        f"\nSampled {len(source_cells_idx)} source cells, "
        f"{len(sink_cells_idx)} sink cells"
    )

    c = G_full.cost_vec.copy()
    f = np.zeros(n_nodes, dtype=np.float64)
    f[source_cells_idx] = -1.0 / len(source_cells_idx)
    if sink_clusters is not None:
        overlap = sorted(set(source_cells_idx) & set(sink_cells_idx))
        if overlap:
            per_cluster = {
                c: sum(1 for i in overlap if sink_cluster_map[i] == c)
                for c in sorted({sink_cluster_map[i] for i in overlap})
            }
            raise ValueError(
                f"{len(overlap)} cell(s) sampled as both a source and a sink, by cluster "
                f"{per_cluster}. Name each cluster in one role only, or lower p_end."
            )
        f[sink_cells_idx] = 1.0 / len(sink_cells_idx)
        assert abs(f.sum()) < 1e-10, f"Flow imbalance: {f.sum()}"
    else:
        rest = np.flatnonzero(lcc_mask & ~np.isin(lab_name, source_clusters))
        if rest.size == 0:
            raise ValueError(
                "Source-only endpoints: no non-source cells in the LCC to absorb flow."
            )
        f[rest] = 1.0 / rest.size
        f[rest] -= f.sum() / rest.size
        utils.detail(
            f"source-only diffuse demand: {len(source_cells_idx)} source cells emit, "
            f"{rest.size} absorb"
        )

    G_full.graph["source_indices"] = source_cells_idx
    G_full.graph["sink_indices"] = sink_cells_idx
    G_full.graph["source_names"] = source_names
    G_full.graph["sink_names"] = sink_names
    G_full.graph["disconnected_info"] = disconnected_info

    ep_class = np.full(adata.n_obs, "intermediate", dtype=object)
    ep_class[np.asarray(source_cells_idx, dtype=np.int64)] = "source"
    ep_class[np.asarray(sink_cells_idx, dtype=np.int64)] = "sink"
    adata.obs[f"endpoint_{graph}"] = pd.Categorical(
        ep_class, categories=["source", "intermediate", "sink"]
    )
    adata.uns[f"endpoint_{graph}_colors"] = ["#3B4CC0", "lightgray", "#B40426"]

    return {
        "G": G_full,
        "cost_vec": c,
        "f": f,
        "source_cells": source_names,
        "sink_cells": sink_names,
        "source_indices": source_cells_idx,
        "sink_indices": sink_cells_idx,
        "disconnected_info": disconnected_info,
        "sink_cluster_map": sink_cluster_map,
    }


# ---------------------------------------------------------------------------
# tl.compute_velocity_grid
# ---------------------------------------------------------------------------
@utils.stage("building the velocity grid")
def compute_velocity_grid(
    adata,
    basis: str = "umap",
    grid_size: tuple = (25, 25),
    k: int = 25,
    sigma: float | None = None,
    data_radius_factor: float = 0.7,
    mag_transform: str = "log1p",
    transform_scale: float | None = None,
    clip_quantile: float = 0.99,
    edge_threshold: float = 0,
    verbose: int | bool = 1,
    flow_key: str | None = None,
    key_added: str | None = None,
) -> None:
    """Project cellular transport flows onto a regular 2D velocity grid.

    Writes smoothed grid vectors into ``adata.uns["dt_grid"]`` and per-cell net flow
    vectors into ``adata.uns["dt_raw_arrows"]`` for visualization with
    :func:`deltatrace.pl.pseudotime` and :func:`deltatrace.pl.velocity`.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData holding solved flow in ``uns[flow_key]`` and 2D coordinates in ``obsm``.
    basis : str, default "umap"
        Embedding key in ``adata.obsm`` (e.g. ``"spatial"`` or ``"umap"``).
    grid_size : tuple of (int, int), default (25, 25)
        Number of grid points ``(nx, ny)`` along horizontal and vertical axes.
    k : int, default 25
        Number of nearest cells queried per grid point for Gaussian smoothing.
    sigma : float, optional
        Gaussian kernel bandwidth in embedding units. Defaults to ``0.8`` grid spacings.
    data_radius_factor : float, default 0.7
        Grid points farther than ``data_radius_factor * sigma`` from any cell are masked.
    mag_transform : {"log1p", "asinh", "none"}, default "log1p"
        Nonlinear magnitude compression applied to display arrow lengths.
    transform_scale : float, optional
        Reference scale for ``mag_transform`` (defaults to the 80th percentile of
        positive magnitudes).
    clip_quantile : float, default 0.99
        Upper quantile cap on transformed vector magnitudes (``None`` disables clipping).
    edge_threshold : float, default 0
        Minimum net edge flow magnitude required to contribute to node velocity vectors.
    verbose : int or bool, default 1
        Verbosity level.
    flow_key : str, optional
        Key in ``adata.uns`` holding solved QROT flow (defaults to ``"dt_flow"``).
    key_added : str, optional
        Namespace suffix for ``uns["dt_grid_<key_added>"]`` and ``uns["dt_raw_arrows_<key_added>"]``.

    Returns
    -------
    None
        Updates ``adata.uns`` in place.
    """
    from scipy.spatial import cKDTree

    sfx = _suffix(key_added)
    flow_key = flow_key or f"dt_flow{sfx}"

    flow = adata.uns.get(flow_key)
    if flow is None:
        raise ValueError(
            f"No flow data in adata.uns['{flow_key}']. Run dt.tl.qrotg() "
            f"(with the same key_added) first."
        )
    edges = flow["edges"]
    J = flow["J"]

    coords = _resolve_basis(adata, basis)
    if not isinstance(coords, np.ndarray):
        coords = np.asarray(coords, dtype=float)

    n = adata.n_obs
    J = np.asarray(J, dtype=float)
    nx_grid, ny_grid = grid_size

    node_vec = np.zeros((n, 2), dtype=float)
    edges_arr = np.asarray(edges, dtype=np.int64)
    if edges_arr.size:
        nz = J != 0.0
        if np.any(nz):
            u_arr, v_arr = edges_arr[:, 0], edges_arr[:, 1]
            u_nz, v_nz, j_nz = u_arr[nz], v_arr[nz], J[nz]
            Jmat = sp.csr_matrix((j_nz, (u_nz, v_nz)), shape=(n, n))
            has_u = np.zeros(n, dtype=bool)
            has_v = np.zeros(n, dtype=bool)
            has_u[u_nz] = True
            has_v[v_nz] = True
            # keep zero-flow reverse edges (v, u) of active (u, v) so downstream cells get inflow vectors
            cand = nz | (has_u[v_arr] & has_v[u_arr])
            u_c, v_c = u_arr[cand], v_arr[cand]
            net_c = J[cand] - np.asarray(Jmat[v_c, u_c]).ravel()
            act = np.abs(net_c) > edge_threshold if edge_threshold else net_c != 0.0
            if np.any(act):
                u_a, v_a, net_a = u_c[act], v_c[act], net_c[act]
                delta = (coords[v_a] - coords[u_a]).astype(np.float64)
                norm = np.linalg.norm(delta, axis=1, keepdims=True)
                unit = np.divide(delta, norm, out=np.zeros_like(delta), where=norm > 0)
                w = net_a[:, None] * unit
                node_vec = np.column_stack(
                    [np.bincount(u_a, weights=w[:, j], minlength=n) for j in (0, 1)]
                )

    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_edges = np.linspace(x_min, x_max, nx_grid + 1)
    y_edges = np.linspace(y_min, y_max, ny_grid + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    Xg, Yg = np.meshgrid(x_centers, y_centers)

    if sigma is None:
        sigma = 0.8 * np.hypot((x_max - x_min) / nx_grid, (y_max - y_min) / ny_grid)

    tree = cKDTree(coords)
    grid_pts = np.column_stack([Xg.ravel(), Yg.ravel()])
    k_eff = min(k, n)
    dists_flat, idxs_flat = tree.query(grid_pts, k=k_eff)
    if dists_flat.ndim == 1:
        dists_flat = dists_flat[:, None]
        idxs_flat = idxs_flat[:, None]

    within_flat = dists_flat[:, 0] <= data_radius_factor * sigma
    w_flat = np.exp(-(dists_flat**2) / (2 * sigma**2))
    U_flat = np.sum(w_flat * node_vec[idxs_flat, 0], axis=1)
    V_flat = np.sum(w_flat * node_vec[idxs_flat, 1], axis=1)
    W_flat = w_flat.sum(axis=1)

    mask_flat = (W_flat > 0) & within_flat
    U_flat = np.where(mask_flat, U_flat / np.maximum(W_flat, 1e-12), 0.0)
    V_flat = np.where(mask_flat, V_flat / np.maximum(W_flat, 1e-12), 0.0)

    U = U_flat.reshape(ny_grid, nx_grid)
    V = V_flat.reshape(ny_grid, nx_grid)
    mask = mask_flat.reshape(ny_grid, nx_grid)

    def _scale_magnitudes(mag_arr, valid_mask, ts_override):
        pos = mag_arr[valid_mask & (mag_arr > 0)]
        if pos.size == 0:
            return np.zeros_like(mag_arr), np.zeros_like(valid_mask, dtype=bool)
        ts = (
            max(float(ts_override), 1e-12)
            if ts_override is not None
            else max(float(np.quantile(pos, 0.80)), 1e-12)
        )
        if mag_transform == "asinh":
            mag_t = np.arcsinh(mag_arr / ts)
        elif mag_transform == "log1p":
            mag_t = np.log1p(mag_arr / ts)
        elif mag_transform == "none":
            mag_t = mag_arr.copy()
        else:
            raise ValueError("mag_transform must be 'asinh', 'log1p', or 'none'")
        if clip_quantile is not None:
            cap = max(float(np.quantile(mag_t[valid_mask & (mag_t > 0)], clip_quantile)), 1e-12)
            mag_t = np.minimum(mag_t, cap)
        return mag_t, valid_mask & (mag_arr > 0)

    mag = np.hypot(U, V)
    mag_t, dir_mask = _scale_magnitudes(mag, mask, transform_scale)
    U_plot = np.zeros_like(U)
    V_plot = np.zeros_like(V)
    if dir_mask.any():
        U_plot[dir_mask] = (U[dir_mask] / mag[dir_mask]) * mag_t[dir_mask]
        V_plot[dir_mask] = (V[dir_mask] / mag[dir_mask]) * mag_t[dir_mask]

    utils.detail(
        f"basis '{basis}', {nx_grid}x{ny_grid} grid, "
        f"{int(dir_mask.sum())} arrows from {len(J)} flow edges"
    )

    adata.uns[f"dt_grid{sfx}"] = {
        "Xg": Xg,
        "Yg": Yg,
        "U": U_plot,
        "V": V_plot,
        "mask": dir_mask,
        "basis": basis,
        "edges": edges_arr if edges_arr.size else np.empty((0, 2), dtype=np.int64),
    }

    raw_mag = np.linalg.norm(node_vec, axis=1)
    raw_valid = raw_mag > 0
    raw_mag_t, raw_dir = _scale_magnitudes(raw_mag, raw_valid, transform_scale)
    if raw_dir.any():
        raw_U = np.where(raw_dir, (node_vec[:, 0] / np.maximum(raw_mag, 1e-12)) * raw_mag_t, 0.0)
        raw_V = np.where(raw_dir, (node_vec[:, 1] / np.maximum(raw_mag, 1e-12)) * raw_mag_t, 0.0)
    else:
        raw_U = np.zeros(n)
        raw_V = np.zeros(n)

    adata.uns[f"dt_raw_arrows{sfx}"] = {
        "X": coords[:, 0],
        "Y": coords[:, 1],
        "U": raw_U,
        "V": raw_V,
        "mask": raw_valid,
        "basis": basis,
    }


# ---------------------------------------------------------------------------
# tl.trajectory
# ---------------------------------------------------------------------------
def _grid_unusable(adata, basis):
    """Reason ``obsm[basis]`` cannot carry the 2-D velocity grid, or None if usable."""
    try:
        X = np.asarray(_resolve_basis(adata, basis), dtype=float)
    except (TypeError, ValueError) as exc:
        return f"not numeric ({exc})"
    if X.ndim != 2 or X.shape != (adata.n_obs, 2):
        return f"of shape {X.shape}, not ({adata.n_obs}, 2)"
    if not np.isfinite(X).all():
        return "not finite everywhere"
    return None


def _velocity_basis(adata, basis):
    """Select and validate the 2-D embedding basis for the velocity grid before solving."""
    if basis is not None:
        why = _grid_unusable(adata, basis)
        if why:
            raise ValueError(
                f"obsm embedding {basis!r} is {why}; the velocity grid needs finite 2-D "
                f"coordinates. Pass another basis, or compute_velocity=False."
            )
        return basis
    skipped = []
    for cand in ("spatial", "umap"):
        if f"X_{cand}" not in adata.obsm and cand not in adata.obsm:
            continue
        why = _grid_unusable(adata, cand)
        if why is None:
            if skipped:
                warnings.warn(
                    f"Drawing the velocity grid on {cand!r}: obsm {skipped[0]} "
                    f"(pass basis= to choose explicitly).",
                    UserWarning,
                    skip_file_prefixes=(_PKG_DIR,),
                )
            return cand
        skipped.append(f"{cand!r} is {why}")
    if skipped:
        raise ValueError(
            f"No usable embedding for the velocity grid: obsm {'; '.join(skipped)}. Pass "
            f"basis=<a finite 2-D obsm embedding>, or compute_velocity=False."
        )
    raise KeyError(
        "No embedding for the velocity grid (no 'spatial' or 'X_umap' in obsm): pass "
        "basis=, or compute_velocity=False."
    )


class _TrajectoryResult(dict):
    """Return dictionary for :func:`trajectory`."""

    def __repr__(self):
        ep = self.get("endpoints") or {}
        n_src, n_snk = len(ep.get("source_cells", [])), len(ep.get("sink_cells", []))
        parts = [
            f"{n_src} source and {n_snk} sink cells"
            if n_snk
            else f"{n_src} source cells, every other cell absorbing"
        ]
        lin = self.get("lineages")
        if lin is not None:
            parts.append(f"lineages {list(lin.get('names', []))}")
        elif "terminality" in self:
            parts.append(
                f"no lineages assigned; terminality ranks {len(self['terminality'])} clusters"
            )
        return f"<trajectory result: {'; '.join(parts)}; keys {list(self)}>"


def _trajectory_graph(adata, graph):
    """Default to ``intr`` when present, otherwise auto-resolve the single stored graph."""
    if graph is not None:
        return graph
    if "neighbors_intr_distances" in adata.obsp:
        return "intr"
    graph = _resolve_graph(adata, None)
    utils.detail(f"graph=None: no 'intr' graph stored, running on '{graph}'")
    return graph


@utils.container()
def trajectory(
    adata,
    source_clusters,
    sink_clusters=None,
    *,
    cluster_key: str = "clusters",
    graph: str | None = None,
    reconnect_graph: str = "expr",
    basis: str | None = None,
    p_end: float = 0.15,
    p_basis: str = "cluster",
    alloc_power: float = 1.0,
    sampling_mode="centered",
    directed_metric: str = "cost",
    tau: float | str = "auto",
    seed: int = 42,
    edge_threshold: float = 0,
    compute_velocity: bool = True,
    omega_term: float | None = None,
    n_lineages: int | None = None,
    verbose: int | bool = 1,
    key_added: str | None = None,
) -> dict:
    """Execute the complete DeltaTrace trajectory inference pipeline in one call.

    Sequentially executes:
    1. :func:`deltatrace.tl.endpoints`: samples source and sink endpoint cells.
    2. :func:`deltatrace.tl.qrotg`: solves regularized transport and infers pseudotime.
    3. :func:`deltatrace.tl.compute_velocity_grid`: interpolates 2D velocity vectors (optional).
    4. :func:`deltatrace.tl.lineages`: computes absorbing Markov chain fate probabilities.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData carrying an integrated graph from :func:`deltatrace.pp.integrate`.
    source_clusters : str or sequence of str
        Progenitor cluster label(s) in ``adata.obs[cluster_key]``.
    sink_clusters : str or sequence of str, optional
        Terminal cluster label(s). Pass ``None`` for source-only terminal discovery.
    cluster_key : str, default "clusters"
        Column in ``adata.obs`` containing cluster annotations.
    graph : str, optional
        Graph to solve transport on (defaults to ``"intr"`` when present).
    reconnect_graph : str, default "expr"
        Auxiliary graph used to assign geodesic pseudotime to off-LCC cells.
    basis : str, optional
        2D embedding in ``adata.obsm`` for the velocity grid (auto-selects ``"spatial"``
        then ``"umap"`` when ``None``).
    p_end : float, default 0.15
        Endpoint sampling fraction passed to :func:`endpoints`.
    p_basis : {"cluster", "lcc"}, default "cluster"
        Quota pool passed to :func:`endpoints`.
    alloc_power : float, default 1.0
        Cluster-size allocation exponent in ``[0, 1]`` passed to :func:`endpoints`.
    sampling_mode : str or dict, default "centered"
        Endpoint cell selection mode passed to :func:`endpoints`.
    directed_metric : {"cost", "hops"}, default "cost"
        Distance metric for centered/directed endpoint selection.
    tau : float or "auto", default "auto"
        Quadratic regularization strength passed to :func:`qrotg`.
    seed : int, default 42
        Random seed for endpoint sampling.
    edge_threshold : float, default 0
        Minimum edge flow threshold for absorbing Markov chain construction.
    compute_velocity : bool, default True
        Whether to build the 2D velocity grid in ``adata.uns["dt_grid"]``.
    omega_term : float, optional
        Terminality score cutoff for source-only lineage assignment.
    n_lineages : int, optional
        Number of top terminal clusters to select in source-only mode.
    verbose : int or bool, default 1
        Verbosity level (0: silent, 1: stages, 2: detailed progress).
    key_added : str, optional
        Namespace suffix appended to all written ``obs``, ``obsm``, and ``uns`` keys.

    Returns
    -------
    dict
        Result dictionary with ``"endpoints"``, ``"lineages"`` (or ``None`` when
        ranking source-only terminals without a cut), and optional ``"terminality"``.
    """
    _check_terminal_cut(sink_clusters, omega_term, n_lineages)
    tau = _validate_tau(tau)
    if tau != "auto" and not (np.isfinite(tau) and tau > 0):
        raise ValueError(f"tau must be a positive finite number, got {tau!r}.")
    source_clusters = _as_labels(source_clusters, "source_clusters")
    if sink_clusters is not None:
        sink_clusters = _as_labels(sink_clusters, "sink_clusters")
    _check_labels(
        adata, cluster_key, source_clusters=source_clusters, sink_clusters=sink_clusters
    )
    graph = _trajectory_graph(adata, graph)
    if compute_velocity:
        basis = _velocity_basis(adata, basis)
    gr = endpoints(
        adata,
        source_clusters,
        sink_clusters,
        p_end=p_end,
        sampling_mode=sampling_mode,
        cluster_key=cluster_key,
        graph=graph,
        seed=seed,
        verbose=verbose,
        directed_metric=directed_metric,
        p_basis=p_basis,
        alloc_power=alloc_power,
    )
    qrotg(
        gr,
        adata=adata,
        tau=tau,
        reconnect=True,
        reconnect_graph=reconnect_graph,
        graph=graph,
        verbose=verbose,
        key_added=key_added,
    )
    if compute_velocity:
        compute_velocity_grid(adata, basis=basis, verbose=verbose, key_added=key_added)
    if sink_clusters is None and omega_term is None and n_lineages is None:
        rank = dict(
            cluster_key=cluster_key,
            source_clusters=source_clusters,
            edge_threshold=edge_threshold,
            key_added=key_added,
        )
        tab = terminality(adata, show=bool(utils.resolve(verbose) > 0), **rank)
        if len(tab) == 0:
            raise ValueError(
                "Source-only run: no cluster receives flow from another cluster, so there "
                "are no fates to rank. Check source_clusters and cluster_key."
            )
        omega, _ = suggest_omega(tab["term_score"].to_numpy())
        picked = [str(c) for c in tab.index[tab["term_score"] >= omega]]
        call = (
            f"dt.tl.lineages(adata=adata, source_clusters={[str(c) for c in source_clusters]}"
            + (f", cluster_key={cluster_key!r}" if cluster_key != "clusters" else "")
            + f", n_lineages={len(picked)}"
            + (f", key_added={key_added!r}" if key_added else "")
            + ")"
        )
        warnings.warn(
            f"Source-only run: no lineages assigned. Rerun with sink_clusters={picked}, or call {call} "
            "on this flow.",
            UserWarning,
            skip_file_prefixes=(_PKG_DIR,),
        )
        return _TrajectoryResult(endpoints=gr, lineages=None, terminality=tab)
    lin = lineages(
        adata,
        source_clusters,
        sink_clusters,
        cluster_key=cluster_key,
        omega_term=omega_term,
        n_lineages=n_lineages,
        edge_threshold=edge_threshold,
        verbose=verbose,
        key_added=key_added,
    )
    return _TrajectoryResult(endpoints=gr, lineages=lin)
