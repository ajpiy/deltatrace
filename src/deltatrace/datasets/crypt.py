"""Synthetic crypt tissue dataset whose two walls run the same maturation program."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

_CRYPT_PROGENITOR_END = 0.25
_CRYPT_FATE_START = 0.85
_CRYPT_FORK_SIZE = 0.7
_CRYPT_BASELINE = 0.2
_CRYPT_PROGRAM_NOISE = 0.5
_CRYPT_N_NOISE_GENES = 4
_CRYPT_N_COMPS = 4
_CRYPT_FALSE_FATE_AT = (0.55, 0.65)
_CRYPT_FALSE_FATE_AS = (1.0, 1.1)


def crypt(
    n: int = 150,
    *,
    seed: int = 15,
    lumen_width: float = 5.0,
    wall_height: float = 7.0,
    wall_thickness: float = 1.0,
    fork_start: float = 0.7,
    expr_noise: float = 0.04,
    false_fate: float = 0.0,
    n_neighbors: int = 20,
) -> tuple[ad.AnnData, ad.AnnData]:
    """Simulate a crypt-shaped tissue whose two walls run the same maturation program.

    ``n`` cells line a U, like a crypt in section: progenitors at the curved base, and
    two straight walls rising from it on either side of an empty lumen. A cell's stage
    ``t`` in ``[0, 1]`` is how far it sits along its own wall from the bottom of the U,
    and expression reads the stage out the same way on both walls (``stem`` falls,
    ``mature`` rises), so cells at the same height on opposite walls look alike. Only
    near the top do the walls diverge: from ``fork_start`` on, the left wall switches on
    ``marker_A`` and the right wall ``marker_B``. Expression is therefore a line with a
    short fork at its end (``obsm["X_expr2d"]``, a Y), and the tissue is a U
    (``obsm["spatial"]``).

    Clusters are cut from the stage: ``"progenitor"`` (``t < 0.25``, the base, shared by
    both walls), ``"transit"`` (one cluster spanning both walls, since expression cannot
    split it) and ``"fate_A"`` / ``"fate_B"`` (``t >= 0.85``, the top of the left / right
    wall). The returned expression object already carries a PCA and a kNN graph, so it
    can go straight into :func:`deltatrace.pp.integrate`, with ``["progenitor"]`` as the
    source and ``["fate_A", "fate_B"]`` as the sinks.

    Parameters
    ----------
    n : int, default 150
        Number of cells, at least 40.
    seed : int, default 15
        Random seed for placement jitter, expression noise, and cell order.
    lumen_width : float, default 5.0
        Gap between the inner faces of the two walls, in tissue units.
    wall_height : float, default 7.0
        Height of each straight wall above the curved base, in tissue units.
    wall_thickness : float, default 1.0
        Thickness of the cell layer, in tissue units.
    fork_start : float, default 0.7
        Stage from which the walls' expression diverges.
    expr_noise : float, default 0.04
        Standard deviation of Gaussian noise on the noise genes.
    false_fate : float, default 0.0
        Fraction of ``n`` placed as a ``"false_fate"`` decoy patch on the left wall.
    n_neighbors : int, default 20
        Neighbors for :func:`scanpy.pp.neighbors`.

    Returns
    -------
    adata : anndata.AnnData
        ``n`` cells by 8 non-negative genes, with ``obs["clusters"]``, ``obs["wall"]``,
        ``obs["true_time"]``, ``obs["true_fate"]``, ``obsm["spatial"]``,
        ``obsm["X_expr2d"]``, ``obsm["X_pca"]``, a ``"neighbors"`` graph,
        ``uns["story"]``, and ``uns["crypt"]``.
    adata_dist : anndata.AnnData
        Dense ``(n, n)`` pairwise tissue distance matrix labeled by ``adata.obs_names``.

    Examples
    --------
    >>> import deltatrace as dt
    >>> adata, adata_dist = dt.datasets.crypt(n=150, seed=42)
    >>> adata.shape
    (150, 8)
    >>> "spatial" in adata.obsm
    True
    """
    import scanpy as sc

    for name, value in (("n", n), ("n_neighbors", n_neighbors)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"crypt(): {name} must be an integer, got {value!r}.")
    if not 0.0 <= false_fate < 0.5:
        raise ValueError(f"crypt(): false_fate must lie in [0, 0.5), got {false_fate}.")
    n_false = max(3, round(false_fate * n)) if false_fate > 0 else 0
    n_line = n - n_false
    if n_line < 40:
        raise ValueError(
            f"crypt(): need at least 40 lineage cells to line both walls, got {n_line}."
        )
    if n_neighbors < 2:
        raise ValueError(f"crypt(): n_neighbors must be at least 2, got {n_neighbors}.")
    if not 0.0 <= fork_start <= 1.0:
        raise ValueError(f"crypt(): fork_start must lie in [0, 1], got {fork_start}.")
    if min(lumen_width, wall_height, wall_thickness) <= 0:
        raise ValueError("crypt(): lumen_width, wall_height and wall_thickness must be > 0.")
    if expr_noise < 0:
        raise ValueError(f"crypt(): expr_noise must be >= 0, got {expr_noise}.")
    if n_false and n < 150:
        warnings.warn(
            f"crypt(): with n={n} the false-fate patch is too small for 'intr' to cut it "
            "off; use n >= 150.",
            UserWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(seed)
    n_genes = 4 + _CRYPT_N_NOISE_GENES

    r_base = (lumen_width + wall_thickness) / 2
    base_len = np.pi * r_base / 2
    wall_len = base_len + wall_height
    n_left = n_line // 2
    side = np.r_[-np.ones(n_left), np.ones(n_line - n_left)]
    rank = np.r_[np.arange(n_left), np.arange(n_line - n_left)]
    per_wall = np.r_[np.full(n_left, n_left), np.full(n_line - n_left, n_line - n_left)]
    t = (rank + rng.uniform(0, 1, n_line)) / per_wall
    offset = rng.uniform(-wall_thickness / 2, wall_thickness / 2, n_line)
    noise = rng.normal(0, expr_noise, (n_line, n_genes))
    noise[:, :4] *= _CRYPT_PROGRAM_NOISE
    stage, program = t.copy(), side.copy()
    if n_false:
        t = np.r_[t, rng.uniform(*_CRYPT_FALSE_FATE_AT, n_false)]
        side = np.r_[side, -np.ones(n_false)]
        offset = np.r_[offset, rng.uniform(-wall_thickness / 2, wall_thickness / 2, n_false)]
        noise_false = rng.normal(0, expr_noise, (n_false, n_genes))
        noise_false[:, :4] *= _CRYPT_PROGRAM_NOISE
        noise = np.r_[noise, noise_false]
        stage = np.r_[stage, rng.uniform(*_CRYPT_FALSE_FATE_AS, n_false)]
        program = np.r_[program, np.ones(n_false)]
    is_false = np.r_[np.zeros(n_line, dtype=bool), np.ones(n_false, dtype=bool)]

    s = t * wall_len
    r_cell = r_base + offset
    theta = np.minimum(s / r_base, np.pi / 2)
    y0 = r_base + wall_thickness / 2
    coords = np.column_stack(
        [
            side * r_cell * np.sin(theta),
            np.where(s < base_len, y0 - r_cell * np.cos(theta), y0 + (s - base_len)),
        ]
    )

    if fork_start < 1.0:
        fork = _CRYPT_FORK_SIZE * np.clip((stage - fork_start) / (1.0 - fork_start), 0, None)
    else:
        fork = np.zeros(n)
    genes = np.column_stack(
        [
            1.0 - stage,
            stage,
            np.where(program < 0, fork, 0.0),
            np.where(program < 0, 0.0, fork),
            np.zeros((n, _CRYPT_N_NOISE_GENES)),
        ]
    )
    X = np.clip(genes + _CRYPT_BASELINE + noise, 0.0, None)

    left = side < 0
    base = ~is_false & (t < _CRYPT_PROGENITOR_END)
    top = np.where(left, "fate_A", "fate_B")
    clusters = np.where(
        is_false,
        "false_fate",
        np.where(base, "progenitor", np.where(t < _CRYPT_FATE_START, "transit", top)),
    )
    true_fate = np.where(is_false, "none", np.where(base, "source", top))
    wall = np.where(base, "base", np.where(left, "left", "right"))

    order = rng.permutation(n)
    obs = pd.DataFrame(
        {
            "clusters": pd.Categorical(
                clusters[order],
                categories=["progenitor", "transit", "fate_A", "fate_B"]
                + (["false_fate"] if n_false else []),
            ),
            "wall": pd.Categorical(wall[order], categories=["base", "left", "right"]),
            "true_time": np.where(is_false, np.nan, t)[order],
            "true_fate": pd.Categorical(
                true_fate[order],
                categories=["source", "fate_A", "fate_B"] + (["none"] if n_false else []),
            ),
        },
        index=[f"c{i}" for i in range(n)],
    )
    var = pd.DataFrame(
        index=["stem", "mature", "marker_A", "marker_B"]
        + [f"noise{i}" for i in range(_CRYPT_N_NOISE_GENES)]
    )
    X = X[order].astype(np.float32)
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = coords[order]
    Xd = X.astype(np.float64)
    adata.obsm["X_expr2d"] = np.column_stack([Xd[:, 3] - Xd[:, 2], (Xd[:, 1] - Xd[:, 0] + 1) / 2])
    adata.uns["story"] = {
        "source_clusters": ["progenitor"],
        "sink_clusters": ["fate_A", "fate_B"],
        "decoy_clusters": ["false_fate"] if n_false else [],
    }
    adata.uns["crypt"] = {
        "units": "tissue units",
        "lumen_width": float(lumen_width),
        "wall_height": float(wall_height),
        "wall_thickness": float(wall_thickness),
        "base_centre": [0.0, float(y0)],
        "base_radius": float(r_base),
        "progenitor_end": _CRYPT_PROGENITOR_END,
        "fate_start": _CRYPT_FATE_START,
        "fork_start": float(fork_start),
    }

    sc.pp.pca(adata, n_comps=_CRYPT_N_COMPS)
    sc.pp.neighbors(adata, n_neighbors=min(n_neighbors, n - 1))

    D = cdist(adata.obsm["spatial"], adata.obsm["spatial"])
    np.fill_diagonal(D, 0.0)
    adata_dist = ad.AnnData(
        X=D.astype(np.float64),
        obs=pd.DataFrame(index=adata.obs_names.copy()),
        var=pd.DataFrame(index=adata.obs_names.copy()),
    )

    return adata, adata_dist
