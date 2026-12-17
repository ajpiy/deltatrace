"""Tests for `tl.endpoints`, `tl.trajectory`, `tl.compute_velocity_grid`, `key_added`, and Scanpy interop."""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import deltatrace as dt


def _crypt_wall_metrics(adata, key_added=None):
    """Return (wall fate error rate, cross-lumen flow fraction) on the crypt dataset."""
    sfx = f"_{key_added}" if key_added else ""
    tf = adata.obs["true_fate"].astype(str).to_numpy()
    wall = adata.obs["wall"].astype(str).to_numpy()
    fated = np.isin(tf, ["fate_A", "fate_B"])
    lin = adata.obs[f"lineage{sfx}"].astype(str).to_numpy()
    fl = adata.uns[f"dt_flow{sfx}"]
    J = np.asarray(fl["J"], float).ravel()
    E = np.asarray(fl["edges"], np.int64).reshape(-1, 2)
    u, v = E[:, 0], E[:, 1]
    cross = (wall[u] != wall[v]) & (wall[u] != "base") & (wall[v] != "base")
    called = lin != "unassigned"
    return float((called & (lin != tf))[fated].mean()), float(J[cross].sum() / J.sum())


def test_endpoints_sampling_modes_and_p_basis(crypt_integrated):
    a = crypt_integrated
    gr_centered = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.2, sampling_mode="centered", verbose=0
    )
    gr_dir_cost = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.2, sampling_mode="directed", directed_metric="cost", seed=0, verbose=0
    )
    gr_dir_hops = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.2, sampling_mode="directed", directed_metric="hops", seed=0, verbose=0
    )
    assert gr_dir_cost["source_indices"] == gr_dir_hops["source_indices"]
    assert len(gr_centered["sink_indices"]) == len(gr_dir_cost["sink_indices"])

    r1 = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.2, sampling_mode="random", seed=12, verbose=0
    )
    r2 = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.2, sampling_mode="random", seed=12, verbose=0
    )
    assert r1["source_indices"] == r2["source_indices"] and r1["sink_indices"] == r2["sink_indices"]

    # p_basis="lcc" uses round(p_end * n_lcc) per role; "cluster" uses per-cluster pools
    gr_lcc = dt.tl.endpoints(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", p_end=0.1, p_basis="lcc", verbose=0
    )
    assert len(gr_lcc["source_indices"]) == round(0.1 * a.n_obs)

    # endpoints() must not pollute caller's global NumPy RNG stream
    np.random.seed(321)
    expected_rng = np.random.rand(4)
    np.random.seed(321)
    dt.tl.endpoints(a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", seed=99, verbose=0)
    np.testing.assert_array_equal(np.random.rand(4), expected_rng)


def test_endpoints_alloc_power_and_source_only():
    # Two unequal sink clusters (10 vs 40 cells) under alloc_power=0 vs 1
    import scipy.sparse as sp

    n = 60
    u = np.r_[np.arange(n - 1), np.arange(1, n)]
    v = np.r_[np.arange(1, n), np.arange(n - 1)]
    c_w = np.where((np.minimum(u, v) % 2) == 0, 0.4, 0.8)
    D = sp.csr_matrix((np.ones(u.size), (u, v)), shape=(n, n))
    C = sp.csr_matrix((c_w, (u, v)), shape=(n, n))
    a = ad.AnnData(
        X=np.linspace(0, 1, n, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32),
        obs=pd.DataFrame(
            {"clusters": ["src"] * 10 + ["small"] * 10 + ["large"] * 40},
            index=[f"c{i}" for i in range(n)],
        ),
    )
    a.obsp["distances"] = D
    a.obsp["connectivities"] = C
    a.uns["neighbors"] = {"distances_key": "distances", "connectivities_key": "connectivities", "params": {"n_neighbors": 2}}
    a = dt.pp.integrate(a, None, verbose=0)

    gr_eq = dt.tl.endpoints(
        a, ["src"], ["small", "large"], graph="expr", p_end=0.4, alloc_power=0.0, verbose=0
    )
    eq_counts = pd.Series(a.obs["clusters"].iloc[gr_eq["sink_indices"]]).value_counts()
    assert eq_counts["small"] == eq_counts["large"]

    gr_prop = dt.tl.endpoints(
        a, ["src"], ["small", "large"], graph="expr", p_end=0.4, alloc_power=1.0, verbose=0
    )
    prop_counts = pd.Series(a.obs["clusters"].iloc[gr_prop["sink_indices"]]).value_counts()
    assert prop_counts["large"] > prop_counts["small"]

    # Source-only mode uses non-source cells as diffuse sinks
    gr_src_only = dt.tl.endpoints(a, ["src"], sink_clusters=None, graph="expr", verbose=0)
    assert gr_src_only["sink_indices"] == []
    f = gr_src_only["f"]
    assert np.isclose(f.sum(), 0.0, atol=1e-12)
    assert (f[gr_src_only["source_indices"]] < 0).all()
    assert (f[10:] > 0).all()


def test_trajectory_crypt_intr_vs_expr_wall_separation(crypt_integrated):
    a = crypt_integrated.copy()
    dt.tl.trajectory(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", basis="spatial", key_added="intr", verbose=0
    )
    dt.tl.trajectory(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="expr", basis="spatial", key_added="expr", verbose=0
    )

    err_intr, cross_intr = _crypt_wall_metrics(a, "intr")
    err_expr, cross_expr = _crypt_wall_metrics(a, "expr")
    assert cross_intr == 0.0
    assert err_intr < 0.05
    assert cross_expr > 0.05 and err_expr > err_intr


def test_trajectory_source_only_discovers_terminals(crypt_integrated):
    a = crypt_integrated.copy()
    dt.tl.trajectory(
        a,
        ["progenitor"],
        sink_clusters=None,
        n_lineages=2,
        graph="intr",
        basis="spatial",
        verbose=0,
    )
    assert set(a.uns["path_lineages"]) == {"fate_A", "fate_B"}


def test_compute_velocity_grid_and_raw_arrows(crypt_solved):
    a_base, res = crypt_solved
    a1, a2 = a_base.copy(), a_base.copy()
    dt.tl.compute_velocity_grid(a1, basis="spatial", grid_size=(15, 15), transform_scale=0.5, verbose=0)
    dt.tl.compute_velocity_grid(a2, basis="spatial", grid_size=(15, 15), transform_scale=2.0, verbose=0)

    g1, g2 = a1.uns["dt_grid"], a2.uns["dt_grid"]
    assert g1["basis"] == "spatial"
    assert g1["Xg"].shape == g1["U"].shape == g1["V"].shape == (15, 15)
    assert np.isfinite(g1["U"]).all() and np.isfinite(g1["V"]).all()
    assert a1.uns["dt_raw_arrows"]["U"].shape == (a1.n_obs,)
    assert np.hypot(g1["U"], g1["V"]).max() > np.hypot(g2["U"], g2["V"]).max()
    # Pure sink cells (outflow == 0, inflow > 0) must retain incoming raw velocity arrows
    sink_idx = np.asarray(res["endpoints"]["sink_indices"], dtype=np.int64)
    assert a1.uns["dt_raw_arrows"]["mask"][sink_idx].all()


def test_key_added_isolates_multiple_runs(crypt_integrated):
    a = crypt_integrated.copy()
    dt.tl.trajectory(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="expr", basis="spatial", key_added="expr", verbose=0
    )
    expr_pt = a.obs["pseudotime_expr"].to_numpy(float).copy()
    expr_W = a.obsm["path_cellweights_expr"].copy()

    dt.tl.trajectory(
        a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", basis="spatial", key_added="intr", verbose=0
    )

    for k in ("pseudotime", "pseudotime_raw", "lineage", "lineage_confidence", "fate_leakage"):
        assert f"{k}_expr" in a.obs and f"{k}_intr" in a.obs and k not in a.obs
    for k in ("path_cellweights", "path_pseudotime", "path_flowmass"):
        assert f"{k}_expr" in a.obsm and f"{k}_intr" in a.obsm and k not in a.obsm
    for k in ("dt_flow", "dt_grid", "dt_raw_arrows", "path_lineages"):
        assert f"{k}_expr" in a.uns and f"{k}_intr" in a.uns and k not in a.uns

    np.testing.assert_array_equal(a.obs["pseudotime_expr"].to_numpy(float), expr_pt)
    np.testing.assert_array_equal(a.obsm["path_cellweights_expr"], expr_W)


def test_stagewise_pipeline_with_key_added(crypt_integrated):
    a = crypt_integrated.copy()
    gr = dt.tl.endpoints(a, ["progenitor"], ["fate_A", "fate_B"], graph="intr", verbose=0)
    dt.tl.qrotg(gr, adata=a, graph="intr", key_added="hand", verbose=0)
    dt.tl.compute_velocity_grid(a, basis="spatial", key_added="hand", verbose=0)
    dt.tl.lineages(a, ["progenitor"], ["fate_A", "fate_B"], key_added="hand", verbose=0)

    assert {"pseudotime_hand", "lineage_hand"} <= set(a.obs.columns)
    assert {"dt_flow_hand", "dt_grid_hand", "path_lineages_hand"} <= set(a.uns)
    assert "path_cellweights_hand" in a.obsm


def test_scanpy_obs_columns_and_h5_safe_fate_names(crypt_solved, crypt_integrated):
    a, res = crypt_solved
    names = [str(n) for n in a.uns["path_lineages"]]
    W = np.asarray(a.obsm["path_cellweights"], float)
    on = ~a.obs["lineage_confidence"].isna().to_numpy()
    for k, name in enumerate(names):
        col = a.obs[f"fate_{name}"].to_numpy(float)
        np.testing.assert_allclose(col[on], W[on, k])
        assert np.isnan(col[~on]).all()

    ep = a.obs["endpoint_intr"]
    assert list(ep.cat.categories) == ["source", "intermediate", "sink"]
    assert set(np.flatnonzero(ep.to_numpy() == "source")) == set(res["endpoints"]["source_indices"])
    assert set(np.flatnonzero(ep.to_numpy() == "sink")) == set(res["endpoints"]["sink_indices"])
    assert a.uns["endpoint_intr_colors"] == ["#3B4CC0", "lightgray", "#B40426"]

    # '/' in cluster name sanitized in obs column but preserved in uns['path_lineages']
    b = crypt_integrated.copy()
    b.obs["clusters"] = b.obs["clusters"].astype(str).replace({"fate_A": "L5/6"})
    dt.tl.trajectory(b, ["progenitor"], ["L5/6", "fate_B"], graph="intr", basis="spatial", verbose=0)
    assert "fate_L5_6" in b.obs and not any("/" in c for c in b.obs.columns)
    assert list(b.uns["path_lineages"]) == ["L5/6", "fate_B"]


def test_scanpy_embedding_interop(crypt_solved):
    import scanpy as sc

    a, _ = crypt_solved
    cols = [
        "pseudotime",
        "pseudotime_raw",
        "lineage",
        "lineage_confidence",
        "fate_leakage",
        "endpoint_intr",
        *[f"fate_{n}" for n in a.uns["path_lineages"]],
    ]
    axes = sc.pl.embedding(a, basis="spatial", color=cols, show=False)
    try:
        assert len(axes) == len(cols)
    finally:
        plt.close("all")
