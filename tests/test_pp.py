"""Tests for preprocessing (`pp.wasserstein`, `pp.integrate`) and `datasets.crypt`."""

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

import deltatrace as dt


def _cross_lumen_rungs(adata, graph):
    """Count edges joining left and right crypt walls without touching the base."""
    wall = adata.obs["wall"].astype(str).to_numpy()
    C = sp.triu(adata.obsp[adata.uns[f"neighbors_{graph}"]["connectivities_key"]]).tocoo()
    u, v = C.row, C.col
    return int(((wall[u] != wall[v]) & (wall[u] != "base") & (wall[v] != "base")).sum())


def test_crypt_dataset_geometry_and_determinism():
    a1, d1 = dt.datasets.crypt(n=80, seed=3)
    assert a1.shape == (80, 8)
    assert list(a1.var_names[:4]) == ["stem", "mature", "marker_A", "marker_B"]
    assert (a1.X >= 0).all()
    assert list(a1.obs["clusters"].cat.categories) == ["progenitor", "transit", "fate_A", "fate_B"]
    assert set(a1.obs["wall"].astype(str)) == {"base", "left", "right"}

    base = a1.obs["wall"] == "base"
    assert (base == (a1.obs["clusters"] == "progenitor")).all()
    fate_wall = a1.obs["wall"].astype(str).groupby(a1.obs["clusters"], observed=True).agg(set)
    assert fate_wall["fate_A"] == {"left"} and fate_wall["fate_B"] == {"right"}

    xy = a1.obsm["spatial"]
    expected_D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.testing.assert_allclose(d1.X, expected_D, atol=1e-9)

    a2, d2 = dt.datasets.crypt(n=80, seed=3)
    np.testing.assert_array_equal(a1.X, a2.X)
    np.testing.assert_array_equal(d1.X, d2.X)
    a3, _ = dt.datasets.crypt(n=80, seed=4)
    assert not np.array_equal(a1.X, a3.X)


def test_wasserstein_known_distances_and_scaling(mapping_and_spatial):
    M, adata_sp = mapping_and_spatial

    ad_wd = dt.pp.wasserstein(M, adata_sp, verbose=False, n_jobs=1)
    assert ad_wd.shape == (3, 0)
    assert list(ad_wd.obs_names) == ["c0", "c1", "c2"]
    np.testing.assert_allclose(ad_wd.uns["distances"], [3.0, 0.0, 3.0], atol=1e-12)

    WD = squareform(ad_wd.uns["distances"])
    np.testing.assert_allclose(WD, WD.T)
    np.testing.assert_allclose(np.diag(WD), 0.0)
    assert ad_wd.uns["cost"] == "euclidean"
    assert ad_wd.uns["mass_threshold"] == pytest.approx(0.9)
    assert ad_wd.uns["d_max"] == pytest.approx(3.0, abs=1e-5)

    ad_scaled = dt.pp.wasserstein(M, adata_sp, pxl_to_um=2.0, verbose=False, n_jobs=1)
    np.testing.assert_allclose(ad_scaled.uns["distances"], [6.0, 0.0, 6.0], atol=1e-6)

    # Split-mass thresholding: top 0.8 keeps only spot0 (0.8), dropping spot1 (0.2)
    M_split = M.copy()
    M_split.X = np.array([[0.8, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    w_thresh = dt.pp.wasserstein(M_split, adata_sp, mass_threshold=0.75, verbose=False, n_jobs=1)
    assert w_thresh.uns["distances"][0] == pytest.approx(0.0, abs=1e-12)

    # Multi-spot (k>=2 vs k>=2, k==1 vs k>=2, and identical k=2 supports) exact W1
    sp4 = ad.AnnData(
        X=np.zeros((4, 1)),
        obs=pd.DataFrame(index=["s0", "s1", "s2", "s3"]),
        obsm={"spatial": np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [9.0, 9.0]])},
    )
    M_multi = ad.AnnData(
        X=sp.csr_matrix([[1, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0]]),
        obs=pd.DataFrame(index=["m0", "m1", "m2", "m3"]),
        var=pd.DataFrame(index=["s0", "s1", "s2", "s3"]),
    )
    w_multi = dt.pp.wasserstein(M_multi, sp4, mass_threshold=1.0, verbose=False, n_jobs=1)
    np.testing.assert_allclose(w_multi.uns["distances"], [1.5, 3.5, 3.5, 2.0, 2.0, 0.0], atol=1e-12)


def test_wasserstein_spot_alignment_and_parallel_parity(mapping_and_spatial):
    M, adata_sp = mapping_and_spatial
    ref = dt.pp.wasserstein(M, adata_sp, verbose=False, n_jobs=1).uns["distances"]
    with joblib.parallel_backend("threading"):
        par = dt.pp.wasserstein(M, adata_sp, verbose=False, n_jobs=2).uns["distances"]
    np.testing.assert_allclose(ref, par, atol=1e-12)

    reordered = dt.pp.wasserstein(M, adata_sp[["s2", "s0", "s1"]].copy(), verbose=False, n_jobs=1)
    np.testing.assert_allclose(reordered.uns["distances"], ref, atol=1e-12)

    bad_sp = adata_sp.copy()
    bad_sp.obs_names = ["s0", "s1", "zz"]
    with pytest.raises(ValueError):
        dt.pp.wasserstein(M, bad_sp, verbose=False, n_jobs=1)


def test_integrate_crypt_intr_decouples_lumen_vs_expr(crypt_raw):
    adata, adata_dist = crypt_raw
    out = dt.pp.integrate(adata.copy(), adata_dist, alpha=0.5, p_keep=0.32, verbose=0)

    n_comp, _ = connected_components(
        out.obsp[out.uns["neighbors_intr"]["connectivities_key"]],
        directed=False,
    )
    assert n_comp == 1
    assert _cross_lumen_rungs(out, "intr") == 0
    assert _cross_lumen_rungs(out, "expr") > 0


def test_integrate_distance_input_formats_agree(crypt_raw):
    adata, adata_dist = crypt_raw
    D_dense = np.asarray(adata_dist.X, dtype=float)
    D_condensed = squareform(D_dense)
    names = list(adata.obs_names)

    ad_dense = ad.AnnData(X=D_dense, obs=pd.DataFrame(index=names), var=pd.DataFrame(index=names))
    ad_sparse = ad.AnnData(
        X=sp.csr_matrix(D_dense),
        obs=pd.DataFrame(index=names),
        var=pd.DataFrame(index=names),
    )
    ad_cond = ad.AnnData(X=np.zeros((adata.n_obs, 0)), obs=pd.DataFrame(index=names))
    ad_cond.uns["distances"] = D_condensed
    df_dist = pd.DataFrame(D_dense, index=names, columns=names)

    ref = dt.pp.integrate(adata.copy(), ad_dense, alpha=0.5, p_keep=0.32, verbose=0)
    ref_d = ref.obsp["neighbors_intr_distances"].toarray()
    ref_c = ref.obsp["neighbors_intr_connectivities"].toarray()

    for cand in (ad_sparse, ad_cond, df_dist):
        got = dt.pp.integrate(adata.copy(), cand, alpha=0.5, p_keep=0.32, verbose=0)
        np.testing.assert_allclose(got.obsp["neighbors_intr_distances"].toarray(), ref_d, atol=1e-12)
        np.testing.assert_allclose(
            got.obsp["neighbors_intr_connectivities"].toarray(), ref_c, atol=1e-12
        )

    # Genuinely sparse asymmetric D with missing pairs + permuted cell names matches NaN-condensed D
    D_sub = np.where(D_dense <= np.quantile(D_dense, 0.45), D_dense, 0.0)
    D_sub[0, 3], D_sub[3, 0] = 1.25, 0.0
    perm = np.random.default_rng(11).permutation(adata.n_obs)
    ad_sp_sub = ad.AnnData(
        X=sp.csr_matrix(D_sub[np.ix_(perm, perm)]),
        obs=pd.DataFrame(index=adata.obs_names[perm]),
        var=pd.DataFrame(index=adata.obs_names[perm]),
    )
    D_sym = np.maximum(D_sub, D_sub.T)
    iu, ju = np.triu_indices(adata.n_obs, k=1)
    dc_nan = np.where(D_sym[iu, ju] > 0, D_sym[iu, ju], np.nan)
    ad_cond_sub = ad.AnnData(X=np.zeros((adata.n_obs, 0)), obs=pd.DataFrame(index=names))
    ad_cond_sub.uns["distances"] = dc_nan
    got_sp = dt.pp.integrate(adata.copy(), ad_sp_sub, alpha=0.5, p_keep=0.6, verbose=0)
    got_cd = dt.pp.integrate(adata.copy(), ad_cond_sub, alpha=0.5, p_keep=0.6, verbose=0)
    np.testing.assert_allclose(
        got_sp.obsp["neighbors_intr_distances"].toarray(),
        got_cd.obsp["neighbors_intr_distances"].toarray(),
        atol=1e-14,
    )


def test_integrate_sparse_vs_dense_expression(crypt_raw):
    adata, adata_dist = crypt_raw
    a_dense = adata.copy()
    a_sparse = adata.copy()
    a_sparse.X = sp.csr_matrix(a_dense.X)

    out_d = dt.pp.integrate(a_dense, adata_dist, alpha=0.5, p_keep=0.32, verbose=0)
    out_s = dt.pp.integrate(a_sparse, adata_dist, alpha=0.5, p_keep=0.32, verbose=0)

    for key in ("neighbors_intr_distances", "neighbors_expr_distances"):
        np.testing.assert_allclose(out_d.obsp[key].toarray(), out_s.obsp[key].toarray(), atol=1e-12)


def test_integrate_aligns_by_cell_names(crypt_raw):
    adata, adata_dist = crypt_raw
    ref = dt.pp.integrate(adata.copy(), adata_dist, alpha=0.5, p_keep=0.32, verbose=0)

    perm = np.random.default_rng(7).permutation(adata.n_obs)
    names_perm = adata_dist.obs_names[perm]
    shuffled = ad.AnnData(
        X=np.asarray(adata_dist.X)[np.ix_(perm, perm)],
        obs=pd.DataFrame(index=names_perm),
        var=pd.DataFrame(index=names_perm),
    )
    out = dt.pp.integrate(adata.copy(), shuffled, alpha=0.5, p_keep=0.32, verbose=0)
    np.testing.assert_allclose(
        out.obsp["neighbors_intr_distances"].toarray(),
        ref.obsp["neighbors_intr_distances"].toarray(),
        atol=1e-12,
    )

    bad = adata_dist.copy()
    bad.obs_names = ["missing_cell", *list(bad.obs_names[1:])]
    with pytest.raises(ValueError):
        dt.pp.integrate(adata.copy(), bad, verbose=0)


def test_integrate_expression_only_mode(crypt_raw):
    adata, _ = crypt_raw
    out = dt.pp.integrate(adata.copy(), None, verbose=0)
    assert "neighbors_expr" in out.uns
    assert "neighbors_expr_distances" in out.obsp
    assert "neighbors_intr" not in out.uns


def test_integrate_p_keep_and_alpha_behavior(crypt_raw):
    adata, adata_dist = crypt_raw
    tight = dt.pp.integrate(adata.copy(), adata_dist, alpha=0.5, p_keep=0.2, verbose=0)
    loose = dt.pp.integrate(adata.copy(), adata_dist, alpha=0.5, p_keep=0.6, verbose=0)
    assert tight.obsp["neighbors_intr_distances"].nnz < loose.obsp["neighbors_intr_distances"].nnz

    expr_heavy = dt.pp.integrate(adata.copy(), adata_dist, alpha=0.0, p_keep=0.32, verbose=0)
    spat_heavy = dt.pp.integrate(adata.copy(), adata_dist, alpha=1.0, p_keep=0.32, verbose=0)
    assert not np.allclose(
        expr_heavy.obsp["neighbors_intr_distances"].toarray(),
        spat_heavy.obsp["neighbors_intr_distances"].toarray(),
    )
