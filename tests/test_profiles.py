"""Tests for `dt.tl.lineage_profiles`."""

import numpy as np
import pandas as pd
import pytest

import deltatrace as dt


def test_lineage_profiles_bounds_obsm_se_and_permutation(crypt_solved):
    a_base, _ = crypt_solved
    a = a_base.copy()
    feats = ["stem", "mature", "marker_A", "marker_B"]
    fates = list(a.uns["path_lineages"])

    df_al = dt.tl.lineage_profiles(a, features=feats, align_pseudotime=True, n_grid=51, verbose=False)
    assert list(df_al.columns) == ["feature", "lineage", "pseudotime", "value"]
    assert set(df_al["lineage"]) == set(fates)
    assert np.isclose(df_al["pseudotime"].min(), 0.0) and np.isclose(df_al["pseudotime"].max(), 1.0)
    for f in feats:
        x_f = np.asarray(a[:, f].X, dtype=float).ravel()
        vals = df_al.loc[df_al["feature"] == f, "value"].to_numpy()
        assert np.all(np.isfinite(vals))
        assert float(vals.min()) >= float(x_f.min()) - 1e-12
        assert float(vals.max()) <= float(x_f.max()) + 1e-12

    # Unaligned mode preserves global pseudotime bounds
    df_gl = dt.tl.lineage_profiles(a, features=feats, align_pseudotime=False, n_grid=51, verbose=False)
    pt = a.obs["pseudotime"].to_numpy(dtype=float)
    assert np.isclose(df_gl["pseudotime"].min(), float(pt.min()))
    assert np.isclose(df_gl["pseudotime"].max(), float(pt.max()))

    # return_se=True adds non-negative finite se and n_eff >= 1, with sparse CSR vs dense float64 parity
    df_se = dt.tl.lineage_profiles(
        a, features=feats, align_pseudotime=True, n_grid=51, return_se=True, verbose=False
    )
    assert list(df_se.columns) == ["feature", "lineage", "pseudotime", "value", "se", "n_eff"]
    assert np.all(np.isfinite(df_se["se"])) and np.all(df_se["se"] >= 0.0)
    assert np.all(np.isfinite(df_se["n_eff"])) and np.all(df_se["n_eff"] >= 1.0)

    import scipy.sparse as sp

    a_sp = a.copy()
    a_sp.X = sp.csr_matrix(a.X.astype(np.float32))
    df_se_sp = dt.tl.lineage_profiles(
        a_sp, features=feats, align_pseudotime=True, n_grid=51, return_se=True, verbose=False
    )
    for col in ("value", "se", "n_eff"):
        np.testing.assert_allclose(df_se_sp[col].to_numpy(), df_se[col].to_numpy(), atol=1e-13)

    # obsm DataFrame & ndarray support
    a.obsm["sig_df"] = pd.DataFrame(
        {"S_0": np.asarray(a[:, "stem"].X, dtype=float).ravel(), "S_1": np.asarray(a[:, "mature"].X, dtype=float).ravel()},
        index=a.obs_names,
    )
    a.obsm["sig_arr"] = a.obsm["sig_df"].to_numpy()
    df_odf = dt.tl.lineage_profiles(a, obsm="sig_df", lineages="all", n_grid=21, verbose=False)
    df_oar = dt.tl.lineage_profiles(a, obsm="sig_arr", lineages="all", n_grid=21, verbose=False)
    np.testing.assert_allclose(df_odf["value"].to_numpy(), df_oar["value"].to_numpy(), atol=1e-12)

    # Permutation invariance under cell reordering
    rng = np.random.default_rng(7)
    perm = rng.permutation(a.n_obs)
    inv = np.argsort(perm)
    ap = a[perm].copy()
    fl = ap.uns["dt_flow"]
    ap.uns["dt_flow"] = {**fl, "edges": inv[np.asarray(fl["edges"], dtype=np.int64)]}
    df_p = dt.tl.lineage_profiles(ap, features=feats, align_pseudotime=True, n_grid=51, verbose=False)
    np.testing.assert_allclose(df_al["value"].to_numpy(), df_p["value"].to_numpy(), atol=1e-10)

    with pytest.raises(ValueError, match="bandwidth"):
        dt.tl.lineage_profiles(a, features=feats, bandwidth=0.0, verbose=False)
    with pytest.raises(ValueError, match="n_grid"):
        dt.tl.lineage_profiles(a, features=feats, n_grid=1, verbose=False)
