"""Shared fixtures for the DeltaTrace test suite."""

import matplotlib

matplotlib.use("Agg")

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import deltatrace as dt


@pytest.fixture(scope="session")
def crypt_raw():
    """Deterministic synthetic crypt dataset (n=150) before graph integration."""
    return dt.datasets.crypt(n=150, seed=0)


@pytest.fixture(scope="session")
def crypt_integrated(crypt_raw):
    """Integrated crypt dataset with both expr and intr spatial-expression graphs."""
    adata, adata_dist = crypt_raw
    return dt.pp.integrate(adata.copy(), adata_dist, alpha=0.5, p_keep=0.32, verbose=0)


@pytest.fixture(scope="session")
def crypt_solved(crypt_integrated):
    """Solved trajectory + cluster trajectory on crypt dataset (mutate only via .copy())."""
    a = crypt_integrated.copy()
    res = dt.tl.trajectory(
        a,
        ["progenitor"],
        ["fate_A", "fate_B"],
        cluster_key="clusters",
        graph="intr",
        basis="spatial",
        p_end=0.15,
        verbose=0,
    )
    dt.tl.cluster_trajectory(a, cluster_key="clusters", verbose=0)
    return a, res


@pytest.fixture
def mapping_and_spatial():
    """Tiny 3-cell x 3-spot point-mass mapping with exact W1 distances [3, 0, 3]."""
    spots = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    adata_sp = ad.AnnData(
        X=np.zeros((3, 1)),
        obs=pd.DataFrame(index=["s0", "s1", "s2"]),
    )
    adata_sp.obsm["spatial"] = spots

    mapping_X = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    )
    M = ad.AnnData(
        X=mapping_X,
        obs=pd.DataFrame(index=["c0", "c1", "c2"]),
        var=pd.DataFrame(index=["s0", "s1", "s2"]),
    )
    return M, adata_sp
