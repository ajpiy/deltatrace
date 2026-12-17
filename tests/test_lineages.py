"""Tests for `tl.lineages`, `tl.terminality`, and `tl.cluster_trajectory`."""

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import pytest

import deltatrace as dt


def _flow_ann(clusters, pt, edges, J):
    """Minimal AnnData with cluster labels, pseudotime, and hand-built dt_flow."""
    n = len(clusters)
    a = ad.AnnData(
        X=np.zeros((n, 2), np.float32),
        obs=pd.DataFrame({"clusters": list(clusters), "pseudotime": np.asarray(pt, float)}, index=[f"c{i}" for i in range(n)]),
    )
    a.obsm["spatial"] = np.column_stack([np.asarray(pt, float), np.zeros(n)])
    a.uns["dt_flow"] = {"edges": np.asarray(edges, np.int64), "J": np.asarray(J, float)}
    return a


def test_lineages_bipotent_and_asymmetric_split():
    a = _flow_ann(["src", "mid", "termA", "termB"], [0.0, 0.5, 1.0, 1.0], [[0, 1], [1, 2], [1, 3]], [1.0, 0.5, 0.5])
    dt.tl.lineages(a, ["src"], ["termA", "termB"], verbose=0)
    W = a.obsm["path_cellweights"]
    np.testing.assert_allclose(W, [[0.5, 0.5], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]], atol=1e-9)
    np.testing.assert_allclose(W.sum(1), 1.0)
    np.testing.assert_allclose(a.obs["fate_leakage"].to_numpy(), 0.0, atol=1e-9)

    b = _flow_ann(["src", "mid", "termA", "termB"], [0.0, 0.5, 1.0, 1.0], [[0, 1], [1, 2], [1, 3]], [1.0, 0.7, 0.3])
    dt.tl.lineages(b, ["src"], ["termA", "termB"], verbose=0)
    np.testing.assert_allclose(b.obsm["path_cellweights"][:2], [[0.7, 0.3], [0.7, 0.3]], atol=1e-9)
    assert b.obs["lineage_confidence"].iloc[1] == pytest.approx(0.7)


def test_lineages_offpath_missing_data_convention():
    a = _flow_ann(
        ["src", "mid", "termA", "termB", "orphan"],
        [0.0, 0.5, 1.0, 1.0, 0.5],
        [[0, 1], [1, 2], [1, 3]],
        [1.0, 0.5, 0.5],
    )
    dt.tl.lineages(a, ["src"], ["termA", "termB"], verbose=0)
    leak = a.obs["fate_leakage"].to_numpy(float)
    conf = a.obs["lineage_confidence"].to_numpy(float)
    unassigned = a.obs["lineage"].to_numpy(str) == "unassigned"
    assert unassigned.sum() == 1 and unassigned[4]
    np.testing.assert_array_equal(np.isnan(leak), unassigned)
    np.testing.assert_array_equal(np.isnan(conf), unassigned)
    assert np.nanmean(leak) == pytest.approx(0.0, abs=1e-9)


def test_lineages_crypt_absorption_invariants(crypt_solved):
    a, _ = crypt_solved
    W = np.asarray(a.obsm["path_cellweights"], float)
    names = [str(x) for x in a.uns["path_lineages"]]
    on = W.sum(1) > 1e-12
    assert on.any()
    np.testing.assert_allclose(W[on].sum(1), 1.0, atol=1e-6)

    conf = a.obs["lineage_confidence"].to_numpy(float)[on]
    assert np.all((conf >= 0.0) & (conf <= 1.0 + 1e-9))

    # Sink endpoint cells in each terminal cluster self-absorb with probability 1
    ep = a.obs["endpoint_intr"].to_numpy() == "sink"
    clu = a.obs["clusters"].astype(str).to_numpy()
    for k, name in enumerate(names):
        sinks_k = ep & (clu == name) & on
        assert sinks_k.any()
        np.testing.assert_allclose(W[sinks_k, k], 1.0, atol=1e-6)


def test_lineages_direct_vs_bicgstab_parity(crypt_solved):
    a_base, _ = crypt_solved
    a_dag, a_dir, a_bi = a_base.copy(), a_base.copy(), a_base.copy()
    dt.tl.lineages(a_dag, ["progenitor"], ["fate_A", "fate_B"], solver="dag", verbose=0)
    dt.tl.lineages(a_dir, ["progenitor"], ["fate_A", "fate_B"], solver="direct", verbose=0)
    dt.tl.lineages(a_bi, ["progenitor"], ["fate_A", "fate_B"], solver="bicgstab", verbose=0)
    np.testing.assert_allclose(a_dag.obsm["path_cellweights"], a_dir.obsm["path_cellweights"], atol=1e-14)
    np.testing.assert_allclose(
        a_dag.obs["fate_leakage"].to_numpy(float),
        a_dir.obs["fate_leakage"].to_numpy(float),
        atol=1e-14,
        equal_nan=True,
    )
    np.testing.assert_allclose(a_dir.obsm["path_cellweights"], a_bi.obsm["path_cellweights"], atol=1e-5)
    np.testing.assert_allclose(
        a_dir.obs["fate_leakage"].to_numpy(float),
        a_bi.obs["fate_leakage"].to_numpy(float),
        atol=1e-5,
        equal_nan=True,
    )


def test_terminality_ranks_sinks_and_excludes_sources(crypt_solved):
    a_base, _ = crypt_solved
    a = a_base.copy()
    scores = dt.tl.terminality(a, source_clusters=["progenitor"], show=False)
    assert "progenitor" not in scores.index
    top2 = set(scores.index[:2])
    assert top2 == {"fate_A", "fate_B"}

    b = a_base.copy()
    dt.tl.lineages(b, ["progenitor"], terminal_clusters=None, n_lineages=2, verbose=0)
    assert set(b.uns["path_lineages"]) == top2


def test_cluster_trajectory_forked_dag_rules():
    # A->B (3.0), B->D (2.9), A->C (1.0), C->E (1.1), thin cross-link B->C (0.1)
    a = _flow_ann(
        ["A", "B", "C", "D", "E"],
        [0.0, 0.4, 0.4, 1.0, 1.0],
        [(0, 1), (1, 3), (0, 2), (2, 4), (1, 2)],
        [3.0, 2.9, 1.0, 1.1, 0.1],
    )
    res_thr = dt.tl.cluster_trajectory(a, edge_rule="threshold", min_flux_frac=0.05, verbose=0)
    edges_thr = {(r.src, r.dst) for r in res_thr["edges"].itertuples(index=False)}
    assert edges_thr == {("A", "B"), ("B", "D"), ("A", "C"), ("C", "E")}

    res_meg = dt.tl.cluster_trajectory(a, edge_rule="meg", verbose=0)
    G = nx.DiGraph([(r.src, r.dst) for r in res_meg["edges"].itertuples(index=False)])
    assert nx.is_directed_acyclic_graph(G)
    assert set(G.nodes()) == {"A", "B", "C", "D", "E"}


def test_cluster_trajectory_acyclic_enforcement_on_reentrant_cycle():
    a = _flow_ann(
        ["S", "A", "B", "C", "A", "T"],
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    )
    res_dag = dt.tl.cluster_trajectory(a, edge_rule="threshold", enforce_acyclic=True, verbose=0)
    G_dag = nx.DiGraph([(r.src, r.dst) for r in res_dag["edges"].itertuples(index=False)])
    assert nx.is_directed_acyclic_graph(G_dag)

    res_cyc = dt.tl.cluster_trajectory(a, edge_rule="threshold", enforce_acyclic=False, verbose=0)
    G_cyc = nx.DiGraph([(r.src, r.dst) for r in res_cyc["edges"].itertuples(index=False)])
    assert not nx.is_directed_acyclic_graph(G_cyc)


def test_cluster_trajectory_crypt_dag_recovery(crypt_solved):
    a, _ = crypt_solved
    edges_df = a.uns["dt_cluster_trajectory"]["edges"]
    G = nx.DiGraph([(r.src, r.dst) for r in edges_df.itertuples(index=False)])
    assert nx.is_directed_acyclic_graph(G)
    assert G.in_degree("progenitor") == 0
    assert G.out_degree("fate_A") == 0 and G.out_degree("fate_B") == 0


def test_lineages_invalid_inputs_raise():
    a = _flow_ann(["src", "mid", "leakage"], [0.0, 0.5, 1.0], [[0, 1], [1, 2]], [1.0, 1.0])
    with pytest.raises(ValueError):
        dt.tl.lineages(a, ["missing"], ["leakage"], verbose=0)
    with pytest.raises(ValueError):
        dt.tl.lineages(a, ["src"], None, verbose=0)
    with pytest.raises(ValueError):
        dt.tl.lineages(a, ["src"], ["leakage"], verbose=0)


def test_kahn_dag_solver_hardening_and_cycle_fallback():
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    from deltatrace.tl.lineages import _canonical_csr, _dag_solve, _kahn_order

    # Duplicate entries + explicit zero in CSR (including explicit 0 on back-edge 2->0)
    rows = np.array([0, 0, 2, 1, 2], dtype=np.int64)
    cols = np.array([1, 1, 0, 2, 3], dtype=np.int64)
    vals = np.array([0.2, 0.3, 0.0, 0.5, 0.8], dtype=np.float64)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(4, 4))
    rhs = np.array([[1.0, 0.0], [0.0, 2.0], [0.5, 0.5], [1.0, 1.0]])

    W_can = _canonical_csr(W)
    order, is_dag = _kahn_order(W_can.indptr, W_can.indices, 4)
    assert is_dag and list(order) == [0, 1, 2, 3]

    eye = sp.identity(4, format="csc")
    np.testing.assert_allclose(_dag_solve(W, rhs), spsolve((eye - W).tocsc(), rhs), atol=1e-14)
    np.testing.assert_allclose(
        _dag_solve(W, rhs, transpose=True), spsolve((eye - W.T).tocsc(), rhs), atol=1e-14
    )
    np.testing.assert_allclose(_dag_solve(W, rhs[:, 0]), spsolve((eye - W).tocsc(), rhs[:, 0]), atol=1e-14)

    # Self-loop and 2-cycle return None from _dag_solve; Empty / 0-col return cleanly
    assert _dag_solve(sp.csr_matrix(([0.5], ([1], [1])), shape=(3, 3)), np.ones(3)) is None
    assert _dag_solve(sp.csr_matrix(([0.5, 0.5], ([0, 1], [1, 0])), shape=(2, 2)), np.ones(2)) is None
    assert _dag_solve(sp.csr_matrix((0, 0)), np.empty((0, 2))).shape == (0, 2)
    assert _dag_solve(W, np.empty((4, 0))).shape == (4, 0)

    # Cyclic custom dt_flow: solver="dag" raises, while solver="auto" falls back cleanly to spsolve
    cyc = _flow_ann(
        ["src", "mid1", "mid2", "termA", "termB"],
        [0.0, 0.4, 0.5, 1.0, 1.0],
        [[0, 1], [1, 2], [2, 1], [1, 3], [2, 4]],
        [1.0, 0.8, 0.3, 0.5, 0.5],
    )
    with pytest.raises(ValueError, match="cycle"):
        dt.tl.lineages(cyc.copy(), ["src"], ["termA", "termB"], solver="dag", verbose=0)
    cyc_auto, cyc_dir = cyc.copy(), cyc.copy()
    dt.tl.lineages(cyc_auto, ["src"], ["termA", "termB"], solver="auto", verbose=0)
    dt.tl.lineages(cyc_dir, ["src"], ["termA", "termB"], solver="direct", verbose=0)
    np.testing.assert_allclose(
        cyc_auto.obsm["path_cellweights"], cyc_dir.obsm["path_cellweights"], atol=1e-14
    )
