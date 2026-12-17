"""Tests for QROT solver (`tl.qrotg`, `tl.qrotg_general`) and `tl.CellGraph`."""

import importlib

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.spatial import cKDTree

import deltatrace as dt


def _knn_d(n, k, d, seed):
    """Symmetric kNN graph in d dimensions with min-max normalized costs in [1e-6, 1]."""
    X = np.random.default_rng(seed).random((n, d))
    dist, nb = cKDTree(X).query(X, k + 1)
    D = sp.coo_matrix(
        (dist[:, 1:].ravel(), (np.repeat(np.arange(n), k), nb[:, 1:].ravel())),
        shape=(n, n),
    )
    D = D.tocsr().maximum(D.T.tocsr()).tocoo()
    c = D.data
    c = 1e-6 + (1.0 - 1e-6) * (c - c.min()) / np.ptp(c)
    return D.row.astype(np.int64), D.col.astype(np.int64), c


def _demand(n, src, snk):
    f = np.zeros(n)
    f[src] = -1.0 / len(src)
    f[snk] = 1.0 / len(snk)
    return f


def _check_kkt(t, h, c, f, tau, J, p):
    """Verify J >= 0, Kirchhoff conservation (< 1e-12 rel + ulp floor), and dual-primal slack."""
    n = f.size
    ok = ~np.isnan(p)
    s = p[h] - p[t] - c
    rnd = np.finfo(float).eps * (np.abs(np.nan_to_num(p[h])) + np.abs(np.nan_to_num(p[t])))
    w = np.where(s > -rnd, rnd / tau, 0.0)
    bound = 1e-12 * np.abs(f).max() + np.bincount(h, w, minlength=n) + np.bincount(t, w, minlength=n)
    r = f - np.bincount(h, J, minlength=n) + np.bincount(t, J, minlength=n)
    assert J.min() >= 0
    assert np.all(np.abs(r) <= 2 * bound)
    assert not np.isinf(p).any()

    de = ok[t] & ok[h]
    span = np.nanmax(p) - np.nanmin(p)
    on, off = (J > 0) & de, (J == 0) & de
    assert np.abs(s[on] - tau * J[on]).max() <= 1e-9 * span
    if off.any():
        assert s[off].max() <= 1e-9 * span


def test_cell_graph_and_qrotg_digraph_parity(crypt_integrated):
    a_cg = crypt_integrated.copy()
    a_nx = crypt_integrated.copy()

    gr = dt.tl.endpoints(
        a_cg,
        ["progenitor"],
        ["fate_A", "fate_B"],
        cluster_key="clusters",
        graph="intr",
        p_end=0.1,
        seed=0,
        verbose=0,
    )
    cg = gr["G"]
    assert isinstance(cg, dt.tl.CellGraph)
    assert cg.edge_array.dtype == np.int64 and cg.edge_array.shape == (cg.m, 2)

    H = cg.to_networkx()
    assert isinstance(H, nx.DiGraph)
    assert H.number_of_nodes() == cg.n and H.number_of_edges() == cg.m
    assert H.graph["source_indices"] == gr["source_indices"]
    assert H.graph["sink_names"] == gr["sink_cells"]

    gr_nx = dict(gr, G=H)
    dt.tl.qrotg(gr, adata=a_cg, graph="intr", verbose=0)
    dt.tl.qrotg(gr_nx, adata=a_nx, graph="intr", verbose=0)

    for key in ("pseudotime_raw", "pseudotime"):
        x, y = a_cg.obs[key].to_numpy(), a_nx.obs[key].to_numpy()
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes()
    for key in ("J", "edges"):
        x, y = a_cg.uns["dt_flow"][key], a_nx.uns["dt_flow"][key]
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def test_qrotg_general_kirchhoff_and_kkt_optimality():
    t, h, c = _knn_d(150, 8, 2, 0)
    f = _demand(150, [0, 1, 2], [147, 148, 149])
    G = sp.csr_array((c, (t, h)), shape=(150, 150))
    res = dt.tl.qrotg_general(G, np.maximum(-f, 0), np.maximum(f, 0), tau=10.0, normalize_costs=False, verbose=0)
    Jg = res["flow"].toarray()[t, h]
    _check_kkt(t, h, c, f, 10.0, Jg, res["potential"])
    div = np.bincount(h, Jg, minlength=150) - np.bincount(t, Jg, minlength=150)
    assert np.max(np.abs(f - div)) < 1e-12


def test_qrotg_general_midpoint_pseudotime_bounds():
    # Bounds [0, 1] & NaN on flow-free island
    G_free = sp.csr_array((np.ones(2), ([0, 2], [1, 3])), shape=(4, 4))
    res_free = dt.tl.qrotg_general(G_free, [1.0, 0, 0, 0], [0, 1.0, 0, 0], verbose=0)
    assert np.isfinite(res_free["pseudotime"][:2]).all()
    assert res_free["pseudotime"][0] == pytest.approx(0.0)
    assert res_free["pseudotime"][1] == pytest.approx(1.0)
    assert np.isnan(res_free["pseudotime"][2:]).all()

    # One-sided directed tail node has no midpoint -> NaN
    G_oneway = sp.csr_array((np.array([0.3, 0.7]), ([0, 1], [1, 2])), shape=(3, 3))
    res_oneway = dt.tl.qrotg_general(G_oneway, [1.0, 0, 0], [0, 1.0, 0], directed=True, verbose=0)
    assert np.isnan(res_oneway["potential"][2])

    # Two flow groups {0, 1} and {2, 3} with offset constrained to [-1, 0] -> midpoint -0.5
    G_grp = sp.csr_array(
        (np.array([0.5, 0.5, 1.0, 1.0, 3.0, 3.0]), ([0, 2, 1, 2, 3, 0], [1, 3, 2, 1, 0, 3])),
        shape=(4, 4),
    )
    res_grp = dt.tl.qrotg_general(
        G_grp, [1.0, 0, 1.0, 0], [0, 1.0, 0, 1.0], directed=True, tau=1.0, normalize_costs=False, verbose=0
    )
    assert res_grp["potential"][2] - res_grp["potential"][1] == pytest.approx(-0.5, abs=1e-12)


@pytest.mark.parametrize("ratio", [1e-4, 1e-7])
def test_qrotg_general_small_tau_continuation(ratio):
    t, h, c = _knn_d(120, 8, 2, 1)
    pick = np.random.default_rng(1).choice(120, 6, replace=False)
    f = _demand(120, pick[:3], pick[3:])
    tau = ratio * c.max() / np.abs(f).max()
    G = sp.csr_array((c, (t, h)), shape=(120, 120))
    res = dt.tl.qrotg_general(
        G, np.maximum(-f, 0), np.maximum(f, 0), tau=tau, normalize_costs=False, verbose=0
    )
    _check_kkt(t, h, c, f, tau, res["flow"].toarray()[t, h], res["potential"])

    # Direct shortcut cost 1.5 wins over 2-hop detour cost 2.0 near LP limit
    G_tri = sp.csr_array(([1.0, 1.0, 1.5], ([0, 1, 0], [1, 2, 2])), shape=(3, 3))
    for norm in (True, False):
        flow = dt.tl.qrotg_general(G_tri, [1.0, 0, 0], [0, 0, 1.0], tau=1e-3, normalize_costs=norm, verbose=0)["flow"]
        assert np.isclose(flow[0, 2], 1.0) and flow[0, 1] == 0.0


def test_qrotg_general_directed_formats_and_auto_tau():
    G = sp.csr_array((np.ones(3), ([0, 1, 2], [1, 2, 3])), shape=(4, 4))
    res = dt.tl.qrotg_general(G, [0, 0, 0, 1.0], [1.0, 0, 0, 0], tau=1.0, verbose=0)
    assert np.allclose([res["flow"][3, 2], res["flow"][2, 1], res["flow"][1, 0]], 1.0)
    with pytest.raises(ValueError):
        dt.tl.qrotg_general(G, [0, 0, 0, 1.0], [1.0, 0, 0, 0], tau=1.0, directed=True, verbose=0)

    # Dense zero = no edge, masked unmasked zero = edge, self-loops ignored
    D = np.array([[0, 1.0, 0], [1.0, 0, 2.0], [0, 2.0, 0]])
    assert dt.tl.qrotg_general(D, [1.0, 0, 0], [0, 0, 1.0], verbose=0)["flow"][0, 2] == 0
    M = np.ma.masked_array(
        [[0, 0.0, 9, 0], [0.0, 0, 0, 1.0], [9, 0, 0, 1.0], [0, 1.0, 1.0, 0]],
        mask=[[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 1, 0], [1, 0, 0, 1]],
    )
    flow_m = dt.tl.qrotg_general(M, [1.0, 0, 0, 0], [0, 0, 1.0, 0], tau=1.0, normalize_costs=False, verbose=0)["flow"]
    assert np.isclose(flow_m[0, 1], 1.0) and np.isclose(flow_m[3, 2], 1.0)

    G_auto = sp.csr_array((np.ones(7), ([0, 1, 2, 3, 4, 6, 7], [1, 2, 3, 4, 5, 7, 8])), shape=(9, 9))
    out_auto = dt.tl.qrotg_general(G_auto, np.r_[1.0, np.zeros(8)], np.r_[np.zeros(5), 1.0, np.zeros(3)], tau="auto", verbose=0)
    assert out_auto["tau"] == pytest.approx(1.8)


def test_qrotg_general_tiny_sinks_and_invalid_inputs():
    G = sp.csr_array((np.array([1e-6, 1.0, 0.5, 1e-6]), ([0, 0, 0, 0], [1, 2, 3, 4])), shape=(5, 5))
    res = dt.tl.qrotg_general(
        G, [1.0, 0, 0, 0, 0], [0, 1 - 2e-9, 1e-9, 1e-9, 0], tau=100.0, normalize_costs=False, verbose=0
    )
    flow = res["flow"].toarray()
    assert flow[0, 1] == pytest.approx(1 - 2e-9, rel=1e-6)
    assert flow[0, 2] == pytest.approx(1e-9, rel=1e-6)
    assert flow[0, 3] == pytest.approx(1e-9, rel=1e-6)

    with pytest.raises(ValueError):
        dt.tl.qrotg_general(np.ones((2, 2)), [1.0, 0], [0, 2.0], verbose=0)
    with pytest.raises(ValueError):
        dt.tl.qrotg_general(np.ones((2, 2)), [1.0, 0], [0, 1.0], tau=-1.0, verbose=0)


def test_qrotg_disconnected_component_boundary_shift():
    # Disjoint paths 0-1-2 (shorter) and 3-4-5-6 (longer): each source shifts to 0
    G = sp.csr_array((np.ones(5), ([0, 1, 3, 4, 5], [1, 2, 4, 5, 6])), shape=(7, 7))
    pt = dt.tl.qrotg_general(
        G, [0.5, 0, 0, 0.5, 0, 0, 0], [0, 0, 0.5, 0, 0, 0, 0.5], verbose=0
    )["pseudotime"]
    assert pt[0] == pytest.approx(0.0) and pt[3] == pytest.approx(0.0)
    assert pt[6] == pytest.approx(1.0) and 0.0 < pt[2] < 1.0


def test_qrotg_off_lcc_reconnection_vs_median():
    def sym(pairs, n=10, w=1.0):
        rows = [p for a, b in pairs for p in (a, b)]
        cols = [p for a, b in pairs for p in (b, a)]
        return sp.csr_matrix(([w] * len(rows), (rows, cols)), shape=(n, n))

    names = [f"c{i}" for i in range(10)]
    # LCC is {0..5}; {6,7} reconnect uniquely to 5, {8} ties between donors 1 and 5, {9} is unreachable
    intr = sym([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 7)])
    expr = sym([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (1, 8), (5, 8)])

    def make_obj():
        a = ad.AnnData(
            X=np.zeros((10, 2), np.float32),
            obs=pd.DataFrame(
                {"clusters": ["src", "mid", "mid", "mid", "mid", "snk", "isl", "isl", "isl", "isl"]},
                index=names,
            ),
        )
        a.obsp["neighbors_intr_distances"] = intr.copy()
        a.obsp["neighbors_intr_connectivities"] = intr.copy()
        a.uns["neighbors_intr"] = {
            "distances_key": "neighbors_intr_distances",
            "connectivities_key": "neighbors_intr_connectivities",
        }
        a.obsp["neighbors_expr_distances"] = expr.copy()
        a.obsp["neighbors_expr_connectivities"] = expr.copy()
        a.uns["neighbors_expr"] = {
            "distances_key": "neighbors_expr_distances",
            "connectivities_key": "neighbors_expr_connectivities",
        }
        return a

    a_rec = make_obj()
    gr_rec = dt.tl.endpoints(a_rec, ["src"], ["snk"], graph="intr", p_end=0.5, verbose=0)
    with pytest.warns(UserWarning, match="unreachable"):
        dt.tl.qrotg(gr_rec, adata=a_rec, graph="intr", reconnect=True, reconnect_graph="expr", verbose=0)
    pt_rec = a_rec.obs["pseudotime"].to_numpy()
    lcc_med = float(np.median(pt_rec[:6]))
    assert pt_rec[1] < pt_rec[5]
    assert pt_rec[6] == pytest.approx(pt_rec[5]) and pt_rec[7] == pytest.approx(pt_rec[5])
    assert pt_rec[8] == pytest.approx(pt_rec[1])
    assert pt_rec[9] == pytest.approx(lcc_med)

    a_med = make_obj()
    gr_med = dt.tl.endpoints(a_med, ["src"], ["snk"], graph="intr", p_end=0.5, verbose=0)
    dt.tl.qrotg(gr_med, adata=a_med, graph="intr", reconnect=False, verbose=0)
    pt_med = a_med.obs["pseudotime"].to_numpy()
    assert np.allclose(pt_med[6:], lcc_med)


def test_qrotg_superlu_vs_pyamg_agreement(monkeypatch):
    qrotg_mod = importlib.import_module("deltatrace.tl.qrotg")
    ls_mod = importlib.import_module("deltatrace.tl.linear_solver")

    t, h, c = _knn_d(300, 10, 6, 0)
    f = _demand(300, np.arange(10), np.arange(260, 300))
    G = sp.csr_array((c, (t, h)), shape=(300, 300))

    created = []
    monkeypatch.setattr(
        qrotg_mod,
        "_LinearSolver",
        lambda: created.append(ls_mod._LinearSolver(n0=10**9)) or created[-1],
    )
    res_lu = dt.tl.qrotg_general(
        G, np.maximum(-f, 0), np.maximum(f, 0), tau=100.0, normalize_costs=False, verbose=0
    )

    monkeypatch.setattr(
        qrotg_mod,
        "_LinearSolver",
        lambda: created.append(ls_mod._LinearSolver(n0=0, fill=0.0)) or created[-1],
    )
    res_amg = dt.tl.qrotg_general(
        G, np.maximum(-f, 0), np.maximum(f, 0), tau=100.0, normalize_costs=False, verbose=0
    )

    lu_solver, amg_solver = created
    assert lu_solver.counts["amg"] == 0 and lu_solver.counts["lu"] > 0
    assert amg_solver.counts["amg"] > 0 and amg_solver.counts["lu"] == 0

    J_lu = res_lu["flow"].toarray()[t, h]
    J_amg = res_amg["flow"].toarray()[t, h]
    _check_kkt(t, h, c, f, 100.0, J_amg, res_amg["potential"])
    assert np.abs(J_amg - J_lu).max() <= 1e-9 * J_lu.max()


def test_qrotg_pyamg_fallback_to_superlu(monkeypatch):
    qrotg_mod = importlib.import_module("deltatrace.tl.qrotg")
    ls_mod = importlib.import_module("deltatrace.tl.linear_solver")

    t, h, c = _knn_d(200, 10, 6, 5)
    f = _demand(200, np.arange(5), np.arange(180, 200))
    G = sp.csr_array((c, (t, h)), shape=(200, 200))

    created = []
    monkeypatch.setattr(
        qrotg_mod,
        "_LinearSolver",
        lambda: created.append(ls_mod._LinearSolver(n0=0, fill=0.0, rtol=1e-30)) or created[-1],
    )
    res = dt.tl.qrotg_general(
        G, np.maximum(-f, 0), np.maximum(f, 0), tau=100.0, normalize_costs=False, verbose=0
    )
    solver = created[0]
    assert solver.amg is False
    assert solver.counts["amg"] == 0 and solver.counts["lu"] > 0
    _check_kkt(t, h, c, f, 100.0, res["flow"].toarray()[t, h], res["potential"])
