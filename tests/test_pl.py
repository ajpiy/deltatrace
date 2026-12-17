"""Headless plotting smoke and contract tests for `deltatrace.pl`."""

import matplotlib.pyplot as plt
import pytest

import deltatrace as dt


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_pl_pseudotime_styles_ax_save_and_key_added(crypt_solved, crypt_integrated, tmp_path):
    a, _ = crypt_solved
    for style in ("quiver", "stream", "none"):
        fig, ax = dt.pl.pseudotime(a, basis="spatial", arrows=style, show=False)
        assert fig is not None and ax is not None
        plt.close(fig)

    _, ax_ext = plt.subplots()
    save_path = tmp_path / "pseudotime.png"
    out = dt.pl.pseudotime(
        a, basis="spatial", arrows="none", ax=ax_ext, save=str(save_path), show=False
    )
    assert out[1] is ax_ext
    assert save_path.exists() and save_path.stat().st_size > 0

    b = crypt_integrated.copy()
    dt.tl.trajectory(
        b, ["progenitor"], ["fate_A", "fate_B"], graph="intr", basis="spatial", key_added="k1", verbose=0
    )
    fig_k, _ = dt.pl.pseudotime(b, basis="spatial", key_added="k1", show=False)
    assert fig_k is not None


def test_pl_velocity(crypt_solved):
    a, _ = crypt_solved
    obs_before = set(a.obs.columns)
    uns_before = set(a.uns.keys())

    fig, ax = dt.pl.velocity(a, basis="spatial", kind="quiver", show=False)
    assert fig is not None and ax is not None
    assert set(a.obs.columns) == obs_before and set(a.uns.keys()) == uns_before


def test_pl_endpoints_standard_and_source_only(crypt_solved, crypt_integrated):
    a, res = crypt_solved
    fig, ax = dt.pl.endpoints(a, res["endpoints"], basis="spatial", show=False)
    assert fig is not None and ax is not None

    gr_src = dt.tl.endpoints(
        crypt_integrated, ["progenitor"], sink_clusters=None, graph="intr", verbose=0
    )
    fig_src, ax_src = dt.pl.endpoints(crypt_integrated, gr_src, basis="spatial", show=False)
    assert fig_src is not None and ax_src is not None


def test_pl_lineages(crypt_solved):
    a, _ = crypt_solved
    fig_ext, ax_ext = plt.subplots()
    out = dt.pl.lineages(a, basis="spatial", confidence_alpha=True, ax=ax_ext, show=False)
    assert out[0] is fig_ext and out[1] is ax_ext


def test_pl_cluster_trajectory_basis_and_dag(crypt_solved):
    a, _ = crypt_solved
    fig_sp, ax_sp = dt.pl.cluster_trajectory(a, basis="spatial", edge_labels=True, show=False)
    fig_dag, ax_dag = dt.pl.cluster_trajectory(a, layout="dag", show=False)
    assert fig_sp is not None and ax_sp is not None
    assert fig_dag is not None and ax_dag is not None


def test_pl_lineage_profiles_curves_and_heatmap(crypt_solved, tmp_path):
    a, _ = crypt_solved
    feats = ["stem", "mature", "marker_A", "marker_B"]

    # 1. Multi-feature curves directly from AnnData (+ window highlight)
    fig_c, axes_c = dt.pl.lineage_profiles(
        a,
        features=feats,
        kind="curves",
        window=(0.4, 1.0),
        show_window=True,
        ncols=2,
        show=False,
    )
    assert fig_c is not None and len(axes_c) == 4
    plt.close(fig_c)

    # 2. Single-feature curve onto external ax from canonical vs row-shuffled DataFrame
    df_se = dt.tl.lineage_profiles(a, features=feats, return_se=True, n_grid=41, verbose=0)
    df_shuf = df_se.sample(frac=1.0, random_state=3).reset_index(drop=True)
    fig_ext, ax_ext = plt.subplots()
    out_single = dt.pl.lineage_profiles(df_se, features="marker_A", kind="curves", ax=ax_ext, show=False)
    fig_sh, ax_sh = plt.subplots()
    dt.pl.lineage_profiles(df_shuf, features="marker_A", kind="curves", ax=ax_sh, show=False)
    assert out_single[0] is fig_ext and out_single[1] is ax_ext
    for l1, l2 in zip(ax_ext.lines, ax_sh.lines, strict=True):
        assert list(l1.get_ydata()) == list(l2.get_ydata())
    plt.close(fig_ext)
    plt.close(fig_sh)

    # 2b. Deferred-SE auto-ranking (features=None, ci>0 on AnnData) matches precomputed DataFrame
    df_all = dt.tl.lineage_profiles(a, features=None, return_se=True, n_grid=31, verbose=0)
    fig_ad, axes_ad = dt.pl.lineage_profiles(a, features=None, kind="curves", n_top=2, n_grid=31, show=False)
    fig_df, axes_df = dt.pl.lineage_profiles(df_all, features=None, kind="curves", n_top=2, show=False)
    assert [ax.get_title() for ax in axes_ad] == [ax.get_title() for ax in axes_df]
    plt.close(fig_ad)
    plt.close(fig_df)

    # 3. Multi-lineage cascade heatmap with plain lineage column headers & window ranking
    save_hm = tmp_path / "cascade.png"
    fig_hm, ax_hm = dt.pl.lineage_profiles(
        df_se,
        kind="heatmap",
        n_top=4,
        window=(0.4, 1.0),
        show_window=True,
        show_scores=True,
        save=str(save_hm),
        show=False,
    )
    assert fig_hm is not None and ax_hm is not None
    assert save_hm.exists() and save_hm.stat().st_size > 0
    hdr_texts = {t.get_text() for t in ax_hm.texts}
    assert set(a.uns["path_lineages"]).issubset(hdr_texts)
    assert len(ax_hm.get_yticklabels()) == 4
    plt.close(fig_hm)


def test_pl_no_leaked_figures(crypt_solved):
    a, _ = crypt_solved
    plt.close("all")
    fig, _ = dt.pl.pseudotime(a, basis="spatial", arrows="none", show=False)
    assert plt.get_fignums() == [fig.number]
    plt.close(fig)
    assert plt.get_fignums() == []
