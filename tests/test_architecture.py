"""Package layout and public API export invariants."""

from __future__ import annotations

from pathlib import Path

import deltatrace as dt

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "deltatrace"


def test_no_underscore_prefixed_module_files():
    bad = [
        p.relative_to(SRC_ROOT).as_posix()
        for p in SRC_ROOT.rglob("*.py")
        if p.name.startswith("_") and p.name != "__init__.py"
    ]
    assert bad == []


def test_core_public_exports():
    assert dt.__all__ == ["pp", "tl", "pl", "datasets", "__version__"]
    assert dt.pp.__all__ == ["wasserstein", "integrate"]
    assert dt.tl.__all__ == [
        "trajectory",
        "endpoints",
        "CellGraph",
        "qrotg",
        "qrotg_general",
        "compute_velocity_grid",
        "lineages",
        "terminality",
        "cluster_trajectory",
        "lineage_profiles",
    ]
    assert dt.pl.__all__ == [
        "pseudotime",
        "velocity",
        "endpoints",
        "lineages",
        "cluster_trajectory",
        "lineage_profiles",
    ]
    assert dt.datasets.__all__ == ["crypt"]
