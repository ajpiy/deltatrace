"""DeltaTrace: spatially regularized trajectory inference for single-cell and spatial transcriptomics."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from . import datasets, pl, pp, tl

__all__ = ["pp", "tl", "pl", "datasets", "__version__"]

try:
    # single source of truth: the version declared in pyproject.toml
    __version__ = _pkg_version("deltatrace")
except PackageNotFoundError:          # running from a source tree, not installed
    __version__ = "0.0.0+unknown"
