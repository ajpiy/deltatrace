"""Preprocessing namespace (``deltatrace.pp``): spatial distances and graph integration."""

from .integrate import integrate
from .wasserstein import wasserstein

__all__ = ["wasserstein", "integrate"]
