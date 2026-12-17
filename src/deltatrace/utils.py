"""Shared logging, key resolution, and AnnData validation helpers."""

from __future__ import annotations

import functools
import inspect
import os
import sys
import time
from contextlib import contextmanager
from typing import Any

EPS = 1e-12
_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

_depth = 0
_level = 0
_in_step = False


# ---------------------------------------------------------------------------
# Stage logging
# ---------------------------------------------------------------------------
def resolve(verbose) -> int:
    """Map ``verbose`` (bool or int) onto the 0/1/2 scale."""
    if verbose is None or verbose is False:
        return 0
    if verbose is True:
        return 2
    try:
        level = int(verbose)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"verbose must be a bool or an int in 0..2, got {verbose!r}"
        ) from exc
    if level != verbose:
        raise TypeError(
            f"verbose must be a bool or an int in 0..2, got {verbose!r}"
        )
    return max(0, min(2, level))


def _is_terminal() -> bool:
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _fmt(seconds: float) -> str:
    if seconds >= 60:
        total_sec = round(seconds)
        m, s = divmod(total_sec, 60)
        if m >= 60:
            h, m = divmod(m, 60)
            return f"{int(h)} h {int(m)} m"
        return f"{int(m)} m {int(s)} s"
    if seconds >= 1:
        return f"{seconds:.1f} s"
    return f"{seconds:.2f} s"


def detail(msg: str) -> None:
    """Print an indented detail line when verbosity is >= 2."""
    if _level >= 2:
        print(f"  {msg.strip()}" if _in_step else msg.strip(), flush=True)


def wants_detail() -> bool:
    """Return True when :func:`detail` will emit output."""
    return _level >= 2


@contextmanager
def step(message: str, verbose):
    """Time one stage and report ``message ... finished (t)`` or ``failed (t)``."""
    global _level, _in_step
    lvl = resolve(verbose)
    prev, _level = _level, lvl
    prev_in, _in_step = _in_step, True
    try:
        if lvl == 0:
            yield
            return
        print(
            f"{message} ...{'' if lvl >= 2 else ' '}",
            end="\n" if lvl >= 2 else "",
            flush=_is_terminal(),
        )
        t0 = time.perf_counter()
        try:
            yield
        except BaseException:
            _close(f"failed ({_fmt(time.perf_counter() - t0)})", lvl)
            raise
        else:
            _close(f"finished ({_fmt(time.perf_counter() - t0)})", lvl)
    finally:
        _level = prev
        _in_step = prev_in


def _close(what: str, lvl: int) -> None:
    print(f"  {what}" if lvl >= 2 else what, flush=True)


@contextmanager
def task(verbose):
    """Wrap a public entry point and emit a single trailing ``done.``."""
    global _depth, _level
    lvl = resolve(verbose)
    _depth += 1
    prev, _level = _level, lvl
    ok = True
    try:
        yield lvl
    except BaseException:
        ok = False
        raise
    finally:
        _depth -= 1
        _level = prev
        if ok and _depth == 0 and lvl > 0:
            print("done.", flush=True)


def stage(message=None):
    """Decorate a public stage with uniform timing/verbosity logging."""

    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                bound = sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                verbose = bound.arguments.get("verbose", 1)
                msg = message(bound.arguments) if callable(message) else message
            except TypeError:
                verbose = 1
                msg = message if not callable(message) else "working"
            with task(verbose) as lvl:
                if msg is None:
                    return fn(*args, **kwargs)
                with step(msg, lvl):
                    return fn(*args, **kwargs)

        return wrapper

    return deco


def container():
    """Decorator for a stage that composes child stages without its own heading."""
    return stage(None)


# ---------------------------------------------------------------------------
# AnnData key, label, and basis helpers
# ---------------------------------------------------------------------------
def _suffix(key_added: str | None) -> str:
    return "" if key_added is None else f"_{key_added}"


def _stored_graphs(adata) -> list[str]:
    """Names of graphs stored as ``neighbors_<graph>``."""
    return [
        k.removeprefix("neighbors_").removesuffix("_distances")
        for k in adata.obsp
        if k.startswith("neighbors_")
        and k.endswith("_distances")
        and k != "neighbors_distances"
    ]


def _resolve_graph(adata, graph: str | None = None) -> str:
    """Resolve stored graph ``neighbors_<graph>``, auto-detecting when ``graph`` is None."""
    if graph is not None:
        if f"neighbors_{graph}" not in adata.uns and f"neighbors_{graph}_distances" not in adata.obsp:
            stored = _stored_graphs(adata)
            raise ValueError(
                f"No graph {graph!r} in this object (neighbors_{graph}); it holds "
                f"{stored if stored else 'none'}. 'intr' is built by "
                f"dt.pp.integrate(adata, adata_dist), 'expr' also by dt.pp.integrate(adata)."
            )
        return graph
    candidates = _stored_graphs(adata)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            "No DeltaTrace graph found: run dt.pp.integrate(adata, adata_dist), or "
            "dt.pp.integrate(adata) without spatial input."
        )
    raise ValueError(
        f"Multiple integrated graphs found: {candidates}. Pass graph= explicitly."
    )


def _resolve_basis(adata, basis: str):
    """Return embedding coordinates for ``basis`` from ``adata.obsm``."""
    key = f"X_{basis}"
    if key in adata.obsm:
        return adata.obsm[key]
    if basis in adata.obsm:
        return adata.obsm[basis]
    raise KeyError(
        f"Coordinates for '{basis}' not found in obsm. "
        f"Expected 'X_{basis}' or '{basis}'. Compute it first."
    )


def _as_labels(clusters, name: str) -> list[str]:
    """Convert cluster specification into a list of string labels."""
    if isinstance(clusters, str):
        return [clusters]
    try:
        return [str(c) for c in clusters]
    except TypeError:
        raise TypeError(f"{name} must be a list of cluster labels, got {clusters!r}") from None


def _check_labels(adata, cluster_key: str, **roles) -> None:
    """Validate ``obs[cluster_key]``, unique ``obs_names``, and requested cluster labels."""
    if cluster_key not in adata.obs:
        raise KeyError(
            f"No column {cluster_key!r} in adata.obs to read the cluster labels from. Pass "
            f"cluster_key=<column>; obs has {list(adata.obs.columns)[:12]}."
        )
    if not adata.obs_names.is_unique:
        dup = adata.obs_names[adata.obs_names.duplicated()].unique()
        raise ValueError(
            f"adata.obs_names repeats {len(dup)} name(s), e.g. {list(dup[:5])}: make "
            "them unique (AnnData.obs_names_make_unique)."
        )
    col = adata.obs[cluster_key]
    present = {str(c) for c in col.unique()}
    for role, clusters in roles.items():
        missing = [c for c in (clusters or []) if c not in present]
        if missing:
            shown = sorted(present)[:25]
            raise ValueError(
                f"{role} {missing} not found in obs[{cluster_key!r}], whose labels are "
                f"{shown}{' ...' if len(present) > len(shown) else ''}."
            )


def _is_positional_index(names) -> bool:
    """True if ``names`` is a default 0, 1, 2, ... index."""
    import pandas as pd

    if isinstance(names, pd.RangeIndex):
        return names.start == 0 and names.step == 1
    if isinstance(names, pd.Index):
        n = len(names)
        return n == 0 or (
            str(names[0]) == "0"
            and names.astype(str).equals(pd.RangeIndex(n).astype(str))
        )
    it = iter(names)
    first = next(it, None)
    if first is None:
        return True
    return str(first) == "0" and all(str(nm) == str(i) for i, nm in enumerate(it, start=1))


def _require_flow(adata: Any, flow_key: str | None = None, key_added: str | None = None) -> dict:
    """Validate and return the solved flow dictionary from ``adata.uns``."""
    sfx = _suffix(key_added)
    fk = flow_key or f"dt_flow{sfx}"
    fl = adata.uns.get(fk)
    if fl is None:
        raise ValueError(
            f"No flow data in adata.uns['{fk}']. Run dt.tl.qrotg() "
            f"(with matching key_added) first."
        )
    if "J" not in fl or "edges" not in fl:
        raise ValueError(f"adata.uns['{fk}'] must contain 'J' and 'edges'.")
    return fl
