# API Reference

**DeltaTrace** follows Scanpy's namespace layout (`dt.pp`, `dt.tl`, `dt.pl`, `dt.datasets`), and every stage composed by {func}`deltatrace.tl.trajectory` is also callable individually.

| Namespace | Public Functions & Classes |
|-----------|----------------------------|
| **`dt.pp`** | {func}`~deltatrace.pp.wasserstein`, {func}`~deltatrace.pp.integrate` |
| **`dt.tl`** | {func}`~deltatrace.tl.trajectory`, {func}`~deltatrace.tl.endpoints`, {class}`~deltatrace.tl.CellGraph`, {func}`~deltatrace.tl.qrotg`, {func}`~deltatrace.tl.qrotg_general`, {func}`~deltatrace.tl.compute_velocity_grid`, {func}`~deltatrace.tl.lineages`, {func}`~deltatrace.tl.terminality`, {func}`~deltatrace.tl.cluster_trajectory`, {func}`~deltatrace.tl.lineage_profiles` |
| **`dt.pl`** | {func}`~deltatrace.pl.pseudotime`, {func}`~deltatrace.pl.velocity`, {func}`~deltatrace.pl.endpoints`, {func}`~deltatrace.pl.lineages`, {func}`~deltatrace.pl.cluster_trajectory`, {func}`~deltatrace.pl.lineage_profiles` |
| **`dt.datasets`** | {func}`~deltatrace.datasets.crypt` |

---

## Preprocessing (`dt.pp`)

```{eval-rst}
.. module:: deltatrace.pp

.. autofunction:: wasserstein
.. autofunction:: integrate
```

---

## Tools (`dt.tl`)

```{eval-rst}
.. module:: deltatrace.tl

.. autofunction:: trajectory
.. autofunction:: endpoints
.. autoclass:: CellGraph
   :members:
.. autofunction:: qrotg
.. autofunction:: qrotg_general
.. autofunction:: compute_velocity_grid
.. autofunction:: lineages
.. autofunction:: terminality
.. autofunction:: cluster_trajectory
.. autofunction:: lineage_profiles
```

---

## Plotting (`dt.pl`)

```{eval-rst}
.. module:: deltatrace.pl

.. autofunction:: pseudotime
.. autofunction:: velocity
.. autofunction:: endpoints
.. autofunction:: lineages
.. autofunction:: cluster_trajectory
.. autofunction:: lineage_profiles
```

---

## Synthetic Datasets (`dt.datasets`)

```{eval-rst}
.. module:: deltatrace.datasets

.. autofunction:: crypt
```
