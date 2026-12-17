# DeltaTrace

```{image} _static/assets/DeltaTrace_cover.png
:alt: DeltaTrace
:width: 480px
:align: center
:class: dark-light
```

**DeltaTrace** is a trajectory inference (TI) method regularized by spatial distance for single-cell RNA sequencing (scRNA-seq) and spatial transcriptomics (ST) data. It infers continuous cellular pseudotime, directed state-transition flow, and probabilistic lineage assignments using quadratically regularized graph optimal transport ([QROTG](https://doi.org/10.1137/17M1132665)).

DeltaTrace runs on an **integrated** cell graph, where two cells remain connected only if they are close both in gene expression and in physical tissue space. The same pipeline also runs on the expression kNN graph alone when no spatial prior is available.

```{image} _static/assets/method_overview.png
:alt: DeltaTrace Method Overview
:width: 100%
:align: center
:class: dark-light
```

## Key Innovations

1. **Spatial regularization across modalities**: For new or existing scRNA-seq with a matched ST dataset, DeltaTrace computes the *Earth Mover's distance* (`dt.pp.wasserstein`) between single-cell spot-mapping distributions to bring spatial proximity directly into scRNA-seq trajectory inference; for cell-resolution ST, physical distances come directly from tissue coordinates.
2. **Fast, exact dual QROTG solver**: Transport runs directly on the integrated cell graph rather than a learned low-dimensional embedding. Solving the strictly convex dual problem via a Numba-accelerated trust-region + SuperLU/PyAMG Newton solver returns cellular pseudotime and directed edge flow without neural network training or multi-timepoint data, scaling to $10^6$ cells in under 5 minutes (< 7 GB RAM).

## Installation

DeltaTrace requires Python >= 3.12.

```bash
conda create -n deltatrace python=3.13 pip
conda activate deltatrace
pip install "git+https://github.com/ajpiy/deltatrace.git"
```

## Inputs

- **`adata`**: preprocessed cells (`AnnData`), with cluster labels in `obs["clusters"]` (or pass `cluster_key=`) and a Scanpy neighbor graph (from `scanpy.pp.neighbors`).
- **`adata_dist`** *(optional)*: observed or inferred cell-cell distances, as an `AnnData` whose `X` holds the `(n_cells, n_cells)` matrix (or a labeled `DataFrame`, or the condensed output of `dt.pp.wasserstein`), indexed by `adata`'s cell names:
  - *scRNA-seq with a matched ST section*: map cells to spots (e.g. Tangram), then run `dt.pp.wasserstein` ([scRNA-seq + matched ST tutorial](tutorials/single_cell_rna_seq.ipynb)).
  - *ST at cell resolution*: Euclidean distance between cell coordinates ([Spatial transcriptomics tutorial](tutorials/spatial_transcriptomics.ipynb)).

## Minimal Usage

```python
import deltatrace as dt

# 1. Build expression ("expr") and spatially integrated ("intr") graphs
ad_intg = dt.pp.integrate(adata, adata_dist)

# 2. Run endpoints -> qrotg -> velocity grid -> absorbing Markov lineages
dt.tl.trajectory(ad_intg, sources, sinks, graph="intr")  # source/sink cluster label lists; sinks optional

# 3. Plot pseudotime + velocity field and committed lineages
dt.pl.pseudotime(ad_intg)
dt.pl.lineages(ad_intg)

# 4. Coarse-grained cluster pathways & flow-weighted lineage profiles
dt.tl.cluster_trajectory(ad_intg)
dt.pl.cluster_trajectory(ad_intg)

profiles = dt.tl.lineage_profiles(ad_intg, return_se=True)
dt.pl.lineage_profiles(profiles, kind="curves")
dt.pl.lineage_profiles(profiles, kind="heatmap")
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

Quickstart (synthetic crypt) <tutorials/quickstart>
scRNA-seq + matched ST <tutorials/single_cell_rna_seq>
Spatial transcriptomics <tutorials/spatial_transcriptomics>
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

API Reference <api>
```
