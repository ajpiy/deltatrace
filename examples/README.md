# Examples

| Notebook | Modality | Description |
| :--- | :--- | :--- |
| [`quickstart.ipynb`](quickstart.ipynb) | Synthetic benchmark | **Start here.** Self-contained walkthrough: spatial graph blending (`p_keep`), trajectory inference (`tl.trajectory` / `tl.qrotg`), velocity fields, cluster trajectories, flow-weighted lineage profiles (`tl/pl.lineage_profiles`), and unsupervised sink discovery on synthetic crypt data. |
| [`single_cell_rna_seq.ipynb`](single_cell_rna_seq.ipynb) | scRNA-seq + matched ST | Template for dissociated scRNA-seq without tissue coordinates. Demonstrates cell-to-spot mapping (e.g., Tangram), Wasserstein distance (`dt.pp.wasserstein`), cluster trajectory abstraction, and unsupervised fate discovery. Pre-rendered on mouse liver differentiation. |
| [`spatial_transcriptomics.ipynb`](spatial_transcriptomics.ipynb) | Spatial transcriptomics | Template for single-cell-resolution ST (MERFISH, Stereo-seq, Xenium, Slide-seq). Demonstrates pairwise spatial distance calculation, endpoint sampling, QROTG flow (`tl.qrotg`), streamline velocity fields, and flow-weighted lineage expression profiles. Pre-rendered on axolotl brain Stereo-seq data. |


## Data

- **`quickstart.ipynb`**: Self-contained, data generated via `dt.datasets.crypt()`.
- **`single_cell_rna_seq.ipynb`**: Template pre-rendered on mouse liver; point at your scRNA-seq and spatial AnnData files (Tangram is optional; install via `pip install tangram-sc` if cell-to-spot mapping is needed).
- **`spatial_transcriptomics.ipynb`**: Template pre-rendered on axolotl Stereo-seq data; point `adata = sc.read_h5ad(...)` at your AnnData with coordinates in `obsm["spatial"]`.

