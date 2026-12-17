"""Sphinx configuration for DeltaTrace Read the Docs documentation."""

from __future__ import annotations

import shutil
from pathlib import Path

import deltatrace as dt

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent

# Stage example notebooks and README assets from the repository root so git holds
# a single source of truth without duplicating large .ipynb or .png files.
_TUTORIALS_DIR = DOCS_DIR / "tutorials"
_TUTORIALS_DIR.mkdir(exist_ok=True)
for _nb in ("quickstart.ipynb", "single_cell_rna_seq.ipynb", "spatial_transcriptomics.ipynb"):
    shutil.copy2(REPO_ROOT / "examples" / _nb, _TUTORIALS_DIR / _nb)

_ASSETS_DIR = DOCS_DIR / "_static" / "assets"
_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
for _img in ("DeltaTrace_cover.png", "method_overview.png"):
    shutil.copy2(REPO_ROOT / "assets" / _img, _ASSETS_DIR / _img)

project = "DeltaTrace"
author = "Avery J. Paulsen"
copyright = "2026, Avery J. Paulsen"
version = dt.__version__
release = dt.__version__

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

# Render pre-executed tutorial notebooks directly without re-running on RTD builders
nb_execution_mode = "off"
nb_merge_streams = True
myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "html_image",
]

# Napoleon / Autodoc settings for NumPy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_param = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]

html_theme = "sphinx_book_theme"
html_title = f"DeltaTrace v{dt.__version__}"
html_static_path = ["_static"]
html_logo = "_static/assets/DeltaTrace_cover.png"

html_theme_options = {
    "repository_url": "https://github.com/ajpiy/deltatrace",
    "repository_branch": "main",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
}
