from __future__ import annotations

from pathlib import Path

import nbformat

NOTEBOOK_PATH = Path("notebooks/run_on_colab.ipynb")


def test_colab_notebook_is_valid_nbformat() -> None:
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)

    code_cells = [cell for cell in nb.cells if cell.cell_type == "code"]
    assert len(code_cells) == 6
    assert all(cell.source.strip() for cell in code_cells)
