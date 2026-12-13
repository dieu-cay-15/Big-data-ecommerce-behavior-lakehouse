from __future__ import annotations

import ast
from pathlib import Path

import nbformat as nbf

from ecom_lakehouse.colab_sync import generate_pyspark_notebooks


def test_pyspark_and_eda_notebooks_are_valid_and_parseable(tmp_path: Path):
    nb_paths = generate_pyspark_notebooks(tmp_path)
    assert len(nb_paths) == 4
    eda_path = tmp_path / "notebooks" / "local_eda" / "01_executive_eda_and_covid_shift.ipynb"
    assert eda_path.exists()

    for p in [*nb_paths, eda_path]:
        nb = nbf.read(p, as_version=4)
        nbf.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 3
        for idx, cell in enumerate(code_cells):
            ast.parse(cell.source, filename=f"{p.name}:cell_{idx}")
