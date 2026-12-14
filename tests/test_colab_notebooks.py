from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import nbformat as nbf
from ruff.__main__ import find_ruff_bin

from ecom_lakehouse.colab_sync import generate_pyspark_notebooks


def test_pyspark_and_eda_notebooks_are_valid_and_free_of_undefined_names(tmp_path: Path):
    nb_paths = generate_pyspark_notebooks(tmp_path)
    assert len(nb_paths) == 4
    eda_path = tmp_path / "notebooks" / "local_eda" / "01_executive_eda_and_covid_shift.ipynb"
    assert eda_path.exists()

    ruff_bin = find_ruff_bin()
    for p in [*nb_paths, eda_path]:
        nb = nbf.read(p, as_version=4)
        nbf.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 3
        combined_src = "\n\n".join(c.source for c in code_cells)
        ast.parse(combined_src, filename=p.name)

        # Verify zero undefined names (F821) across the standalone notebook concatenated script!
        joined_py = tmp_path / f"{p.stem}_check.py"
        joined_py.write_text(combined_src, encoding="utf-8")
        proc = subprocess.run(
            [ruff_bin, "check", "--select", "F821", str(joined_py)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Undefined name / syntax error in {p.name}:\n{proc.stdout}\n{proc.stderr}"
        assert "F.monotonically_increasing_id" not in combined_src, "Must not call overflowing F.monotonically_increasing_id()"
