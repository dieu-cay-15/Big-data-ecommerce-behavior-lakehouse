param(
    [Parameter(Position=0)]
    [ValidateSet("setup", "smoke", "test", "lint", "dashboard", "bundle", "download-oct", "download-all")]
    [string]$Task = "smoke"
)

$ErrorActionPreference = "Stop"

switch ($Task) {
    "setup" {
        uv sync --python 3.12 --extra dev
    }
    "smoke" {
        uv run ecom smoke
    }
    "test" {
        uv run pytest -v
    }
    "lint" {
        uv run ruff check src tests app
    }
    "dashboard" {
        uv run streamlit run app/dashboard.py
    }
    "bundle" {
        uv run ecom export-colab-bundle
    }
    "download-oct" {
        uv run ecom download --months 2019-10
    }
    "download-all" {
        uv run ecom download --months all
    }
}
