from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"

NOTEBOOKS = sorted(
    path
    for path in EXAMPLES_DIR.rglob("*.ipynb")
    if ".ipynb_checkpoints" not in path.parts
)


def test_example_notebooks_discovered() -> None:
    assert NOTEBOOKS, f"No example notebooks found in {EXAMPLES_DIR}"


@pytest.mark.parametrize(
    "notebook_path",
    NOTEBOOKS,
    ids=lambda p: p.relative_to(EXAMPLES_DIR).as_posix(),
)
def test_example_notebook_runs_without_errors(notebook_path: Path) -> None:
    with notebook_path.open(encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = NotebookClient(
        nb,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()
