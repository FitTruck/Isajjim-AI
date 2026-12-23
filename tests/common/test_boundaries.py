"""Keep the split one-way: boxer -> common <- gemini, with api on top."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("package,forbidden", [
    ("common", {"boxer", "gemini", "api"}),
    ("gemini", {"boxer", "api"}),
    ("boxer", {"gemini", "api"}),
])
def test_package_does_not_import(package, forbidden):
    files = list((ROOT / package).glob("**/*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            bad = {n for n in names if n.split(".")[0] in forbidden}
            assert not bad, f"{path.relative_to(ROOT)} imports {bad}"
