"""Normalize notebook metadata for current nbformat compatibility."""

from pathlib import Path

import nbformat
from nbformat.validator import normalize


def main() -> None:
    """Add missing cell identifiers without changing notebook content."""

    total_changes = 0
    for path in sorted(Path("notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        changes, normalized = normalize(notebook)
        nbformat.write(normalized, path)
        total_changes += changes
        print(f"{path.name}: {changes} normalization changes")
    print(f"Total normalization changes: {total_changes}")


if __name__ == "__main__":
    main()
