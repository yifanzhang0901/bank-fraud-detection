"""Check saved notebooks, model files and sample predictions."""

import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.helpers import score_uploaded_frame
from src import load_default_predictor


def audit_notebooks() -> list[dict]:
    """Check execution state, errors, and cell identifiers in every notebook."""

    summaries = []
    for path in sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [
            cell
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
            and "".join(cell.get("source", [])).strip()
        ]
        summary = {
            "notebook": path.name,
            "code_cells": len(code_cells),
            "unexecuted": sum(
                cell.get("execution_count") is None for cell in code_cells
            ),
            "error_outputs": sum(
                output.get("output_type") == "error"
                for cell in code_cells
                for output in cell.get("outputs", [])
            ),
            "missing_cell_ids": sum(
                "id" not in cell for cell in notebook.get("cells", [])
            ),
        }
        if any(
            summary[key]
            for key in ("unexecuted", "error_outputs", "missing_cell_ids")
        ):
            raise RuntimeError(f"Notebook audit failed: {summary}")
        summaries.append(summary)
    return summaries


def audit_json_artifacts() -> int:
    """Confirm that every tracked report JSON artifact is readable."""

    paths = sorted((PROJECT_ROOT / "reports" / "outputs").glob("*.json"))
    for path in paths:
        json.loads(path.read_text(encoding="utf-8"))
    return len(paths)


def main() -> None:
    """Run all non-destructive project integrity checks."""

    notebook_summaries = audit_notebooks()
    json_count = audit_json_artifacts()
    predictor = load_default_predictor()

    sample_path = PROJECT_ROOT / "examples" / "sample_transactions.csv"
    sample = pd.read_csv(sample_path)
    scored = score_uploaded_frame(predictor, sample)

    monitoring_path = (
        PROJECT_ROOT / "reports" / "outputs" / "latest_monitoring_report.json"
    )
    monitoring = json.loads(monitoring_path.read_text(encoding="utf-8"))

    print(f"Notebooks passed: {len(notebook_summaries)}")
    print(f"JSON artifacts passed: {json_count}")
    print(f"Model verified: {predictor.model_name}")
    print(f"Feature count: {len(predictor.feature_order)}")
    print(f"Sample rows scored: {len(scored)}")
    print(f"Monitoring status: {monitoring['overall_status']}")
    print(f"Monitoring alerts: {len(monitoring['alerts'])}")
    print("Project audit: PASS")


if __name__ == "__main__":
    main()
