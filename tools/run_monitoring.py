"""Build a monitoring baseline or evaluate a new transaction batch."""

import argparse
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (
    build_reference_profile,
    load_default_predictor,
    load_reference_profile,
    monitor_batch,
    save_json,
)


DEFAULT_REFERENCE_DATA = PROJECT_ROOT / "data" / "processed" / "validation.csv"
DEFAULT_REFERENCE_PROFILE = (
    PROJECT_ROOT / "reports" / "outputs" / "monitoring_reference.json"
)
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "outputs" / "latest_monitoring_report.json"


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for baseline creation and batch monitoring."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-reference",
        action="store_true",
        help="Build a reference profile instead of monitoring a current batch.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Current CSV to monitor. Required unless --build-reference is used.",
    )
    parser.add_argument(
        "--reference-data",
        type=Path,
        default=DEFAULT_REFERENCE_DATA,
        help="CSV used to build the reference profile.",
    )
    parser.add_argument(
        "--reference-profile",
        type=Path,
        default=DEFAULT_REFERENCE_PROFILE,
        help="Path to the saved monitoring reference JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path for the generated monitoring report JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the requested monitoring workflow."""

    arguments = parse_arguments()
    predictor = load_default_predictor()

    if arguments.build_reference:
        reference_data = pd.read_csv(arguments.reference_data)
        profile = build_reference_profile(predictor, reference_data)
        save_json(profile, arguments.reference_profile)
        print(f"Monitoring reference saved to: {arguments.reference_profile}")
        print(f"Reference rows: {profile['reference_rows']:,}")
        print(f"Reference review rate: {profile['reference_review_rate']:.3%}")
        return

    if arguments.input is None:
        raise SystemExit("--input is required unless --build-reference is used.")
    current_data = pd.read_csv(arguments.input)
    profile = load_reference_profile(arguments.reference_profile)
    report = monitor_batch(predictor, profile, current_data)
    save_json(report, arguments.output)
    print(f"Monitoring report saved to: {arguments.output}")
    print(f"Overall status: {report['overall_status']}")
    print(f"Alerts: {len(report['alerts'])}")


if __name__ == "__main__":
    main()
