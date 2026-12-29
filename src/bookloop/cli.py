
import argparse
import json
from pathlib import Path

from bookloop.training.manifest import verify_artifact_manifest
from bookloop.training.model_lifecycle import (
    promote_candidate,
    rollback_production,
)


DEFAULT_PRODUCTION_DIR = Path("artifacts/production")


def get_model_parser(subparsers):
    model_parser = subparsers.add_parser(
        "model",
        help="Manage production recommendation models.",
    )

    model_commands = model_parser.add_subparsers(
        dest="model_command",
        required=True,
    )

    model_commands.add_parser(
        "status",
        help="Show the active production model.",
    )

    model_commands.add_parser(
        "versions",
        help="List available production versions.",
    )

    promote_parser = model_commands.add_parser(
        "promote",
        help="Promote a candidate model.",
    )
    promote_parser.add_argument("candidate_dir", type=Path)
    promote_parser.add_argument("--cf-weight", type=float, required=True)
    promote_parser.add_argument(
        "--content-weight",
        type=float,
        required=True,
    )
    promote_parser.add_argument(
        "--feedback-weight",
        type=float,
        default=0.0,
    )
    promote_parser.add_argument(
        "--feedback-scores-path",
        type=Path,
    )
    promote_parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation.",
    )

    rollback_parser = model_commands.add_parser(
        "rollback",
        help="Roll back to a previous production version.",
    )
    rollback_parser.add_argument("version")
    rollback_parser.add_argument(
        "--feedback-scores-path",
        type=Path,
    )
    rollback_parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation.",
    )

    return model_parser

def get_monitoring_parser(subparsers):
    monitoring_parser = subparsers.add_parser(
        "monitoring",
        help="Inspect production monitoring metrics.",
    )

    monitoring_commands = monitoring_parser.add_subparsers(
        dest="monitoring_command",
        required=True,
    )

    monitoring_commands.add_parser(
        "report",
        help="Show request, feedback, and behaviour metrics.",
    )

    return monitoring_parser

def show_status(production_dir):
    active = production_dir / "hybrid"

    print("=== PRODUCTION MODEL ===")

    if not active.is_symlink():
        print("Production is not using a versioned symlink.")
        return 1

    target = active.resolve()

    print("Active version:", target.name)
    print("Active path:", target)

    verification = verify_artifact_manifest(target)
    print("Manifest valid:", verification["valid"])

    config_path = target / "model_config.json"

    if config_path.is_file():
        config = json.loads(config_path.read_text())
    else:
        config = {
            "cf_weight": 0.6,
            "content_weight": 0.4,
            "feedback_weight": 0.0,
        }

    print("Model configuration:")
    print(json.dumps(config, indent=2))

    return 0 if verification["valid"] else 1


def show_versions(production_dir):
    versions_dir = production_dir / "versions"

    if not versions_dir.is_dir():
        print("No production versions directory found.")
        return 1

    active = production_dir / "hybrid"
    active_target = active.resolve() if active.is_symlink() else None

    print("=== PRODUCTION VERSIONS ===")

    for version in sorted(versions_dir.iterdir()):
        if version.is_symlink() or not version.is_dir():
            continue

        is_active = (
            active_target is not None
            and version.resolve() == active_target
        )

        try:
            verification = verify_artifact_manifest(version)
            valid = verification["valid"]
        except (OSError, ValueError):
            valid = False

        marker = " [ACTIVE]" if is_active else ""
        print(
            f"{version.name}{marker} | "
            f"manifest_valid={valid}"
        )

    return 0


def promote_model(args, production_dir):
    candidate = args.candidate_dir

    if not candidate.is_dir():
        print(f"Candidate directory does not exist: {candidate}")
        return 1

    print("=== PROMOTION REVIEW ===")
    print("Candidate:", candidate)
    print("CF weight:", args.cf_weight)
    print("Content weight:", args.content_weight)
    print("Feedback weight:", args.feedback_weight)

    if not args.yes:
        confirmation = input(
            "\nPromote this candidate to production? [y/N]: "
        )
        if confirmation.strip().lower() != "y":
            print("Promotion cancelled.")
            return 0

    try:
        promoted = promote_candidate(
            serving_dir=candidate,
            cf_weight=args.cf_weight,
            content_weight=args.content_weight,
            feedback_weight=args.feedback_weight,
            feedback_scores_path=args.feedback_scores_path,
            production_dir=production_dir,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Promotion failed: {exc}")
        return 1

    print("\nPromotion successful.")
    print("New active version:", promoted.name)
    print("Production path:", production_dir / "hybrid")

    return 0


def rollback_model(args, production_dir):
    print("=== ROLLBACK REVIEW ===")
    print("Target version:", args.version)

    if not args.yes:
        confirmation = input(
            "\nActivate this production version? [y/N]: "
        )
        if confirmation.strip().lower() != "y":
            print("Rollback cancelled.")
            return 0

    try:
        rolled_back = rollback_production(
            target_version=args.version,
            production_dir=production_dir,
            feedback_scores_path=args.feedback_scores_path,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Rollback failed: {exc}")
        return 1

    print("\nRollback successful.")
    print("New active version:", rolled_back.name)
    print("Production path:", production_dir / "hybrid")

    return 0

def show_monitoring_report():
    from bookloop.data.feedback import FeedbackStore
    from bookloop.data.monitoring import MonitoringStore

    monitoring_store = MonitoringStore(
        Path("artifacts/monitoring/monitoring.sqlite3")
    )
    feedback_store = FeedbackStore(
        Path("artifacts/feedback/feedback.sqlite3")
    )

    try:
        report = monitoring_store.get_monitoring_report(
            feedback_store
        )
    except (OSError, ValueError) as exc:
        print(f"Monitoring report failed: {exc}")
        return 1

    print("=== BOOKLOOP MONITORING REPORT ===")
    print(json.dumps(report, indent=2))

    return 0


def main():
    parser = argparse.ArgumentParser(
        prog="bookloop",
        description="BookLoop model lifecycle and monitoring.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    get_model_parser(subparsers)
    get_monitoring_parser(subparsers)

    args = parser.parse_args()

    if args.command == "model":
        production_dir = DEFAULT_PRODUCTION_DIR

        if args.model_command == "status":
            return show_status(production_dir)

        if args.model_command == "versions":
            return show_versions(production_dir)

        if args.model_command == "promote":
            return promote_model(args, production_dir)

        if args.model_command == "rollback":
            return rollback_model(args, production_dir)

    if args.command == "monitoring":
        if args.monitoring_command == "report":
            return show_monitoring_report()

    return 1

if __name__ == "__main__":
    raise SystemExit(main())
