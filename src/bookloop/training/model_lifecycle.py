import json
import os
import shutil
import uuid
from pathlib import Path

from datetime import datetime, timezone

from bookloop.recommenders.hybrid import HybridRecommender

from bookloop.training.manifest import (
    create_artifact_manifest,
    verify_artifact_manifest,
)


def initialize_production_versions(
    production_dir: str | Path = "artifacts/production",
) -> Path:
    """Safely migrate the current production model to versioned storage."""

    production_dir = Path(production_dir)
    active_dir = production_dir / "hybrid"
    versions_dir = production_dir / "versions"
    legacy_dir = versions_dir / "legacy"
    original_backup = production_dir / "hybrid.pre-migration-backup"

    if active_dir.is_symlink():
        raise ValueError(
            "Production is already using a symlink. "
            "Initialization has already been performed."
        )

    if not active_dir.is_dir():
        raise FileNotFoundError(
            f"Production model directory does not exist: {active_dir}"
        )

    if legacy_dir.exists():
        raise FileExistsError(
            f"Legacy version already exists: {legacy_dir}"
        )

    if original_backup.exists():
        raise FileExistsError(
            f"Original production backup already exists: {original_backup}"
    )

    versions_dir.mkdir(parents=True, exist_ok=True)

    staging_dir = versions_dir / f".legacy-staging-{uuid.uuid4().hex}"
    temporary_link = production_dir / f".hybrid-link-{uuid.uuid4().hex}"

    try:
        # Preserve the original while preparing the versioned copy.
        shutil.copytree(active_dir, staging_dir)
        # Generate and verify the legacy model's integrity manifest.
        create_artifact_manifest(staging_dir)
        verification = verify_artifact_manifest(staging_dir)

        if not verification["valid"]:
            raise ValueError(
                f"Legacy artifact verification failed: {verification}"
            )

        # Publish the verified version without replacing existing data.
        staging_dir.rename(legacy_dir)

        # Prepare a relative symlink to keep the production directory portable.
        temporary_link.symlink_to(
            Path("versions") / "legacy",
            target_is_directory=True,
        )

        # Atomically replace the active directory with the symlink.
        # Keep the original directory until the switch succeeds.
        active_dir.rename(original_backup)

        try:
            os.replace(temporary_link, active_dir)
        except Exception:
            # Restore the original production directory if switching fails.
            original_backup.rename(active_dir)
            raise

        # The verified legacy copy is now active.
        # preserve the original production dirctory for recovery.


        return legacy_dir

    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        if temporary_link.is_symlink():
            temporary_link.unlink()



def promote_candidate(
    serving_dir: str | Path,
    cf_weight: float,
    content_weight: float,
    feedback_weight: float = 0.0,
    feedback_scores_path: str | Path | None = None,
    production_dir: str | Path = "artifacts/production",
) -> Path:
    """Validate and atomically activate a new production model version."""

    serving_dir = Path(serving_dir)
    production_dir = Path(production_dir)

    active_dir = production_dir / "hybrid"
    versions_dir = production_dir / "versions"

    if not active_dir.is_symlink():
        raise ValueError(
            "Production must use a symlink before promoting candidates."
        )

    if not active_dir.resolve().is_dir():
        raise FileNotFoundError(
            "The active production version does not exist."
        )

    if active_dir.resolve().parent != versions_dir.resolve():
        raise ValueError(
            "The active production symlink must point directly "
            "to a version inside the versions directory."
        )

    if not serving_dir.is_dir():
        raise FileNotFoundError(
            f"Serving artifacts not found: {serving_dir}"
        )

    if not 0 <= cf_weight <= 1 or not 0 <= content_weight <= 1:
        raise ValueError("Hybrid weights must be between 0 and 1.")

    if not abs(cf_weight + content_weight - 1.0) <= 1e-9:
        raise ValueError("CF and content weights must sum to 1.")

    if not 0 <= feedback_weight < 1:
        raise ValueError("Feedback weight must be between 0 and 1.")

    if feedback_weight > 0 and feedback_scores_path is None:
        raise ValueError(
            "feedback_scores_path is required when feedback is enabled."
        )

    # Verify the source candidate before copying it.
    verification = verify_artifact_manifest(serving_dir)

    if not verification["valid"]:
        raise ValueError(
            f"Serving artifact verification failed: {verification}"
        )

    # Generate a unique, readable version identifier.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version_name = f"v{timestamp}-{uuid.uuid4().hex[:8]}"

    versions_dir.mkdir(parents=True, exist_ok=True)

    staging_dir = versions_dir / f".{version_name}-staging"
    version_dir = versions_dir / version_name
    temporary_link = production_dir / f".hybrid-link-{uuid.uuid4().hex}"

    if version_dir.exists():
        raise FileExistsError(
            f"Production version already exists: {version_dir}"
        )

    try:
        # Copy candidate into an isolated staging directory.
        shutil.copytree(serving_dir, staging_dir)

        model_config = {
            "cf_weight": cf_weight,
            "content_weight": content_weight,
            "feedback_weight": feedback_weight,
        }

        (staging_dir / "model_config.json").write_text(
            json.dumps(model_config, indent=2) + "\n"
        )

        create_artifact_manifest(staging_dir)

        verification = verify_artifact_manifest(staging_dir)
        # Validate that the staged artifacts actually load.
        HybridRecommender(
            artifact_dir=staging_dir,
            cf_weight=cf_weight,
            content_weight=content_weight,
            feedback_scores_path=feedback_scores_path,
            feedback_weight=feedback_weight,
        )

        # Publish the validated version without overwriting anything.
        staging_dir.rename(version_dir)

        # Prepare a relative symlink to the new version.
        temporary_link.symlink_to(
            Path("versions") / version_name,
            target_is_directory=True,
        )

        # Atomically switch the active production symlink.
        os.replace(temporary_link, active_dir)

        return version_dir

    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        if temporary_link.is_symlink():
            temporary_link.unlink()


def rollback_production(
    target_version: str,
    production_dir: str | Path = "artifacts/production",
    feedback_scores_path: str | Path | None = None,
) -> Path:
    production_dir = Path(production_dir)
    versions_dir = production_dir / "versions"
    active_dir = production_dir / "hybrid"

    if not active_dir.is_symlink():
        raise ValueError(
            "Production must use a symlink before rollback."
        )

    if active_dir.resolve().parent != versions_dir.resolve():
        raise ValueError(
            "Active production symlink must point inside versions."
        )

    if (
        not target_version
        or target_version in {".", ".."}
        or Path(target_version).name != target_version
        or "/" in target_version
        or "\\" in target_version
    ):
        raise ValueError("Invalid production version name.")

    target_dir = versions_dir / target_version

    if target_dir.is_symlink() or not target_dir.is_dir():
        raise FileNotFoundError(
            f"Production version does not exist: {target_version}"
        )

    if target_dir.parent.resolve() != versions_dir.resolve():
        raise ValueError("Invalid production version location.")

    verification = verify_artifact_manifest(target_dir)

    if not verification["valid"]:
        raise ValueError(
            f"Production version verification failed: {target_version}"
        )

    config_path = target_dir / "model_config.json"

    model_config = {
        "cf_weight": 0.6,
        "content_weight": 0.4,
        "feedback_weight": 0.0,
    }

    if config_path.is_file():
        try:
            loaded_config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not load model configuration: {config_path}"
            ) from exc

        required_keys = {
            "cf_weight",
            "content_weight",
            "feedback_weight",
        }

        if (
            not isinstance(loaded_config, dict)
            or not required_keys.issubset(loaded_config)
        ):
            raise ValueError(
                f"Invalid model configuration: {config_path}"
            )

        model_config = loaded_config

    HybridRecommender(
        artifact_dir=target_dir,
        cf_weight=float(model_config["cf_weight"]),
        content_weight=float(model_config["content_weight"]),
        feedback_weight=float(model_config["feedback_weight"]),
        feedback_scores_path=feedback_scores_path,
    )

    if active_dir.resolve() == target_dir.resolve():
        return target_dir

    temporary_link = production_dir / (
        f".hybrid-link-{uuid.uuid4().hex}"
    )

    try:
        temporary_link.symlink_to(
            Path("versions") / target_version,
            target_is_directory=True,
        )
        os.replace(temporary_link, active_dir)
        return target_dir
    finally:
        if temporary_link.is_symlink():
            temporary_link.unlink()
