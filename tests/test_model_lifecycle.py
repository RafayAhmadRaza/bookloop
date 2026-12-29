
import pytest

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from bookloop.training.model_lifecycle import promote_candidate
from bookloop.training.manifest import create_artifact_manifest

from bookloop.training.model_lifecycle import (
    initialize_production_versions,
)
from bookloop.training.manifest import verify_artifact_manifest
from bookloop.training.model_lifecycle import rollback_production
from unittest.mock import patch


@pytest.fixture
def production_dir(tmp_path):
    production = tmp_path / "production"
    hybrid = production / "hybrid"
    hybrid.mkdir(parents=True)

    (hybrid / "model.json").write_text('{"model": "production"}')
    (hybrid / "metrics.csv").write_text("metric,value\nndcg,0.8\n")

    return production


def test_initialization_preserves_and_links_legacy_model(production_dir):
    active = production_dir / "hybrid"

    legacy = initialize_production_versions(production_dir)

    assert legacy.is_dir()
    assert active.is_symlink()
    assert active.resolve() == legacy.resolve()

    assert (legacy / "model.json").read_text() == (
        '{"model": "production"}'
    )
    assert (legacy / "metrics.csv").is_file()

    verification = verify_artifact_manifest(legacy)
    assert verification["valid"] is True


def test_initialization_refuses_existing_legacy_version(production_dir):
    versions = production_dir / "versions"
    versions.mkdir()

    legacy = versions / "legacy"
    legacy.mkdir()
    (legacy / "existing.txt").write_text("preserve me")

    with pytest.raises(FileExistsError):
        initialize_production_versions(production_dir)

    assert (production_dir / "hybrid").is_dir()
    assert (legacy / "existing.txt").read_text() == "preserve me"


def test_initialization_rejects_missing_production(tmp_path):
    production = tmp_path / "production"
    production.mkdir()

    with pytest.raises(FileNotFoundError):
        initialize_production_versions(production)


def test_initialization_rejects_existing_symlink(production_dir):
    active = production_dir / "hybrid"
    backup = production_dir / "existing"
    active.rename(backup)
    active.symlink_to("existing", target_is_directory=True)

    with pytest.raises(ValueError, match="already using a symlink"):
        initialize_production_versions(production_dir)

    assert active.resolve() == backup.resolve()


def test_initialization_can_be_retried_after_success(production_dir):
    initialize_production_versions(production_dir)

    with pytest.raises(ValueError, match="already using a symlink"):
        initialize_production_versions(production_dir)





def test_failed_symlink_switch_restores_original(production_dir):
    active = production_dir / "hybrid"

    with patch(
        "bookloop.training.model_lifecycle.os.replace",
        side_effect=OSError("simulated symlink switch failure"),
    ):
        with pytest.raises(
            OSError,
            match="simulated symlink switch failure",
        ):
            initialize_production_versions(production_dir)

    assert active.is_dir()
    assert not active.is_symlink()

    assert (active / "model.json").read_text() == (
        '{"model": "production"}'
    )

    assert not (production_dir / "hybrid.pre-migration-backup").exists()
    assert not list(production_dir.glob(".hybrid-link-*"))


def test_initialization_preserves_original_backup(production_dir):
    original = production_dir / "hybrid"
    original_model = (original / "model.json").read_text()

    initialize_production_versions(production_dir)

    backup = production_dir / "hybrid.pre-migration-backup"

    assert backup.is_dir()
    assert (backup / "model.json").read_text() == original_model
    assert (production_dir / "hybrid").is_symlink()

@pytest.fixture
def promotion_environment(tmp_path):
    production = tmp_path / "production"
    versions = production / "versions"

    legacy = versions / "legacy"
    legacy.mkdir(parents=True)

    (legacy / "user_to_idx.json").write_text(
        json.dumps({"1": 0})
    )
    (legacy / "book_to_idx.json").write_text(
        json.dumps({"10": 0, "20": 1})
    )

    save_npz(
        legacy / "user_item_matrix.npz",
        csr_matrix([[1.0, 0.0]]),
    )
    save_npz(
        legacy / "item_similarity.npz",
        csr_matrix([
            [1.0, 0.0],
            [0.0, 1.0],
        ]),
    )
    save_npz(
        legacy / "book_tfidf_matrix.npz",
        csr_matrix([
            [1.0, 0.0],
            [0.0, 1.0],
        ]),
    )
    save_npz(
        legacy / "content_profiles.npz",
        csr_matrix([[1.0, 0.0]]),
    )

    pd.DataFrame({
        "id": ["10", "20"],
        "title": ["Book A", "Book B"],
    }).to_csv(legacy / "books_metadata.csv", index=False)

    create_artifact_manifest(legacy)


    active = production / "hybrid"
    active.symlink_to(
        Path("versions") / "legacy",
        target_is_directory=True,
    )

    serving = tmp_path / "serving"
    serving.mkdir()

    (serving / "user_to_idx.json").write_text(
        json.dumps({"1": 0})
    )
    (serving / "book_to_idx.json").write_text(
        json.dumps({"10": 0, "20": 1})
    )

    user_item = csr_matrix([[1.0, 0.0]])
    item_similarity = csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    book_tfidf = csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    content_profiles = user_item @ book_tfidf

    save_npz(serving / "user_item_matrix.npz", user_item)
    save_npz(serving / "item_similarity.npz", item_similarity)
    save_npz(serving / "book_tfidf_matrix.npz", book_tfidf)
    save_npz(serving / "content_profiles.npz", content_profiles)

    pd.DataFrame({
        "id": ["10", "20"],
        "title": ["Book A", "Book B"],
    }).to_csv(serving / "books_metadata.csv", index=False)

    create_artifact_manifest(serving)

    return {
        "production": production,
        "serving": serving,
        "active": active,
        "legacy": legacy,
    }


def test_promote_candidate_switches_active_version(
    promotion_environment,
):
    env = promotion_environment

    promoted = promote_candidate(
        serving_dir=env["serving"],
        cf_weight=0.2,
        content_weight=0.8,
        production_dir=env["production"],
    )

    assert promoted.is_dir()
    assert promoted.parent == env["production"] / "versions"

    assert env["active"].is_symlink()
    assert env["active"].resolve() == promoted.resolve()

    # The previous production version remains available.
    assert env["legacy"].is_dir()

    verification = verify_artifact_manifest(promoted)
    assert verification["valid"] is True


def test_promote_candidate_rejects_invalid_manifest(
    promotion_environment,
):
    env = promotion_environment

    (env["serving"] / "books_metadata.csv").write_text(
        "id,title\n10,Modified\n"
    )

    with pytest.raises(ValueError, match="verification failed"):
        promote_candidate(
            serving_dir=env["serving"],
            cf_weight=0.2,
            content_weight=0.8,
            production_dir=env["production"],
        )

    assert env["active"].resolve() == env["legacy"].resolve()


def test_promote_candidate_rejects_invalid_weights(
    promotion_environment,
):
    env = promotion_environment

    with pytest.raises(ValueError, match="sum to 1"):
        promote_candidate(
            serving_dir=env["serving"],
            cf_weight=0.6,
            content_weight=0.6,
            production_dir=env["production"],
        )

    assert env["active"].resolve() == env["legacy"].resolve()


def test_promote_candidate_requires_active_symlink(
    promotion_environment,
):
    env = promotion_environment

    env["active"].unlink()
    env["active"].mkdir()

    with pytest.raises(ValueError, match="must use a symlink"):
        promote_candidate(
            serving_dir=env["serving"],
            cf_weight=0.2,
            content_weight=0.8,
            production_dir=env["production"],
        )


def test_failed_promotion_preserves_active_version(
    promotion_environment,
):
    env = promotion_environment
    original_target = env["active"].resolve()

    with patch(
        "bookloop.training.model_lifecycle.os.replace",
        side_effect=OSError("simulated symlink switch failure"),
    ):
        with pytest.raises(
            OSError,
            match="simulated symlink switch failure",
        ):
            promote_candidate(
                serving_dir=env["serving"],
                cf_weight=0.2,
                content_weight=0.8,
                production_dir=env["production"],
            )

    # The previous production version remains active.
    assert env["active"].is_symlink()
    assert env["active"].resolve() == original_target

    # No temporary symlink or staging directory remains.
    assert not list(env["production"].glob(".hybrid-link-*"))
    assert not list(
        (env["production"] / "versions").glob(".*-staging")
    )

    # The validated new version is preserved, even though
    # activation failed. It can be inspected or retried later.
    new_versions = [
        path
        for path in (env["production"] / "versions").iterdir()
        if path.is_dir() and path.name.startswith("v")
    ]
    assert len(new_versions) == 1
    assert verify_artifact_manifest(new_versions[0])["valid"]



def test_rollback_restores_previous_version(promotion_environment):
    env = promotion_environment

    promoted = promote_candidate(
        serving_dir=env["serving"],
        cf_weight=0.2,
        content_weight=0.8,
        production_dir=env["production"],
    )

    rolled_back = rollback_production(
        target_version="legacy",
        production_dir=env["production"],
    )

    assert rolled_back == env["legacy"]
    assert env["active"].is_symlink()
    assert env["active"].resolve() == env["legacy"].resolve()

    # The promoted version remains available.
    assert promoted.is_dir()


def test_rollback_rejects_missing_version(promotion_environment):
    env = promotion_environment

    with pytest.raises(FileNotFoundError):
        rollback_production(
            target_version="missing",
            production_dir=env["production"],
        )


@pytest.mark.parametrize(
    "target_version",
    ["../outside", ".", "..", ""],
)
def test_rollback_rejects_invalid_version_name(
    promotion_environment,
    target_version,
):
    with pytest.raises(ValueError, match="Invalid production version"):
        rollback_production(
            target_version=target_version,
            production_dir=promotion_environment["production"],
        )


def test_rollback_rejects_invalid_manifest(promotion_environment):
    env = promotion_environment

    (env["legacy"] / "model.json").write_text(
        '{"model": "corrupted"}'
    )

    with pytest.raises(ValueError, match="verification failed"):
        rollback_production(
            target_version="legacy",
            production_dir=env["production"],
        )

    assert env["active"].resolve() == env["legacy"].resolve()


def test_rollback_preserves_active_version_on_switch_failure(
    promotion_environment,
):
    env = promotion_environment

    promoted = promote_candidate(
        serving_dir=env["serving"],
        cf_weight=0.2,
        content_weight=0.8,
        production_dir=env["production"],
    )
    original_target = env["active"].resolve()

    with patch(
        "bookloop.training.model_lifecycle.os.replace",
        side_effect=OSError("simulated symlink switch failure"),
    ):
        with pytest.raises(
            OSError,
            match="simulated symlink switch failure",
        ):
            rollback_production(
                target_version="legacy",
                production_dir=env["production"],
            )

    assert env["active"].is_symlink()
    assert env["active"].resolve() == original_target
    assert promoted.is_dir()
    assert not list(env["production"].glob(".hybrid-link-*"))
