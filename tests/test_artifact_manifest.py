import json

import pytest

from bookloop.training.manifest import (
    MANIFEST_FILENAME,
    create_artifact_manifest,
    verify_artifact_manifest,
)


@pytest.fixture
def artifact_dir(tmp_path):
    artifact_dir = tmp_path / "candidate"
    artifact_dir.mkdir()

    (artifact_dir / "model.json").write_text('{"model": "test"}')
    (artifact_dir / "metrics.csv").write_text("metric,value\nndcg,0.8\n")

    nested = artifact_dir / "metadata"
    nested.mkdir()
    (nested / "config.json").write_text('{"version": 1}')

    return artifact_dir


def test_create_manifest(artifact_dir):
    manifest = create_artifact_manifest(artifact_dir)

    assert manifest["algorithm"] == "sha256"
    assert manifest["file_count"] == 3
    assert (artifact_dir / MANIFEST_FILENAME).is_file()

    result = verify_artifact_manifest(artifact_dir)

    assert result["valid"] is True
    assert result["expected_file_count"] == 3
    assert result["verified_file_count"] == 3
    assert result["missing_files"] == []
    assert result["corrupted_files"] == []
    assert result["unexpected_files"] == []


def test_manifest_detects_modified_file(artifact_dir):
    create_artifact_manifest(artifact_dir)

    (artifact_dir / "model.json").write_text('{"model": "modified"}')

    result = verify_artifact_manifest(artifact_dir)

    assert result["valid"] is False
    assert result["corrupted_files"] == ["model.json"]


def test_manifest_detects_missing_file(artifact_dir):
    create_artifact_manifest(artifact_dir)

    (artifact_dir / "metrics.csv").unlink()

    result = verify_artifact_manifest(artifact_dir)

    assert result["valid"] is False
    assert result["missing_files"] == ["metrics.csv"]


def test_manifest_detects_unexpected_file(artifact_dir):
    create_artifact_manifest(artifact_dir)

    (artifact_dir / "extra.txt").write_text("unexpected")

    result = verify_artifact_manifest(artifact_dir)

    assert result["valid"] is False
    assert result["unexpected_files"] == ["extra.txt"]


def test_manifest_is_deterministic(artifact_dir):
    first = create_artifact_manifest(artifact_dir)
    first_json = json.dumps(first, sort_keys=True)

    second = create_artifact_manifest(artifact_dir)
    second_json = json.dumps(second, sort_keys=True)

    assert first_json == second_json


def test_missing_manifest_is_rejected(artifact_dir):
    with pytest.raises(
        FileNotFoundError,
        match="Artifact manifest does not exist",
    ):
        verify_artifact_manifest(artifact_dir)


def test_empty_directory_is_rejected(tmp_path):
    artifact_dir = tmp_path / "empty"
    artifact_dir.mkdir()

    with pytest.raises(
        ValueError,
        match="empty directory",
    ):
        create_artifact_manifest(artifact_dir)
