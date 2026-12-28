import hashlib
import json
from pathlib import Path


MANIFEST_FILENAME = "artifact_manifest.json"


def _sha256_file(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_artifact_manifest(
    artifact_dir: str | Path,
) -> dict:
    """Create a deterministic manifest for all candidate artifacts."""

    artifact_dir = Path(artifact_dir)

    if not artifact_dir.is_dir():
        raise FileNotFoundError(
            f"Artifact directory does not exist: {artifact_dir}"
        )

    files = []

    for path in sorted(artifact_dir.rglob("*")):
        if not path.is_file():
            continue

        relative_path = path.relative_to(artifact_dir)

        if relative_path.as_posix() == MANIFEST_FILENAME:
            continue

        files.append(
            {
                "path": relative_path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )

    if not files:
        raise ValueError("Cannot create a manifest for an empty directory.")

    manifest = {
        "algorithm": "sha256",
        "file_count": len(files),
        "files": files,
    }

    manifest_path = artifact_dir / MANIFEST_FILENAME

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return manifest


def verify_artifact_manifest(
    artifact_dir: str | Path,
) -> dict:
    """Verify candidate files against their saved manifest."""

    artifact_dir = Path(artifact_dir)
    manifest_path = artifact_dir / MANIFEST_FILENAME

    if not artifact_dir.is_dir():
        raise FileNotFoundError(
            f"Artifact directory does not exist: {artifact_dir}"
        )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Artifact manifest does not exist: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if manifest.get("algorithm") != "sha256":
        raise ValueError("Unsupported manifest hash algorithm.")

    expected_files = manifest.get("files")

    if not isinstance(expected_files, list):
        raise ValueError("Manifest files must be a list.")

    expected_paths = set()
    missing_files = []
    corrupted_files = []

    for entry in expected_files:
        relative_path = Path(entry["path"])

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Manifest contains an invalid file path.")

        relative_name = relative_path.as_posix()

        if relative_name == MANIFEST_FILENAME:
            raise ValueError("Manifest cannot include itself.")

        if relative_name in expected_paths:
            raise ValueError(
                f"Manifest contains duplicate file entry: {relative_name}"
            )

        expected_paths.add(relative_name)
        file_path = artifact_dir / relative_path

        if not file_path.is_file():
            missing_files.append(relative_name)
            continue

        actual_size = file_path.stat().st_size
        actual_hash = _sha256_file(file_path)

        if (
            actual_size != entry["size_bytes"]
            or actual_hash != entry["sha256"]
        ):
            corrupted_files.append(relative_name)

    actual_paths = {
        path.relative_to(artifact_dir).as_posix()
        for path in artifact_dir.rglob("*")
        if path.is_file()
        and path.relative_to(artifact_dir).as_posix()
        != MANIFEST_FILENAME
    }

    unexpected_files = sorted(actual_paths - expected_paths)

    return {
        "valid": not (
            missing_files or corrupted_files or unexpected_files
        ),
        "expected_file_count": len(expected_paths),
        "verified_file_count": (
            len(expected_paths)
            - len(missing_files)
            - len(corrupted_files)
        ),
        "missing_files": sorted(missing_files),
        "corrupted_files": sorted(corrupted_files),
        "unexpected_files": unexpected_files,
    }
