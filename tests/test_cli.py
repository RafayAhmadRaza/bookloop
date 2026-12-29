
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bookloop.cli import main


@pytest.fixture
def production_environment(tmp_path, monkeypatch):
    production = tmp_path / "artifacts" / "production"
    versions = production / "versions"

    legacy = versions / "legacy"
    legacy.mkdir(parents=True)

    active = production / "hybrid"
    active.symlink_to(
        Path("versions") / "legacy",
        target_is_directory=True,
    )

    monkeypatch.chdir(tmp_path)

    return {
        "production": production,
        "versions": versions,
        "legacy": legacy,
        "active": active,
    }


def test_cli_status(production_environment, capsys):
    env = production_environment

    (env["legacy"] / "model_config.json").write_text(
        json.dumps({
            "cf_weight": 0.2,
            "content_weight": 0.8,
            "feedback_weight": 0.0,
        })
    )

    with patch(
        "bookloop.cli.verify_artifact_manifest",
        return_value={"valid": True},
    ):
        with patch(
            "sys.argv",
            ["bookloop", "model", "status"],
        ):
            assert main() == 0

    output = capsys.readouterr().out

    assert "Active version: legacy" in output
    assert "Manifest valid: True" in output
    assert '"cf_weight": 0.2' in output


def test_cli_versions(production_environment, capsys):
    env = production_environment
    (env["versions"] / "v-test").mkdir()

    with patch(
        "bookloop.cli.verify_artifact_manifest",
        return_value={"valid": True},
    ):
        with patch(
            "sys.argv",
            ["bookloop", "model", "versions"],
        ):
            assert main() == 0

    output = capsys.readouterr().out

    assert "legacy [ACTIVE]" in output
    assert "v-test" in output


def test_cli_promote_success(production_environment):
    env = production_environment
    candidate = env["legacy"]

    with patch(
        "bookloop.cli.promote_candidate",
        return_value=env["versions"] / "v-new",
    ) as promote:
        with patch("builtins.input", return_value="y"):
            with patch(
                "sys.argv",
                [
                    "bookloop",
                    "model",
                    "promote",
                    str(candidate),
                    "--cf-weight",
                    "0.2",
                    "--content-weight",
                    "0.8",
                ],
            ):
                assert main() == 0

    promote.assert_called_once()


def test_cli_promote_cancelled(production_environment):
    env = production_environment

    with patch(
        "bookloop.cli.promote_candidate"
    ) as promote:
        with patch("builtins.input", return_value="n"):
            with patch(
                "sys.argv",
                [
                    "bookloop",
                    "model",
                    "promote",
                    str(env["legacy"]),
                    "--cf-weight",
                    "0.2",
                    "--content-weight",
                    "0.8",
                ],
            ):
                assert main() == 0

    promote.assert_not_called()


def test_cli_promote_rejects_missing_candidate(
    production_environment,
):
    with patch(
        "sys.argv",
        [
            "bookloop",
            "model",
            "promote",
            "missing",
            "--cf-weight",
            "0.2",
            "--content-weight",
            "0.8",
        ],
    ):
        assert main() == 1


def test_cli_promote_failure(production_environment):
    env = production_environment

    with patch(
        "bookloop.cli.promote_candidate",
        side_effect=ValueError("invalid candidate"),
    ):
        with patch("builtins.input", return_value="y"):
            with patch(
                "sys.argv",
                [
                    "bookloop",
                    "model",
                    "promote",
                    str(env["legacy"]),
                    "--cf-weight",
                    "0.2",
                    "--content-weight",
                    "0.8",
                ],
            ):
                assert main() == 1


def test_cli_rollback_success(production_environment):
    env = production_environment

    with patch(
        "bookloop.cli.rollback_production",
        return_value=env["legacy"],
    ) as rollback:
        with patch("builtins.input", return_value="y"):
            with patch(
                "sys.argv",
                ["bookloop", "model", "rollback", "legacy"],
            ):
                assert main() == 0

    rollback.assert_called_once()


def test_cli_rollback_cancelled(production_environment):
    with patch(
        "bookloop.cli.rollback_production"
    ) as rollback:
        with patch("builtins.input", return_value="n"):
            with patch(
                "sys.argv",
                ["bookloop", "model", "rollback", "legacy"],
            ):
                assert main() == 0

    rollback.assert_not_called()


def test_cli_rollback_failure(production_environment):
    with patch(
        "bookloop.cli.rollback_production",
        side_effect=ValueError("invalid version"),
    ):
        with patch("builtins.input", return_value="y"):
            with patch(
                "sys.argv",
                ["bookloop", "model", "rollback", "legacy"],
            ):
                assert main() == 1


def test_cli_promote_yes_skips_confirmation(production_environment):
    env = production_environment

    with patch(
        "bookloop.cli.promote_candidate",
        return_value=env["versions"] / "v-new",
    ) as promote:
        with patch(
            "builtins.input",
            side_effect=AssertionError("Unexpected confirmation"),
        ):
            with patch(
                "sys.argv",
                [
                    "bookloop",
                    "model",
                    "promote",
                    str(env["legacy"]),
                    "--cf-weight",
                    "0.2",
                    "--content-weight",
                    "0.8",
                    "--yes",
                ],
            ):
                assert main() == 0

    promote.assert_called_once()
