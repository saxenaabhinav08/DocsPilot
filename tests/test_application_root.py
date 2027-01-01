from pathlib import Path

import pytest

from docspilot.api.app import _resolve_application_root


def test_application_root_is_discovered_from_source_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    module_file = checkout / "src" / "docspilot" / "api" / "app.py"
    module_file.parent.mkdir(parents=True)
    (checkout / "sources.yaml").write_text("fastapi: {}\n", encoding="utf-8")

    assert _resolve_application_root(module_file, None) == checkout.resolve()


def test_installed_package_uses_configured_application_root(tmp_path: Path) -> None:
    module_file = tmp_path / "python" / "site-packages" / "docspilot" / "api" / "app.py"
    configured_root = tmp_path / "image-app"
    configured_root.mkdir()
    (configured_root / "sources.yaml").write_text("fastapi: {}\n", encoding="utf-8")

    assert _resolve_application_root(module_file, configured_root) == configured_root.resolve()


def test_configured_application_root_requires_sources_file(tmp_path: Path) -> None:
    module_file = tmp_path / "site-packages" / "docspilot" / "api" / "app.py"
    with pytest.raises(FileNotFoundError, match="sources.yaml"):
        _resolve_application_root(module_file, tmp_path)
