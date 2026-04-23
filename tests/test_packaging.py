"""Packaging configuration tests."""

from pathlib import Path


def test_console_script_points_to_click_group():
    pyproject = Path("pyproject.toml").read_text()

    assert 'pura = "pura.cli:cli_main"' in pyproject
    assert 'pura = "pura.cli:main"' not in pyproject
