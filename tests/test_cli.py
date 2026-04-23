"""
Unit tests for the CLI interface.
"""

import pytest
from click.testing import CliRunner

from pura.cli import cli
from pura.redactor import merge_spans, get_device_info


def create_mock_filter(mocker, detect_result=None, redact_result=None):
    """Create a mock PrivacyFilter with optional results."""
    mock_filter = mocker.MagicMock()
    mock_filter.detect_pii.return_value = detect_result or []
    mock_filter.redact_text.return_value = redact_result or ""
    mock_filter.device_info = {"type": "cpu", "name": "CPU", "count": 1}
    return mock_filter


@pytest.fixture
def runner():
    """Create a Click test runner."""
    return CliRunner()


class TestMergeSpans:
    """Tests for span merging logic."""

    def test_merge_adjacent_spans_same_type(self):
        """Test that adjacent spans of the same type are merged."""
        spans = [
            {"entity_group": "private_email", "start": 11, "end": 24, "word": " john@example", "score": 0.99},
            {"entity_group": "private_email", "start": 24, "end": 28, "word": ".com", "score": 0.99},
        ]
        merged = merge_spans(spans)

        assert len(merged) == 1
        assert merged[0]["start"] == 11
        assert merged[0]["end"] == 28
        assert merged[0]["word"] == " john@example.com"

    def test_merge_overlapping_spans_same_type(self):
        """Test that overlapping spans of the same type are merged."""
        spans = [
            {"entity_group": "private_email", "start": 11, "end": 26, "word": " john@example", "score": 0.99},
            {"entity_group": "private_email", "start": 23, "end": 28, "word": "xample.com", "score": 0.99},
        ]
        merged = merge_spans(spans)

        assert len(merged) == 1
        assert merged[0]["start"] == 11
        assert merged[0]["end"] == 28

    def test_no_merge_different_types(self):
        """Test that spans of different types are not merged."""
        spans = [
            {"entity_group": "private_email", "start": 11, "end": 24, "word": " john@example", "score": 0.99},
            {"entity_group": "private_phone", "start": 24, "end": 32, "word": ".com 555-123", "score": 0.99},
        ]
        merged = merge_spans(spans)

        assert len(merged) == 2
        assert merged[0]["entity_group"] == "private_email"
        assert merged[1]["entity_group"] == "private_phone"

    def test_empty_spans(self):
        """Test handling of empty spans list."""
        merged = merge_spans([])
        assert merged == []


class TestCliIntegration:
    """Integration tests for the CLI using Click's test runner."""

    def test_cli_basic_usage(self, runner, mocker):
        """Test basic CLI usage with text argument."""
        mock_filter = create_mock_filter(mocker, redact_result="Hello world")
        mocker.patch("pura.cli.PrivacyFilter", return_value=mock_filter)

        result = runner.invoke(cli, ["Hello world"])
        assert result.exit_code == 0
        # Output ends with the redacted text
        assert result.output.strip().endswith("Hello world")

    def test_cli_json_output(self, runner, mocker):
        """Test CLI with --json flag."""
        mock_filter = create_mock_filter(mocker, redact_result="test")
        mocker.patch("pura.cli.PrivacyFilter", return_value=mock_filter)

        result = runner.invoke(cli, ["--json", "test"])
        assert result.exit_code == 0
        assert "original" in result.output
        assert "redacted" in result.output

    def test_cli_empty_text(self, runner, mocker):
        """Test CLI with empty text."""
        mock_filter = mocker.MagicMock()
        mocker.patch("pura.cli.PrivacyFilter", return_value=mock_filter)

        result = runner.invoke(cli, [""])
        assert result.exit_code == 1
        assert "Empty text provided" in result.output

    def test_cli_no_text_shows_help(self, runner):
        """Test that CLI shows help when no text is provided."""
        result = runner.invoke(cli, [])
        # Click shows help when no args provided
        assert "Usage:" in result.output or result.exit_code != 0

    def test_cli_no_decorations_by_default(self, runner, mocker):
        """Test that plain text output has no decorations by default."""
        mock_filter = create_mock_filter(mocker)
        mocker.patch("pura.cli.PrivacyFilter", return_value=mock_filter)

        result = runner.invoke(cli, ["some text with pii"])
        assert result.exit_code == 0
        # Output ends with the redacted text (strip removes device info line)
        assert result.output.strip().endswith("some text with pii")

    def test_cli_version(self, runner):
        """Test CLI --version flag."""
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_cli_help(self, runner):
        """Test CLI --help flag."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Usage:" in result.output
        assert "--json" in result.output
        assert "--output" in result.output

    def test_serve_subcommand_help_is_reachable(self, runner):
        """Test that direct text handling does not shadow the serve command."""
        result = runner.invoke(cli, ["serve", "--help"])
        assert result.exit_code == 0
        assert "--host" in result.output
        assert "--port" in result.output
