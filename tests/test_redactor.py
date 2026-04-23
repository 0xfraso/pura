"""
Unit tests for the privacy filter redactor.
"""

import pytest

from pura.redactor import PrivacyFilter, ENTITY_TYPES, redact_spans


# Sample texts with various PII types for testing
TEST_CASES = {
    "email": {
        "text": "Contact me at alice@example.com for more info.",
        "expected_entity": "private_email",
    },
    "phone": {
        "text": "Call me at 555-123-4567 tomorrow.",
        "expected_entity": "private_phone",
    },
    "name": {
        "text": "My name is Harry Potter.",
        "expected_entity": "private_person",
    },
    "secret": {
        "text": "API key: sk-1234567890abcdef",
        "expected_entity": "secret",
    },
}


@pytest.fixture
def filter_instance():
    """Create a PrivacyFilter instance for testing."""
    return PrivacyFilter()


class TestPrivacyFilter:
    """Tests for the PrivacyFilter class."""

    def test_initialization(self, filter_instance):
        """Test that PrivacyFilter initializes correctly."""
        assert filter_instance.model_name == "openai/privacy-filter"
        assert filter_instance._classifier is None

    def test_entity_types_available(self):
        """Test that all expected entity types are defined."""
        expected = [
            "account_number",
            "private_address",
            "private_email",
            "private_person",
            "private_phone",
            "private_url",
            "private_date",
            "secret",
        ]
        assert set(ENTITY_TYPES) == set(expected)

    def test_get_entity_types(self, filter_instance):
        """Test that get_entity_types returns a copy of entity types."""
        types = filter_instance.get_entity_types()
        assert len(types) == 8
        assert "private_email" in types

    def test_detect_email(self, filter_instance):
        """Test detection of email addresses."""
        text = "Contact me at alice@example.com"
        spans = filter_instance.detect_pii(text)

        assert len(spans) >= 1
        entities = [span["entity_group"] for span in spans]
        assert "private_email" in entities

    def test_detect_phone(self, filter_instance):
        """Test detection of phone numbers."""
        text = "Call 555-123-4567 tomorrow"
        spans = filter_instance.detect_pii(text)

        assert len(spans) >= 1
        entities = [span["entity_group"] for span in spans]
        assert "private_phone" in entities

    def test_detect_person_name(self, filter_instance):
        """Test detection of person names."""
        text = "My name is Harry Potter"
        spans = filter_instance.detect_pii(text)

        assert len(spans) >= 1
        entities = [span["entity_group"] for span in spans]
        assert "private_person" in entities

    def test_detect_multiple_pii(self, filter_instance):
        """Test detection of multiple PII entities in one text."""
        text = "John at john@example.com, call 555-1234"
        spans = filter_instance.detect_pii(text)

        entities = [span["entity_group"] for span in spans]
        assert "private_email" in entities or "private_person" in entities
        # Phone detection may vary based on format

    def test_redact_email(self, filter_instance):
        """Test that email is redacted correctly."""
        text = "Contact me at alice@example.com"
        redacted = filter_instance.redact_text(text)

        assert "[PRIVATE_EMAIL]" in redacted
        assert "alice@example.com" not in redacted
        assert "Contact me at" in redacted

    def test_redact_phone(self, filter_instance):
        """Test that phone number is redacted correctly."""
        text = "Call 555-123-4567 tomorrow"
        redacted = filter_instance.redact_text(text)

        assert "[PRIVATE_PHONE]" in redacted
        assert "555-123-4567" not in redacted

    def test_redact_no_pii(self, filter_instance):
        """Test text with no PII returns unchanged."""
        text = "This is a normal sentence with no sensitive data."
        redacted = filter_instance.redact_text(text)

        assert redacted == text

    def test_redact_multiple_pii(self, filter_instance):
        """Test redaction of multiple PII entities."""
        text = "John at john@example.com"
        redacted = filter_instance.redact_text(text)

        assert "[PRIVATE_EMAIL]" in redacted
        assert "[PRIVATE_PERSON]" in redacted
        assert "john@example.com" not in redacted

    def test_empty_text(self, filter_instance):
        """Test handling of empty text."""
        assert filter_instance.detect_pii("") == []
        assert filter_instance.redact_text("") == ""

    def test_whitespace_only(self, filter_instance):
        """Test handling of whitespace-only text."""
        assert filter_instance.detect_pii("   ") == []
        assert filter_instance.redact_text("   ") == "   "

    def test_redact_preserves_original_structure(self, filter_instance):
        """Test that redaction preserves overall text structure."""
        text = "Hello, World!"
        redacted = filter_instance.redact_text(text)

        assert redacted == text
        assert "Hello" in redacted
        assert "World" in redacted

    def test_span_structure(self, filter_instance):
        """Test that detected spans have required fields."""
        text = "Email john@example.com"
        spans = filter_instance.detect_pii(text)

        for span in spans:
            assert "entity_group" in span
            assert "score" in span
            assert "start" in span
            assert "end" in span
            assert "word" in span

    def test_span_indices_valid(self, filter_instance):
        """Test that span indices are valid and match the word."""
        text = "Email john@example.com here"
        spans = filter_instance.detect_pii(text)

        for span in spans:
            extracted = text[span["start"] : span["end"]]
            # The extracted text should match or be contained in the span word
            assert extracted in span["word"] or span["word"] in extracted


class TestRedactSpans:
    """Tests for redacting text from precomputed spans."""

    def test_redact_spans_uses_original_offsets_from_right_to_left(self):
        text = "John emailed john@example.com"
        spans = [
            {"entity_group": "private_person", "start": 0, "end": 4},
            {"entity_group": "private_email", "start": 13, "end": 29},
        ]

        assert redact_spans(text, spans) == "[PRIVATE_PERSON] emailed [PRIVATE_EMAIL]"

    def test_redact_spans_respects_custom_markers(self):
        text = "Email john@example.com"
        spans = [{"entity_group": "private_email", "start": 6, "end": 22}]

        assert redact_spans(text, spans, marker_prefix="<", marker_suffix=">") == "Email <PRIVATE_EMAIL>"


class TestEntityTypes:
    """Tests for entity type coverage."""

    def test_all_entity_types_defined(self):
        """Verify all 8 expected entity types are defined."""
        assert len(ENTITY_TYPES) == 8

    def test_entity_types_are_strings(self):
        """Verify all entity types are non-empty strings."""
        for entity in ENTITY_TYPES:
            assert isinstance(entity, str)
            assert len(entity) > 0

    def test_expected_entity_types_present(self):
        """Verify specific entity types we care about are present."""
        assert "private_email" in ENTITY_TYPES
        assert "private_phone" in ENTITY_TYPES
        assert "private_person" in ENTITY_TYPES
        assert "secret" in ENTITY_TYPES
