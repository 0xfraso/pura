"""Tests for API response consistency without loading the model."""

import asyncio

from pura import server


class DummyClassifier:
    def __init__(self):
        self.detect_calls = 0

    def detect_pii(self, text):
        self.detect_calls += 1
        return [
            {"entity_group": "private_email", "start": 6, "end": 18, "word": "john@example", "score": 0.9},
            {"entity_group": "private_email", "start": 18, "end": 22, "word": ".com", "score": 0.95},
        ]

    def redact_text(self, text):  # pragma: no cover - should not be called by endpoints
        raise AssertionError("endpoint should redact from already-detected spans")


def test_scan_text_detects_once_and_returns_merged_spans(monkeypatch):
    classifier = DummyClassifier()
    monkeypatch.setattr(server, "get_classifier", lambda: classifier)

    response = asyncio.run(server.scan_text(server.ScanRequest(text="Email john@example.com now")))

    assert classifier.detect_calls == 1
    assert response.redacted == "Email [PRIVATE_EMAIL] now"
    assert response.spans == [
        {
            "entity": "private_email",
            "text": "john@example.com",
            "start": 6,
            "end": 22,
            "score": 0.95,
        }
    ]


def test_redact_returns_plain_text(monkeypatch):
    classifier = DummyClassifier()
    monkeypatch.setattr(server, "get_classifier", lambda: classifier)

    response = asyncio.run(server.redact_text(server.ScanRequest(text="Email john@example.com now")))

    assert classifier.detect_calls == 1
    assert response == "Email [PRIVATE_EMAIL] now"
