"""
FastAPI server for Pura with persistent model.

The model is loaded once at startup and reused across all requests,
avoiding the overhead of loading it on every call.
"""

from threading import Lock
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from pura.redactor import PrivacyFilter, format_spans, merge_spans, redact_spans

app = FastAPI(
    title="Pura API",
    description="Detect and redact PII from text using OpenAI's privacy-filter model",
    version="0.1.0",
)

# Global model instance — loaded once at startup
_classifier: Optional[PrivacyFilter] = None
_classifier_lock = Lock()


def get_classifier() -> PrivacyFilter:
    """Get or initialize the classifier singleton (thread-safe)."""
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            # Double-check after acquiring lock
            if _classifier is None:
                _classifier = PrivacyFilter()
    return _classifier


class ScanRequest(BaseModel):
    """Request body for scanning a single text."""
    text: str = Field(..., min_length=1, max_length=10000, description="Text to scan for PII")


class ScanResponse(BaseModel):
    """Response for single text scan."""
    original: str
    redacted: str
    spans: list[dict]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check — returns server status and whether the model is loaded."""
    classifier = get_classifier()
    return HealthResponse(
        status="ok",
        model_loaded=classifier is not None and classifier.classifier is not None,
    )


@app.post("/scan", response_model=ScanResponse)
async def scan_text(request: ScanRequest):
    """
    Scan a single text for PII and return redacted version with detected spans.

    The model is kept in memory for fast subsequent calls.
    """
    classifier = get_classifier()
    spans = classifier.detect_pii(request.text)

    # Merge once and redact from those exact spans so the returned positions and
    # redacted output are consistent, while avoiding a second inference pass.
    merged_spans = merge_spans(list(spans))
    redacted = redact_spans(request.text, merged_spans)

    return ScanResponse(
        original=request.text,
        redacted=redacted,
        spans=format_spans(merged_spans),
    )


@app.post("/redact", response_class=PlainTextResponse)
async def redact_text(request: ScanRequest):
    """Redact a single text and return plain redacted output only."""
    classifier = get_classifier()
    spans = merge_spans(list(classifier.detect_pii(request.text)))
    return redact_spans(request.text, spans)