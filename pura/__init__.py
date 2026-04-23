"""
Pura - Detect and redact PII from text.

This package provides tools for detecting and redacting personally identifiable
information (PII) from text using the OpenAI privacy-filter model.
"""

__version__ = "0.1.0"

from pura.device import configure_rocm_environment, get_device, get_device_info, get_rocm_gfx_arches
from pura.redactor import PrivacyFilter, format_spans, merge_spans, redact_spans

__all__ = [
    "PrivacyFilter",
    "format_spans",
    "merge_spans",
    "redact_spans",
    "get_device",
    "get_device_info",
    "configure_rocm_environment",
    "get_rocm_gfx_arches",
]
