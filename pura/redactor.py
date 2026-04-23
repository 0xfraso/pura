"""
Core PII detection and redaction logic using OpenAI's privacy-filter model.

Pura provides tools for detecting and redacting personally identifiable
information (PII) from text using the OpenAI privacy-filter model.
"""

from typing import Optional

from pura.device import configure_rocm_environment, get_device, get_device_info


# Supported entity types from the privacy-filter model
ENTITY_TYPES = [
    "account_number",
    "private_address",
    "private_email",
    "private_person",
    "private_phone",
    "private_url",
    "private_date",
    "secret",
]


class PrivacyFilter:
    """
    A wrapper around the OpenAI privacy-filter model for detecting and
    redacting personally identifiable information (PII) from text.

    The model detects 8 types of PII:
    - account_number: Bank accounts, credit cards, etc.
    - private_address: Physical street addresses
    - private_email: Email addresses
    - private_person: Names of individuals
    - private_phone: Phone numbers
    - private_url: URLs and web addresses
    - private_date: Dates of birth, anniversaries, etc.
    - secret: API keys, passwords, tokens

    Example usage:
        >>> pf = PrivacyFilter()
        >>> spans = pf.detect_pii("Contact John at john@example.com")
        >>> redacted = pf.redact_text("Contact John at john@example.com")
        >>> print(redacted)
        Contact [PRIVATE_PERSON] at [PRIVATE_EMAIL]
    """

    def __init__(self, model_name: str = "openai/privacy-filter", device: Optional[str] = None):
        """
        Initialize the privacy filter with the specified model.

        Args:
            model_name: Hugging Face model identifier. Defaults to "openai/privacy-filter".
            device: Device to run inference on. If None, auto-detects CUDA/ROCm GPU or CPU.
        """
        self.model_name = model_name
        self._device = device
        self._classifier = None

    @property
    def device(self) -> str:
        """Get the device to use for inference."""
        if self._device is None:
            self._device = get_device()
        return self._device

    @property
    def device_info(self) -> dict:
        """Get information about the current device."""
        info = get_device_info()
        if self.device.startswith("cuda"):
            info["type"] = "cuda"
        return info

    @property
    def classifier(self):
        """Lazy-load the classification pipeline with auto-detected device."""
        if self._classifier is None:
            # Configure ROCm compatibility before importing Transformers/Torch in
            # this process. This lets Pura automatically handle supported ROCm
            # compatibility overrides such as gfx1103 -> gfx1100.
            configure_rocm_environment()
            from transformers import pipeline

            self._classifier = pipeline(
                task="token-classification",
                model=self.model_name,
                aggregation_strategy="simple",
                device=self.device,
            )
        return self._classifier

    def _reload_on_cpu(self):
        """Reload the model on CPU after GPU failure."""
        import warnings
        warnings.warn(
            f"GPU inference failed (device: {self.device}). "
            "Falling back to CPU. This may be slower.",
            UserWarning,
        )
        self._classifier = None
        self._device = "cpu"
        from transformers import pipeline

        self._classifier = pipeline(
            task="token-classification",
            model=self.model_name,
            aggregation_strategy="simple",
            device="cpu",
        )
        return self._classifier

    @staticmethod
    def _is_accelerator_error(error: RuntimeError) -> bool:
        """Return True for CUDA/ROCm runtime failures that can fall back to CPU."""
        message = str(error)
        markers = (
            "HIP error",
            "CUDA error",
            "invalid device function",
            "no kernel image is available",
            "rocBLAS",
            "hipBLAS",
            "MIOpen",
        )
        return any(marker in message for marker in markers)

    def detect_pii(self, text: str) -> list[dict]:
        """
        Detect PII entities in the given text.

        Args:
            text: The input text to analyze.

        Returns:
            A list of dictionaries, each containing:
            - entity_group: The type of PII detected (e.g., "private_email")
            - score: Confidence score (0-1)
            - start: Start index in the original text
            - end: End index in the original text
            - word: The matched text span

            Returns an empty list if no PII is detected.
        """
        if not text or not text.strip():
            return []

        try:
            spans = self.classifier(text)
        except RuntimeError as e:
            # GPU inference failed - fall back to CPU
            if self._is_accelerator_error(e):
                self._reload_on_cpu()
                spans = self.classifier(text)
            else:
                raise

        return list(spans)

    def redact_text(self, text: str, marker_prefix: str = "[", marker_suffix: str = "]") -> str:
        """
        Redact PII from the text by replacing detected entities with markers.

        Entities are replaced in reverse order to preserve string indices.
        Overlapping spans of the same entity type are merged automatically.

        Args:
            text: The input text to redact.
            marker_prefix: Prefix for redaction markers. Defaults to "[".
            marker_suffix: Suffix for redaction markers. Defaults to "]".

        Returns:
            The redacted text with PII replaced by [ENTITY_TYPE] markers.

        Example:
            >>> pf = PrivacyFilter()
            >>> pf.redact_text("Email john@example.com")
            'Email [PRIVATE_EMAIL]'
        """
        if not text or not text.strip():
            return text

        spans = self.detect_pii(text)

        if not spans:
            return text

        # Merge overlapping spans of the same entity type, then redact using
        # exactly those spans so positions and output stay in sync.
        merged_spans = merge_spans(spans)
        return redact_spans(text, merged_spans, marker_prefix=marker_prefix, marker_suffix=marker_suffix)

    def get_entity_types(self) -> list[str]:
        """Return the list of supported entity types."""
        return ENTITY_TYPES.copy()


def redact_spans(
    text: str,
    spans: list[dict],
    marker_prefix: str = "[",
    marker_suffix: str = "]",
) -> str:
    """
    Redact text using precomputed spans.

    This is useful for API endpoints that already performed detection and need
    the returned spans to be exactly the spans used to create the redacted text.
    Spans are applied from right to left so original character offsets remain
    valid while replacing text.
    """
    if not spans:
        return text

    redacted = text
    for span in sorted(spans, key=lambda x: x["start"], reverse=True):
        entity_label = span["entity_group"].upper()
        marker = f"{marker_prefix}{entity_label}{marker_suffix}"
        redacted = redacted[: span["start"]] + marker + redacted[span["end"] :]

    return redacted


def merge_spans(spans: list[dict]) -> list[dict]:
    """
    Merge overlapping spans of the same entity type.

    The model may return overlapping spans for multi-token entities
    (e.g., "Harry Potter" as two separate spans). This merges them.
    """
    if not spans:
        return []

    sorted_spans = sorted(spans, key=lambda x: x["start"])
    merged = []
    current = None

    for span in sorted_spans:
        if current is None:
            current = {
                "entity_group": span["entity_group"],
                "start": span["start"],
                "end": span["end"],
                "word": span["word"],
                "score": span.get("score", 0),
            }
        elif span["entity_group"] == current["entity_group"] and span["start"] <= current["end"]:
            # Overlapping or adjacent span of same type - merge
            current["end"] = max(current["end"], span["end"])
            current["word"] = current["word"] + span["word"]
            current["score"] = max(current.get("score", 0), span.get("score", 0))
        else:
            merged.append(current)
            current = {
                "entity_group": span["entity_group"],
                "start": span["start"],
                "end": span["end"],
                "word": span["word"],
                "score": span.get("score", 0),
            }

    if current is not None:
        merged.append(current)

    return merged


def format_spans(spans: list[dict]) -> list[dict]:
    """
    Format raw spans into a consistent output structure.

    Args:
        spans: List of span dicts from the classifier pipeline.

    Returns:
        List of dicts with keys: entity, text, start, end, score.
    """
    return [
        {
            "entity": span["entity_group"],
            "text": span["word"],
            "start": int(span["start"]),
            "end": int(span["end"]),
            "score": float(span.get("score", 0)),
        }
        for span in spans
    ]
