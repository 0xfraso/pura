#!/usr/bin/env python3
"""
Pura - Detect and redact PII from text.

This script provides a simple command-line interface to detect and redact
personally identifiable information (PII) from text using OpenAI's privacy-filter
model via the Hugging Face Transformers library.

Usage:
    python pura.py "text with PII to redact"

    # Read from stdin
    echo "Email me at jane@example.com" | python pura.py

    # Output as JSON, including detected spans
    python pura.py -j "Call 555-1234"

    # Start the API server
    python pura.py serve

Supported entity types:
    - ACCOUNT_NUMBER: Bank accounts, credit cards, etc.
    - PRIVATE_ADDRESS: Physical street addresses
    - PRIVATE_EMAIL: Email addresses
    - PRIVATE_PERSON: Names of individuals
    - PRIVATE_PHONE: Phone numbers
    - PRIVATE_URL: URLs and web addresses
    - PRIVATE_DATE: Dates of birth, anniversaries, etc.
    - SECRET: API keys, passwords, tokens
"""

import sys


def main():
    """Main entry point."""
    from pura.cli import cli_main

    cli_main()


if __name__ == "__main__":
    main()
