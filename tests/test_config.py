"""Tests for configuration safety and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from app.config import load_settings


def test_settings_repr_hides_api_keys():
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="secret-gemini-key",
        pinecone_api_key="secret-pinecone-key",
    )

    text = repr(settings)

    assert "secret-gemini-key" not in text
    assert "secret-pinecone-key" not in text
    assert "chat_model" in text
    assert "pinecone_index_name" in text


def test_env_example_contains_only_safe_placeholders():
    sample = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    values = {}
    for line in sample.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key, value = stripped.split("=", 1)
            values[key.strip()] = value

    assert "[TEMPLATE]" not in sample
    assert values["GEMINI_API_KEY"] == "your-gemini-api-key-here"
    assert values["PINECONE_API_KEY"] == "your-pinecone-api-key-here"
    assert "AIza" not in sample
    assert "pcsk_" not in sample
