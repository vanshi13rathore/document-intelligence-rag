"""Tests for configuration safety and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app.config import DEMO_NAMESPACE, ConfigError, load_settings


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


def test_demo_mode_from_secrets_forces_public_demo_namespace(monkeypatch):
    for name in ("APP_MODE", "PINECONE_NAMESPACE", "GEMINI_API_KEY", "PINECONE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    secrets = {
        "APP_MODE": "demo",
        "PINECONE_NAMESPACE": "documents",
        "GEMINI_API_KEY": "secret-gemini-key",
        "PINECONE_API_KEY": "secret-pinecone-key",
        "EMBEDDING_DIMENSION": "768",
        "GEMINI_EMBED_TEXTS_PER_MINUTE": "100",
    }

    settings = load_settings(env_file=None, secrets=secrets)

    assert settings.is_demo is True
    assert settings.pinecone_namespace == DEMO_NAMESPACE == "public-demo"
    assert settings.require_gemini() == "secret-gemini-key"
    assert settings.require_pinecone() == "secret-pinecone-key"
    assert "secret-gemini-key" not in repr(settings)
    assert "secret-pinecone-key" not in repr(settings)


def test_local_mode_keeps_configured_namespace(monkeypatch):
    for name in ("APP_MODE", "PINECONE_NAMESPACE"):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(
        env_file=None,
        secrets={"APP_MODE": "local", "PINECONE_NAMESPACE": "local-docs"},
    )

    assert settings.is_demo is False
    assert settings.pinecone_namespace == "local-docs"


def test_invalid_app_mode_is_rejected(monkeypatch):
    monkeypatch.delenv("APP_MODE", raising=False)
    with pytest.raises(ConfigError, match="APP_MODE"):
        load_settings(env_file=None, secrets={"APP_MODE": "public"})


def test_demo_settings_reject_private_namespace():
    settings = replace(
        load_settings(env_file=None),
        app_mode="demo",
        pinecone_namespace="documents",
    )
    with pytest.raises(ConfigError, match="dedicated 'public-demo' namespace"):
        settings.validate()
