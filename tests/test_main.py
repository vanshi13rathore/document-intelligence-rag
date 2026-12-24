"""Tests for the command-line interface."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import app.main as main_module
from app.config import load_settings


def test_cmd_ingest_rejects_oversized_file_before_ingesting(monkeypatch, tmp_path, capsys):
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-1.7\n" + b"x" * (1024 * 1024 + 1))
    settings = replace(load_settings(env_file=None), max_file_size_mb=1)
    calls = []

    class FakePipeline:
        @classmethod
        def from_settings(cls, loaded_settings):
            return cls()

        def ensure_index(self, create=False):
            return False

        def ingest_pdf(self, data, filename):
            calls.append(filename)

    monkeypatch.setattr(main_module, "RagPipeline", FakePipeline)
    exit_code = main_module.cmd_ingest(
        settings, SimpleNamespace(files=[str(big)])
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert calls == []
    assert "larger than the limit of 1 MB" in captured.err
