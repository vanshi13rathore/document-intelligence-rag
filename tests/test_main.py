"""Tests for the command-line interface."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

import app.main as main_module
from app.config import DEMO_DOCUMENT_FILENAME, DEMO_NAMESPACE, load_settings
from app.models import IndexedDocument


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


@pytest.mark.parametrize(
    "command,args",
    [
        ("cmd_create_index", SimpleNamespace()),
        ("cmd_ingest", SimpleNamespace(files=["report.pdf"])),
        ("cmd_delete", SimpleNamespace(doc_id="abc")),
    ],
)
def test_demo_mode_blocks_admin_commands(monkeypatch, capsys, command, args):
    settings = replace(
        load_settings(env_file=None),
        app_mode="demo",
        pinecone_namespace=DEMO_NAMESPACE,
    )

    class FailPipeline:
        @classmethod
        def from_settings(cls, loaded_settings):
            raise AssertionError("admin command must be blocked before building the pipeline")

    monkeypatch.setattr(main_module, "RagPipeline", FailPipeline)
    exit_code = getattr(main_module, command)(settings, args)

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "disabled in public demo mode" in captured.err


def test_demo_ask_is_scoped_to_the_demo_handbook(monkeypatch, capsys):
    settings = replace(
        load_settings(env_file=None),
        app_mode="demo",
        pinecone_namespace=DEMO_NAMESPACE,
    )
    asked = []

    class FakeAnswerPipeline:
        @classmethod
        def from_settings(cls, loaded_settings):
            return cls()

        def ensure_index(self, create=False):
            return False

        def list_documents(self):
            return [
                IndexedDocument("p" * 64, "resume.pdf", 5, [1]),
                IndexedDocument("d" * 64, DEMO_DOCUMENT_FILENAME, 3, [1, 2, 3]),
            ]

        def ask(self, question, doc_id=None):
            asked.append((question, doc_id))
            return SimpleNamespace(text="Demo answer", sources=[])

    monkeypatch.setattr(main_module, "RagPipeline", FakeAnswerPipeline)
    exit_code = main_module.cmd_ask(settings, SimpleNamespace(question="What are the hours?"))

    captured = capsys.readouterr()
    assert exit_code == 0
    assert asked == [("What are the hours?", "d" * 64)]
    assert "Demo answer" in captured.out
