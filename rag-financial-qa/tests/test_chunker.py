"""Unit tests for the document chunker."""

import pytest
from src.ingestion.chunker import chunk_document


SAMPLE_TEXT = "\n\n".join([f"Section {i}: " + ("Financial data. " * 80) for i in range(10)])


def test_chunk_count_nonzero():
    chunks = chunk_document(SAMPLE_TEXT, source_name="test.txt")
    assert len(chunks) > 0


def test_chunk_structure():
    chunks = chunk_document(SAMPLE_TEXT, source_name="test.txt")
    for c in chunks:
        assert "text" in c
        assert "source" in c
        assert "chunk_index" in c


def test_chunk_source_name():
    chunks = chunk_document(SAMPLE_TEXT, source_name="apple_10k.txt")
    assert all(c["source"] == "apple_10k.txt" for c in chunks)


def test_chunk_index_sequential():
    chunks = chunk_document(SAMPLE_TEXT, source_name="test.txt")
    indices = [c["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


def test_max_chunk_size():
    from config.settings import CHUNK_SIZE
    chunks = chunk_document(SAMPLE_TEXT, source_name="test.txt")
    for c in chunks:
        # Allow slight overage at boundaries
        assert len(c["text"]) <= CHUNK_SIZE * 1.2
