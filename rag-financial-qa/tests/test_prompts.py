"""Unit tests for prompt builder."""

from src.generation.prompts import build_prompt, SYSTEM_PROMPT


MOCK_CHUNKS = [
    {"text": "Revenue was $50B in FY2023.", "source": "apple_10k.txt", "chunk_index": 0},
    {"text": "Net income grew by 12% year over year.", "source": "apple_10k.txt", "chunk_index": 1},
]


def test_prompt_contains_question():
    prompt = build_prompt("What was the revenue?", MOCK_CHUNKS)
    assert "What was the revenue?" in prompt


def test_prompt_contains_chunk_text():
    prompt = build_prompt("What was the revenue?", MOCK_CHUNKS)
    assert "Revenue was $50B" in prompt


def test_system_prompt_nonempty():
    assert len(SYSTEM_PROMPT) > 50


def test_prompt_contains_source_label():
    prompt = build_prompt("Revenue?", MOCK_CHUNKS)
    assert "apple_10k.txt" in prompt
