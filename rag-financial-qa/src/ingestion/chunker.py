"""
Splits long financial documents into semantically meaningful chunks
suitable for embedding and retrieval.
"""

from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_document(text: str, source_name: str = "unknown") -> List[dict]:
    """
    Splits raw document text into overlapping chunks.

    Returns a list of dicts:
        { "text": str, "source": str, "chunk_index": int }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(text)

    return [
        {
            "text": chunk,
            "source": source_name,
            "chunk_index": i,
        }
        for i, chunk in enumerate(raw_chunks)
    ]
