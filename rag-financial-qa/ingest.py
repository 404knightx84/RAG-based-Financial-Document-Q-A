"""
Standalone ingestion script.
Usage: python ingest.py path/to/10k.pdf
"""

import sys
from src.ingestion.loader import load_document
from src.ingestion.chunker import chunk_document
from src.retrieval.vector_store import VectorStore


def ingest(file_path: str):
    print(f"Loading: {file_path}")
    text = load_document(file_path)
    print(f"Document length: {len(text):,} characters")

    chunks = chunk_document(text, source_name=file_path.split("/")[-1])
    print(f"Chunks created: {len(chunks)}")

    store = VectorStore()
    store.add_chunks(chunks)

    info = store.collection_info()
    print(f"ChromaDB collection '{info['name']}' now has {info['count']} total chunks.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_10k_file>")
        sys.exit(1)
    ingest(sys.argv[1])
