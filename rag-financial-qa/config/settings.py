"""
Central configuration for the RAG pipeline.
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHROMA_PERSIST_DIR = BASE_DIR / "data" / "chroma_db"

# Chunking
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 150        # overlap between consecutive chunks

# Embedding
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # sentence-transformers model
COLLECTION_NAME = "financial_docs"

# Retrieval
TOP_K_CHUNKS = 5           # number of chunks to retrieve per query

# LLM
LLM_MODEL = "gpt-3.5-turbo"            # swap for any OpenAI-compatible model
LLM_TEMPERATURE = 0.0                   # deterministic — grounded answers only
MAX_TOKENS = 1024

# API Keys (loaded from environment)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
