# RAG-based Financial Document Q&A

A conversational AI system for querying SEC 10-K annual filings using natural language.
Built with LangChain, ChromaDB, and OpenAI — answers grounded strictly in document content.

---

## Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# Edit .env → add OPENAI_API_KEY=sk-...

# 3. Ingest a filing
python ingest.py data/raw/your_10k.pdf

# 4. Start chatting
python main.py
```

---

## Project Structure

```
rag-financial-qa/
├── main.py                     # Entry point (conversational interface)
├── ingest.py                   # Standalone ingestion script
├── config/
│   └── settings.py             # Chunk size, model names, top-k, paths
├── src/
│   ├── ingestion/
│   │   ├── loader.py           # PDF / TXT document loader
│   │   └── chunker.py          # RecursiveCharacterTextSplitter wrapper
│   ├── retrieval/
│   │   └── vector_store.py     # ChromaDB: embed, upsert, similarity search
│   ├── generation/
│   │   ├── prompts.py          # Anti-hallucination prompt templates
│   │   ├── llm.py              # OpenAI chat completions wrapper
│   │   └── rag_pipeline.py     # Full RAG pass (retrieve → generate)
│   └── interface/
│       └── chat.py             # CLI REPL with /ingest, /sources, /history
├── tests/
│   ├── test_chunker.py
│   └── test_prompts.py
├── notebooks/
│   └── exploration.ipynb       # Ad-hoc chunk inspection & query debugging
├── data/
│   ├── raw/                    # Drop 10-K PDFs here
│   ├── processed/              # Intermediate outputs
│   └── chroma_db/              # Auto-created by ChromaDB (gitignored)
└── requirements.txt
```

---

## Example Queries

```
You: What was the company's total revenue in the last fiscal year?
You: How did gross margin change compared to the prior year?
You: What risk factors does the company cite related to interest rates?
You: Summarize the MD&A section's outlook for next year.
```

---

## Configuration

All tuneable parameters live in `config/settings.py`:

| Parameter | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | 150 | Overlap between chunks |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence-transformers model |
| `TOP_K_CHUNKS` | 5 | Chunks retrieved per query |
| `LLM_MODEL` | gpt-3.5-turbo | Any OpenAI-compatible model |

---

## Running Tests

```bash
pytest tests/ -v
```
