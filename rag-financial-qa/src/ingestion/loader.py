"""
Loads raw 10-K filings (PDF or plain text) from the data/raw directory.
"""

from pathlib import Path
from typing import List, Dict


def load_document(file_path: str | Path) -> str:
    """
    Load a single document. Supports .txt and .pdf files.
    Returns the raw text content.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if path.suffix == ".txt":
        return path.read_text(encoding="utf-8")

    if path.suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("Install pdfplumber: pip install pdfplumber")

        text_parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n\n".join(text_parts)

    raise ValueError(f"Unsupported file type: {path.suffix}. Use .txt or .pdf")


def list_available_documents(raw_dir: str | Path = None) -> List[Dict]:
    """
    List all .txt and .pdf files in the raw data directory.
    Returns a list of dicts with name, path, and size_kb.
    """
    from config.settings import DATA_RAW_DIR

    target = Path(raw_dir) if raw_dir else DATA_RAW_DIR
    docs = []

    for ext in ("*.pdf", "*.txt"):
        for fp in sorted(target.glob(ext)):
            docs.append({
                "name": fp.name,
                "path": str(fp),
                "size_kb": round(fp.stat().st_size / 1024, 1),
            })

    return docs
