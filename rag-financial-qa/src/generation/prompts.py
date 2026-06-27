"""
Prompt templates engineered to reduce hallucination and keep
LLM answers strictly grounded in retrieved document content.
"""

SYSTEM_PROMPT = """You are a financial analyst assistant specializing in SEC 10-K filings.
Your job is to answer questions using ONLY the document excerpts provided below.

Rules you must follow:
1. Answer strictly from the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer, say:
   "The provided document sections do not contain enough information to answer this question."
3. When referencing figures or facts, cite which part of the document they come from.
4. Be concise and precise. Avoid padding or filler language.
5. Never fabricate numbers, dates, or company names.
"""

CONTEXT_TEMPLATE = """
--- RETRIEVED DOCUMENT SECTIONS ---
{context_blocks}
--- END OF DOCUMENT SECTIONS ---

User Question: {question}

Answer (grounded in the above sections only):"""


def build_prompt(question: str, retrieved_chunks: list) -> str:
    """
    Constructs the final prompt from the retrieved chunks and the user question.
    """
    context_blocks = "\n\n".join(
        f"[Section {i+1} | Source: {c['source']} | Chunk #{c['chunk_index']}]\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    return CONTEXT_TEMPLATE.format(context_blocks=context_blocks, question=question)
