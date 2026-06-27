"""
Core RAG pipeline: ties together retrieval and generation.
"""

from src.retrieval.vector_store import VectorStore
from src.generation.llm import LLMGenerator
from config.settings import TOP_K_CHUNKS


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm = LLMGenerator()

    def query(self, question: str, top_k: int = TOP_K_CHUNKS) -> dict:
        """
        Full RAG pass:
          1. Retrieve top-k relevant chunks from ChromaDB
          2. Feed them + the question into the LLM
          3. Return the answer along with the source chunks for transparency
        """
        retrieved_chunks = self.vector_store.search(question, top_k=top_k)

        if not retrieved_chunks:
            return {
                "answer": "No relevant sections found in the indexed documents.",
                "sources": [],
            }

        answer = self.llm.generate(question, retrieved_chunks)

        return {
            "answer": answer,
            "sources": [
                {
                    "source": c["source"],
                    "chunk_index": c["chunk_index"],
                    "similarity_score": c["similarity_score"],
                    "preview": c["text"][:200] + "…",
                }
                for c in retrieved_chunks
            ],
        }
