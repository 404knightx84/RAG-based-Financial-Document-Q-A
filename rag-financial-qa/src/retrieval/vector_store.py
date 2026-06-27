"""
ChromaDB vector store wrapper.
Handles embedding, upsert, and similarity search of document chunks.
"""

from typing import List, Dict
import chromadb
from chromadb.utils import embedding_functions
from config.settings import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K_CHUNKS,
)


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Dict]) -> None:
        """
        Embeds and stores a list of text chunks in ChromaDB.
        chunks: [{"text": str, "source": str, "chunk_index": int}]
        """
        ids = [f"{c['source']}__chunk_{c['chunk_index']}" for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

        # Upsert to avoid duplicates on re-ingestion
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        print(f"  ✓ Stored {len(chunks)} chunks in ChromaDB.")

    def search(self, query: str, top_k: int = TOP_K_CHUNKS) -> List[Dict]:
        """
        Returns the top-k most semantically similar chunks to the query.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", -1),
                "similarity_score": round(1 - dist, 4),
            })
        return chunks

    def collection_info(self) -> Dict:
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
        }

    def delete_collection(self) -> None:
        self.client.delete_collection(COLLECTION_NAME)
        print(f"  ✓ Deleted collection '{COLLECTION_NAME}'.")
