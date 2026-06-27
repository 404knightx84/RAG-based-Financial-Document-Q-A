"""
Simple CLI-based conversational interface.
Supports iterative follow-up questions on the same indexed document.
"""

from src.generation.rag_pipeline import RAGPipeline
from src.ingestion.loader import load_document, list_available_documents
from src.ingestion.chunker import chunk_document
from src.retrieval.vector_store import VectorStore


class FinancialQAChat:
    def __init__(self):
        self.pipeline = RAGPipeline()
        self.history: list[dict] = []   # conversation history for context

    def ingest(self, file_path: str) -> None:
        """Ingest a new document into the vector store."""
        print(f"\n  Loading '{file_path}'...")
        text = load_document(file_path)
        chunks = chunk_document(text, source_name=file_path.split("/")[-1])
        print(f"  Split into {len(chunks)} chunks. Embedding...")
        store = VectorStore()
        store.add_chunks(chunks)

    def ask(self, question: str, show_sources: bool = False) -> str:
        result = self.pipeline.query(question)
        self.history.append({"question": question, "answer": result["answer"]})

        if show_sources:
            print("\n  [Sources used]")
            for s in result["sources"]:
                print(f"    • {s['source']} | chunk {s['chunk_index']} | score {s['similarity_score']}")
                print(f"      …{s['preview']}")

        return result["answer"]

    def run(self):
        """Interactive REPL loop."""
        print("\nCommands:")
        print("  /ingest <path>  — load a new 10-K filing")
        print("  /docs           — list ingested documents")
        print("  /sources        — toggle source display on/off")
        print("  /history        — show conversation history")
        print("  /clear          — clear conversation history")
        print("  /exit           — quit\n")

        show_sources = False

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not user_input:
                continue

            if user_input.startswith("/ingest "):
                path = user_input[len("/ingest "):].strip()
                self.ingest(path)

            elif user_input == "/docs":
                docs = list_available_documents()
                if docs:
                    for d in docs:
                        print(f"  • {d['name']}  ({d['size_kb']} KB)")
                else:
                    print("  No documents found in data/raw/")

            elif user_input == "/sources":
                show_sources = not show_sources
                print(f"  Source display: {'ON' if show_sources else 'OFF'}")

            elif user_input == "/history":
                for i, turn in enumerate(self.history, 1):
                    print(f"\n  [{i}] Q: {turn['question']}")
                    print(f"       A: {turn['answer'][:200]}…")

            elif user_input == "/clear":
                self.history = []
                print("  Conversation history cleared.")

            elif user_input == "/exit":
                print("Goodbye.")
                break

            else:
                answer = self.ask(user_input, show_sources=show_sources)
                print(f"\nAssistant: {answer}\n")
