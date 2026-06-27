"""
RAG-based Financial Document Q&A
Entry point for the conversational interface.
"""

from src.interface.chat import FinancialQAChat


def main():
    print("=" * 60)
    print("  RAG Financial Document Q&A")
    print("  Ask questions about 10-K filings in plain English")
    print("=" * 60)

    chat = FinancialQAChat()
    chat.run()


if __name__ == "__main__":
    main()
