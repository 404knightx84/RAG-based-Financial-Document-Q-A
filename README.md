# RAG-based-Financial-Document-Q-A

A conversational AI system that lets users ask natural language questions directly against dense financial documents (10-K annual filings) instead of manually searching through hundreds of pages.
What it does:

Ingests long, unstructured financial filings (10-Ks)
Lets users ask questions in plain English (e.g., "What was the company's revenue growth last year?")
Returns accurate, context-aware answers pulled directly from the source document

Key contributions / what I built:

Document Processing: Built a pipeline to chunk large 10-K filings into smaller, semantically meaningful segments suitable for embedding
Vector Storage: Used ChromaDB as a vector database to store document embeddings, enabling fast similarity search across thousands of text chunks
RAG Pipeline: Implemented Retrieval-Augmented Generation using LangChain — retrieving the most relevant document chunks for a given query, then feeding them to an LLM to generate a grounded, accurate answer
Prompt Engineering: Designed prompts to reduce hallucination and keep the LLM's answers strictly grounded in retrieved document content
Query Interface: Built a simple conversational interface allowing iterative follow-up questions on the same document

Why it matters:

Financial analysts spend hours manually reading filings. This system compresses that into seconds — letting users query a 200-page document the same way they'd ask a colleague a question.
