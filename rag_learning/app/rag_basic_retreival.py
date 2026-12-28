
"""
Basic RAG Retrieval
-------------------
1. Convert user query into an embedding using BGE.
2. Search existing child vectors in Pinecone.
3. Retrieve top 5 relevant chunks.
4. Display chunk content and metadata.
"""

from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore

from app.config import (
    PINECONE_NAMESPACE,
    PINECONE_INDEX_NAME
)

from app.embeddings import (
    create_embedding,
    create_embeddings
)

from app.pinecone_db import create_index


# --------------------------------------------------
# STEP 1: LangChain Embedding Adapter
# --------------------------------------------------

class BGEEmbeddings(Embeddings):

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple documents.
        """
        return create_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        """
        Generate embedding for a user query.
        """
        return create_embedding(text)


# --------------------------------------------------
# STEP 2: Initialize Embedding Model Adapter
# --------------------------------------------------

print("\nSTEP 1: Initializing BGE embedding adapter...", flush=True)

embedding_model = BGEEmbeddings()

print("STEP 1: Embedding adapter initialized.", flush=True)


# --------------------------------------------------
# STEP 3: Connect to Existing Pinecone Index
# --------------------------------------------------

print("\nSTEP 2: Connecting LangChain to Pinecone...", flush=True)

vector_store = PineconeVectorStore(
    index=create_index(),
    embedding=embedding_model,
    namespace=PINECONE_NAMESPACE,
    text_key="chunk_text"
)

print("STEP 2: Pinecone vector store initialized.", flush=True)

print(f"Index name: {PINECONE_INDEX_NAME}")
print(f"Namespace: {PINECONE_NAMESPACE}")


# --------------------------------------------------
# STEP 4: Create Retriever
# --------------------------------------------------

print("\nSTEP 3: Creating retriever...", flush=True)

retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 5
    }
)

print("STEP 3: Retriever created successfully.", flush=True)


# --------------------------------------------------
# STEP 5: Retrieve Relevant Chunks
# --------------------------------------------------

def retrieve_chunks(query: str):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    print("\nSTEP 4: Sending query to retriever...", flush=True)

    # LangChain embeds the query and searches Pinecone.
    documents = retriever.invoke(query)

    print(
        f"STEP 5: Retrieved {len(documents)} documents.",
        flush=True
    )

    return documents


# --------------------------------------------------
# STEP 6: Display Retrieved Documents
# --------------------------------------------------

def display_results(documents):

    if not documents:
        print("\nNo matching documents found.")
        return

    for i, document in enumerate(documents, start=1):

        print("\n" + "=" * 70)
        print(f"RETRIEVED CHUNK: {i}")
        print("=" * 70)

        print("\nCHUNK CONTENT:")
        print(document.page_content)

        print("\nCHUNK METADATA:")
        for key, value in document.metadata.items():
            print(f"{key}: {value}")

    print("\n" + "=" * 70)
    print(f"Total chunks retrieved: {len(documents)}")
    print("=" * 70)


# --------------------------------------------------
# STEP 7: Main Execution
# --------------------------------------------------

def main():

    print("\nBASIC RAG RETRIEVAL STARTED", flush=True)

    query = "What is the finance charge on an SBI credit card?"

    print(f"\nUSER QUERY: {query}")

    documents = retrieve_chunks(query)

    display_results(documents)

    print("\nBASIC RAG RETRIEVAL COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
