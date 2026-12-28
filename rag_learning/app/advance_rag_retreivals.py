
import json
import re
import hashlib
from pathlib import Path
from difflib import SequenceMatcher

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import ChatOllama

from app.config import BASE_DIR
from app.rag_basic_retreival import vector_store


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CHILD_CHUNKS_PATH = BASE_DIR / "data" / "child_chunks.jsonl"

SEMANTIC_TOP_K = 10
BM25_TOP_K = 10
FINAL_TOP_K = 3

RRF_K = 60

# Enable only when you want LLM-based compression.
ENABLE_COMPRESSION = False

# Avoid removing chunks just because they share a topic.
NEAR_DUPLICATE_THRESHOLD = 0.92


def format_context(documents):
    """
    Convert retrieved LangChain Documents into one context string.
    This is the context that will be passed to the LLM.
    """
    return "\n\n".join(
        document.page_content
        for document in documents
    )
# --------------------------------------------------
# 1. Load child chunks for BM25
# --------------------------------------------------

def load_child_chunks():

    documents = []

    with open(CHILD_CHUNKS_PATH, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            item = json.loads(line)

            documents.append(
                Document(
                    page_content=item["text"],
                    metadata={
                        key: value
                        for key, value in item.items()
                        if key != "text"
                    }
                )
            )

    if not documents:
        raise ValueError("No child chunks found for BM25.")

    return documents


# --------------------------------------------------
# 2. Build BM25 retriever
# --------------------------------------------------

def build_bm25_retriever():

    documents = load_child_chunks()

    retriever = BM25Retriever.from_documents(documents)

    retriever.k = BM25_TOP_K

    return retriever


# --------------------------------------------------
# 3. Semantic search
# --------------------------------------------------

def semantic_search(query: str):

    documents = vector_store.similarity_search(
        query=query,
        k=SEMANTIC_TOP_K
    )

    return documents


# --------------------------------------------------
# 4. BM25 keyword search
# --------------------------------------------------

def bm25_search(query: str, bm25_retriever):

    documents = bm25_retriever.invoke(query)

    return documents


# --------------------------------------------------
# 5. Create a stable key for matching chunks
# --------------------------------------------------

def get_chunk_key(document: Document):

    normalized_text = re.sub(
        r"\s+",
        " ",
        document.page_content.strip().lower()
    )

    return hashlib.sha256(
        normalized_text.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 6. Reciprocal Rank Fusion
# --------------------------------------------------

def reciprocal_rank_fusion(
    semantic_documents,
    bm25_documents,
    rrf_k=RRF_K
):

    fused_results = {}

    retriever_results = [
        semantic_documents,
        bm25_documents
    ]

    for documents in retriever_results:

        for rank, document in enumerate(documents, start=1):

            chunk_key = get_chunk_key(document)

            if chunk_key not in fused_results:

                fused_results[chunk_key] = {
                    "document": document,
                    "score": 0.0
                }

            fused_results[chunk_key]["score"] += (
                1.0 / (rrf_k + rank)
            )

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results


# --------------------------------------------------
# 7. Duplicate detection
# --------------------------------------------------

def remove_duplicate_chunks(ranked_results):

    unique_results = []

    for result in ranked_results:

        current_text = result["document"].page_content

        is_duplicate = False

        for existing in unique_results:

            existing_text = (
                existing["document"].page_content
            )

            similarity = SequenceMatcher(
                None,
                current_text.lower(),
                existing_text.lower()
            ).ratio()

            if similarity >= NEAR_DUPLICATE_THRESHOLD:

                is_duplicate = True
                break

        if not is_duplicate:
            unique_results.append(result)

    return unique_results


# --------------------------------------------------
# 8. Optional contextual compression
# --------------------------------------------------




# --------------------------------------------------
# 9. Complete advanced retrieval pipeline
# --------------------------------------------------

def advanced_retrieve(query: str):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    print("\n1. Running semantic search...")

    semantic_documents = semantic_search(query)

    print(
        f"Semantic results: {len(semantic_documents)}"
    )

    print("\n2. Running BM25 search...")

    bm25_retriever = build_bm25_retriever()

    bm25_documents = bm25_search(
        query,
        bm25_retriever
    )

    print(f"BM25 results: {len(bm25_documents)}")

    print("\n3. Applying Reciprocal Rank Fusion...")

    fused_results = reciprocal_rank_fusion(
        semantic_documents,
        bm25_documents
    )

    print(f"Fused unique results: {len(fused_results)}")

    print("\n4. Removing duplicate chunks...")

    unique_results = remove_duplicate_chunks(
        fused_results
    )

    print(f"Unique results: {len(unique_results)}")

    print("\n5. Selecting final top 3 chunks...")

    final_results = unique_results[:FINAL_TOP_K]

    final_documents = [
        item["document"]
        for item in final_results
    ]

    for rank, result in enumerate(final_results, start=1):

        result["document"].metadata["rrf_score"] = (
            result["score"]
        )

        print(f"\nRank: {rank}")
        print(f"RRF Score: {result['score']:.6f}")
        print(f"Section: {result['document'].metadata}")
        print(result["document"].page_content[:500])

    # --------------------------------------------------
    # 6. Optional compression
    # --------------------------------------------------

    if ENABLE_COMPRESSION and final_documents:

        print("\n6. Compressing retrieved chunks...")

        # final_documents = compress_chunks(
        #     query,
        #     final_documents
        # )

    
    return final_documents


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    query = (
        "What is the finance charge on an SBI "
        "credit card and when is it applied?"
    )

    results = advanced_retrieve(query)

    print("\n========== FINAL RETRIEVED CONTEXT ==========")

    for index, document in enumerate(results, start=1):

        print(f"\nCHUNK {index}")
        print(document.page_content)
        print("Metadata:", document.metadata)
