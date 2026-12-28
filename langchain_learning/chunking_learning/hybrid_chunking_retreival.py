import hashlib
import math
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

PROJECT_DIR = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = Path(__file__).resolve().parent
INDEX_NAME = "semantic-hybrid-demo"
NAMESPACE = "semantic-hybrid"
BREAKPOINT_PERCENTILE = 75
MAX_CHUNK_CHARACTERS = 1000
INDEX_READY_TIMEOUT_SECONDS = 60
RESULT_COUNT = 5
DENSE_WEIGHT = 0.6


def _cosine_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Sentence embeddings have inconsistent dimensions.")

    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("The embedding model returned a zero-length vector.")
    return 1 - dot_product / (left_norm * right_norm)


def semantic_chunk_document(
    document: Document,
    embeddings: OllamaEmbeddings,
) -> list[Document]:
    """Split a document at unusually large semantic distances between sentences."""
    normalized_text = " ".join(document.page_content.split())
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_text)
        if sentence.strip()
    ]
    if not sentences:
        return []
    if len(sentences) == 1:
        return [Document(page_content=sentences[0], metadata=document.metadata.copy())]

    sentence_vectors = embeddings.embed_documents(sentences)
    print(f"Semantic chunking: {len(sentences)} sentences, {len(sentence_vectors)} embeddings.")
    distances = [
        _cosine_distance(sentence_vectors[index], sentence_vectors[index + 1])
        for index in range(len(sentence_vectors) - 1)
    ]
    sorted_distances = sorted(distances)
    percentile_position = BREAKPOINT_PERCENTILE / 100 * (len(sorted_distances) - 1)
    lower_index = math.floor(percentile_position)
    upper_index = math.ceil(percentile_position)
    fraction = percentile_position - lower_index
    breakpoint = (
        sorted_distances[lower_index] * (1 - fraction)
        + sorted_distances[upper_index] * fraction
    )

    chunks: list[Document] = []
    current_sentences = [sentences[0]]
    for index, sentence in enumerate(sentences[1:]):
        current_text = " ".join(current_sentences)
        distance = distances[index]
        if (
            distance > breakpoint
            or len(current_text) + len(sentence) + 1 > MAX_CHUNK_CHARACTERS
        ):
            chunks.append(
                Document(
                    page_content=current_text,
                    metadata=document.metadata.copy(),
                )
            )
            current_sentences = [sentence]
        else:
            current_sentences.append(sentence)

    if current_sentences:
        chunks.append(
            Document(
                page_content=" ".join(current_sentences),
                metadata=document.metadata.copy(),
            )
        )
    return chunks


def load_markdown_documents() -> list[Document]:
    documents = [
        Document(
            page_content=path.read_text(encoding="utf-8").strip(),
            metadata={"source": str(path), "document_type": "markdown"},
        )
        for path in sorted(DOCUMENTS_DIR.glob("*.md"))
    ]
    documents = [document for document in documents if document.page_content]
    if not documents:
        raise FileNotFoundError(f"No non-empty Markdown documents found in {DOCUMENTS_DIR}")
    return documents


def main() -> None:
    load_dotenv(PROJECT_DIR / ".env")
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError(
            f"Set PINECONE_API_KEY in {PROJECT_DIR / '.env'} "
            "or export it in your environment."
        )

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    embedding_dimension = len(embeddings.embed_query("dimension check"))
    if embedding_dimension == 0:
        raise ValueError("The embedding model returned an empty vector.")

    pinecone = Pinecone(api_key=pinecone_api_key)
    if not pinecone.has_index(INDEX_NAME):
        pinecone.create_index(
            name=INDEX_NAME,
            dimension=embedding_dimension,
            metric="    ",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        index_description = pinecone.describe_index(INDEX_NAME)
        existing_dimension = index_description.dimension
        if existing_dimension != embedding_dimension:
            raise ValueError(
                f"Pinecone index {INDEX_NAME!r} has dimension {existing_dimension}, "
                f"but the embedding model produces dimension {embedding_dimension}."
            )
        if index_description.metric not in {"cosine", "dotproduct"}:
            raise ValueError(
                f"Pinecone index {INDEX_NAME!r} uses metric "
                f"{index_description.metric!r}, which is not supported for dense "
                "similarity search."
            )

    deadline = time.monotonic() + INDEX_READY_TIMEOUT_SECONDS
    while not pinecone.describe_index(INDEX_NAME).status.ready:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Pinecone index {INDEX_NAME!r} was not ready after "
                f"{INDEX_READY_TIMEOUT_SECONDS} seconds."
            )
        time.sleep(1)

    source_documents = load_markdown_documents()
    chunks = [
        chunk
        for document in source_documents
        for chunk in semantic_chunk_document(document, embeddings)
    ]
    if not chunks:
        raise ValueError("Semantic chunking produced no chunks.")

    vector_ids = [
        hashlib.sha256(
            f"{chunk.metadata['source']}:{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for chunk in chunks
    ]
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=vector_ids,
        index_name=INDEX_NAME,
        namespace=NAMESPACE,
        pinecone_api_key=pinecone_api_key,
    )

    dense_retriever = vectorstore.as_retriever(
        search_kwargs={"k": RESULT_COUNT}
    )
    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        k=RESULT_COUNT,
    )
    hybrid_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[DENSE_WEIGHT, 1 - DENSE_WEIGHT],
    )

    print(
        f"Indexed {len(chunks)} semantic chunks from {len(source_documents)} "
        f"Markdown documents in {INDEX_NAME!r}/{NAMESPACE!r}."
    )

    query = "Tell me about Sholay and Arijit Singh's music."
    results = hybrid_retriever.invoke(query)
    if not results:
        raise RuntimeError(
            f"No chunks were retrieved for {query!r} from "
            f"{INDEX_NAME!r}/{NAMESPACE!r}."
        )

    print(f"\nRetrieved {len(results)} chunks for: {query}")
    for result in results:
        print(f"\nSource: {result.metadata.get('source', 'unknown')}")
        print(result.page_content)


if __name__ == "__main__":
    main()
