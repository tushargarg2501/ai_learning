
import os
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone

from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
)
from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.prompts import PromptTemplate

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.retrievers.bm25 import BM25Retriever


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------


BASE_DIR = Path(__file__).resolve().parent.parent

print("Current Python file:", Path(__file__).resolve())
print("Base directory:", BASE_DIR)
print("Environment file:", BASE_DIR / ".env")
print("Child chunks file:", BASE_DIR / "data" / "child_chunks.jsonl")
print("Parent chunks file:", BASE_DIR / "data" / "parent_chunks.jsonl")

load_dotenv(BASE_DIR / ".env")


CHILD_FILE = BASE_DIR / "data" / "child_chunks.jsonl"
PARENT_FILE = BASE_DIR / "data" / "parent_chunks.jsonl"

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = "sbi-credit-policies"
NAMESPACE = "sbi-policies"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
OLLAMA_MODEL = "qwen2.5:1.5b"

# True: create/upsert embeddings into Pinecone
# False: use existing Pinecone vectors
INGEST = False

TOP_K = 5


# --------------------------------------------------
# 2. CONFIGURE EMBEDDING MODEL AND LLM
# --------------------------------------------------

embed_model = HuggingFaceEmbedding(
    model_name=EMBED_MODEL,
    device="cpu",
    normalize=True,
    embed_batch_size=8
)

llm = Ollama(
    model=OLLAMA_MODEL,
    request_timeout=180.0,
    temperature=0,
    context_window=4096,
)

Settings.embed_model = embed_model
Settings.llm = llm


# --------------------------------------------------
# 3. LOAD EXISTING CHILD CHUNKS
# --------------------------------------------------

def read_jsonl(file_path: Path) -> list[dict]:

    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def extract_text(record: dict) -> str:

    # Adaptable to common JSONL field names
    for key in ("chunk_text", "text", "content", "page_content"):
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value

    raise ValueError(
        f"Cannot find chunk text field. Available keys: {list(record.keys())}"
    )


def load_child_nodes() -> list[TextNode]:

    records = read_jsonl(CHILD_FILE)

    nodes = []

    for i, record in enumerate(records):

        text = extract_text(record)

        metadata = record.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        # Preserve important fields if stored at the top level.
        for key in (
            "parent_id",
            "section",
            "page",
            "page_number",
            "document_id",
            "source",
        ):
            if key in record:
                metadata[key] = record[key]

        node_id = (
            record.get("chunk_id")
            or record.get("id")
            or f"sbi-child-{i}"
        )

        # Pinecone metadata should contain serializable values.
        metadata = {
            str(k): v
            for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool))
            or (
                isinstance(v, list)
                and all(isinstance(x, (str, int, float, bool)) for x in v)
            )
        }

        nodes.append(
            TextNode(
                id_=str(node_id),
                text=text,
                metadata=metadata,
            )
        )

    print(f"Loaded {len(nodes)} child nodes")

    return nodes


# --------------------------------------------------
# 4. CONNECT TO PINECONE
# --------------------------------------------------

def connect_pinecone():

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing from .env")

    pc = Pinecone(api_key=PINECONE_API_KEY)

    pinecone_index = pc.Index(INDEX_NAME)

    vector_store = PineconeVectorStore(
        pinecone_index=pinecone_index,
        namespace=NAMESPACE,
        text_key="chunk_text"
    )

    return vector_store


# --------------------------------------------------
# 5. CREATE OR LOAD VECTOR INDEX
# --------------------------------------------------

def create_or_load_index(vector_store, nodes):

    if INGEST:

        print("Creating/upserting vectors into Pinecone...")

        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )

        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True,
        )

        print("Indexing completed")

    else:

        print("Loading existing Pinecone vector index...")

        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )

    return index


# --------------------------------------------------
# 6. CREATE BM25 RETRIEVER
# --------------------------------------------------

def create_bm25_retriever(nodes):

    # BM25 needs the original child text.
    # It works locally using an inverted keyword index.

    docstore = SimpleDocumentStore()

    docstore.add_documents(nodes)

    bm25_retriever = BM25Retriever.from_defaults(
        docstore=docstore,
        similarity_top_k=TOP_K,
    )

    return bm25_retriever


# --------------------------------------------------
# 7. CREATE SEMANTIC + BM25 HYBRID RETRIEVER
# --------------------------------------------------

def create_hybrid_retriever(index, bm25_retriever):

    semantic_retriever = index.as_retriever(
        similarity_top_k=TOP_K
    )

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[
            semantic_retriever,
            bm25_retriever,
        ],
        similarity_top_k=TOP_K,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )

    return hybrid_retriever


# --------------------------------------------------
# 8. RETRIEVE DOCUMENTS
# --------------------------------------------------

def retrieve_context(retriever, question: str):

    retrieved_nodes = retriever.retrieve(question)

    print("\nRetrieved chunks:")

    contexts = []

    for i, item in enumerate(retrieved_nodes, start=1):

        node = item.node
        text = node.get_content()

        metadata = node.metadata

        section = metadata.get("section", "Unknown section")
        page = metadata.get("page", metadata.get("page_number", "Unknown"))

        print(
            f"\nChunk {i} | "
            f"Section: {section} | "
            f"Page: {page} | "
            f"Score: {item.score}"
        )

        contexts.append(
            f"""
            [SOURCE {i}]
            Section: {section}
            Page: {page}
            Parent ID: {metadata.get('parent_id', 'N/A')}

            Content:
            {text}
            """
        )

    return "\n\n".join(contexts)


# --------------------------------------------------
# 9. CREATE PROMPT
# --------------------------------------------------

QA_PROMPT = PromptTemplate(
    """
You are an assistant answering questions about SBI credit card policies.

Use ONLY the information available in the supplied context.

Rules:
1. Do not invent interest rates, fees, dates or policy conditions.
2. If the answer is not available in the context, say:
   "I could not find this information in the supplied policy documents."
3. Explain the answer clearly.
4. Mention the relevant section and page when available.
5. Do not repeat the same information.
6. If different policy periods contain different values, explain the
   difference and identify the applicable period if the context supports it.

Context:
---------------------
{context}
---------------------

Question:
{question}

Answer:
"""
)


# --------------------------------------------------
# 10. GENERATE ANSWER USING OLLAMA
# --------------------------------------------------

def generate_answer(question: str, context: str):

    prompt = QA_PROMPT.format(
        context=context,
        question=question,
    )

    print("\nSending final context and prompt to Ollama...")

    response = llm.complete(prompt)

    return str(response)


# --------------------------------------------------
# 11. COMPLETE RAG PIPELINE
# --------------------------------------------------

def main():

    print("Starting LlamaIndex RAG pipeline")

    # Load the same child chunks used by your existing pipeline.
    child_nodes = load_child_nodes()

    # Connect to Pinecone.
    vector_store = connect_pinecone()

    # Create index or load existing index.
    index = create_or_load_index(
        vector_store,
        child_nodes,
    )

    # Build BM25 over the same child chunks.
    bm25_retriever = create_bm25_retriever(child_nodes)

    # Combine dense and sparse retrieval.
    hybrid_retriever = create_hybrid_retriever(
        index,
        bm25_retriever,
    )

    print("\nRAG pipeline is ready")

    while True:

        question = input("\nAsk your question (or type exit): ")

        if question.strip().lower() == "exit":
            break

        if not question.strip():
            continue

        # Retrieval
        context = retrieve_context(
            hybrid_retriever,
            question,
        )

        if not context.strip():
            print("No relevant context found.")
            continue

        # Generation
        answer = generate_answer(
            question,
            context,
        )

        print("\n========== FINAL ANSWER ==========")
        print(answer)
        print("==================================")


if __name__ == "__main__":
    main()