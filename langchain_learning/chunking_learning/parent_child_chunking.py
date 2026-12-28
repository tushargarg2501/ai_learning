import hashlib
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

POLICY_FILE = Path(__file__).with_name("banking_policies.md")
PROJECT_DIR = Path(__file__).resolve().parents[1]
INDEX_NAME = "banking-rag"
NAMESPACE = "banking-policy-demo"
RETRIEVAL_ATTEMPTS = 10
RETRIEVAL_RETRY_DELAY_SECONDS = 1

def main() -> None:
    load_dotenv(PROJECT_DIR / ".env")
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError(
            f"Set PINECONE_API_KEY in {PROJECT_DIR / '.env'} "
            "or export it in your environment."
        )

    # 1. Embedding model
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    embedding_dimension = len(embeddings.embed_query("dimension check"))
    print(f"Embedding model dimension: {embedding_dimension}")
    if embedding_dimension == 0:
        raise ValueError("The embedding model returned an empty vector.")

    # 2. Create the Pinecone index when it does not exist
    pinecone = Pinecone(api_key=pinecone_api_key)
    if not pinecone.has_index(INDEX_NAME):
        pinecone.create_index(
            name=INDEX_NAME,
            dimension=embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        existing_dimension = pinecone.describe_index(INDEX_NAME).dimension
        if existing_dimension != embedding_dimension:
            raise ValueError(
                f"Pinecone index {INDEX_NAME!r} has dimension {existing_dimension}, "
                f"but the embedding model produces dimension {embedding_dimension}."
            )

    # 3. Vector store for child chunks
    vectorstore = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=pinecone_api_key,
        namespace=NAMESPACE,
    )

    # 4. Parent document store
    docstore = InMemoryStore()

    # 5. Child chunk splitter
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    # 6. Parent document splitter
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=100,
    )

    # 7. Parent-child retriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 5},
    )

    # 8. Load the sample policy document and index it
    policy_text = POLICY_FILE.read_text(encoding="utf-8").strip()
    if not policy_text:
        raise ValueError(f"Policy document is empty: {POLICY_FILE}")

    documents = [
        Document(
            page_content=policy_text,
            metadata={"source": str(POLICY_FILE), "document_type": "sample_policy"},
        )
    ]
    parent_chunks = parent_splitter.split_documents(documents)
    parent_ids = [
        hashlib.sha256(f"{POLICY_FILE.resolve()}:{position}".encode("utf-8")).hexdigest()
        for position in range(len(parent_chunks))
    ]
    retriever.add_documents(documents, ids=parent_ids)

    # 9. Wait briefly for Pinecone's upsert to become searchable
    query = "What is the monthly interest rate?"
    results = []
    for attempt in range(1, RETRIEVAL_ATTEMPTS + 1):
        results = retriever.invoke(query)
        if results:
            break
        if attempt < RETRIEVAL_ATTEMPTS:
            time.sleep(RETRIEVAL_RETRY_DELAY_SECONDS)

    if not results:
        raise RuntimeError(
            f"No parent documents were retrieved after indexing "
            f"{POLICY_FILE.name} into Pinecone index {INDEX_NAME!r}. "
            "Check that the index contains vectors and that its API key and "
            "project match the credentials used by this script."
        )

    print(f"Tushar: Retrieved {len(results)} parent documents for the query.")
    for doc in results:
        print("tushar garg : " + doc.page_content)


if __name__ == "__main__":
    main()