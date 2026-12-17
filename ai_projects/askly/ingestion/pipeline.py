import argparse
import hashlib
import json
import os
import re
import shutil
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode, Document, NodeRelationship, TextNode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEX_CACHE_DIR = DATA_DIR / "index_cache"
BM25_INDEX_DIR = INDEX_CACHE_DIR / "bm25"
MANIFEST_PATH = INDEX_CACHE_DIR / "pinecone_manifest.json"
PINECONE_NAMESPACE = "askly-policies-dev"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 80
EXAMPLE_CHUNK_SIZE = 48
EMBEDDING_PROBE_TEXT = "Askly policy indexing dimension check."


def _log(message: str) -> None:
    print(f"[Askly ingestion] {message}", flush=True)


def load_policy_documents() -> list[Document]:
    """Load Markdown policies while keeping only safe, relative source metadata."""
    if not DOCS_DIR.is_dir():
        raise FileNotFoundError(f"Policy document folder was not found: {DOCS_DIR}")

    _log(f"Loading Markdown policy documents from {DOCS_DIR.relative_to(PROJECT_ROOT)}")
    documents = SimpleDirectoryReader(
        input_dir=str(DOCS_DIR),
        required_exts=[".md"],
        recursive=True,
    ).load_data()
    if not documents:
        raise ValueError(f"No Markdown policy documents found in {DOCS_DIR}")

    for document in documents:
        raw_path = document.metadata.get("file_path")
        if not raw_path:
            raise ValueError("A loaded document is missing its source file path.")

        source_path = Path(raw_path).resolve()
        relative_path = source_path.relative_to(DATA_DIR.resolve()).as_posix()
        document.id_ = _stable_id(relative_path)
        document.metadata = {
            "file_name": source_path.name,
            "source_path": relative_path,
        }

    _log(f"Loaded {len(documents)} policy documents")
    return documents


def create_policy_nodes(
    documents: Sequence[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[BaseNode]:
    """Split Markdown by heading, then sentence-aware size with overlap."""
    _log(f"Parsing {len(documents)} documents into Markdown sections")
    markdown_sections = MarkdownNodeParser().get_nodes_from_documents(list(documents))
    _log(f"Parsed {len(markdown_sections)} sections; splitting paragraphs into chunks")
    sentence_splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    nodes: list[BaseNode] = []

    for section in markdown_sections:
        section_path = _section_path(section)
        source_relationship = section.relationships.get(NodeRelationship.SOURCE)
        for paragraph in re.split(r"\n\s*\n", section.text):
            paragraph = paragraph.strip()
            if not paragraph or not _has_body_text(paragraph):
                continue

            paragraph_path = _paragraph_section_path(section_path, paragraph)
            if paragraph_path.endswith(" > Examples"):
                paragraph_chunks = SentenceSplitter(
                    chunk_size=EXAMPLE_CHUNK_SIZE,
                    chunk_overlap=0,
                ).split_text(paragraph)
            else:
                paragraph_chunks = sentence_splitter.split_text(paragraph)

            for chunk in paragraph_chunks:
                nodes.append(
                    TextNode(
                        text=chunk,
                        metadata={
                            "file_name": section.metadata["file_name"],
                            "source_path": section.metadata["source_path"],
                            "section_path": paragraph_path,
                        },
                        relationships=(
                            {NodeRelationship.SOURCE: source_relationship}
                            if source_relationship
                            else {}
                        ),
                    )
                )

    chunk_counts: defaultdict[str, int] = defaultdict(int)

    for node in nodes:
        source_path = str(node.metadata["source_path"])
        section_path = str(node.metadata.get("section_path") or _section_path(node))
        chunk_index = chunk_counts[source_path]
        chunk_counts[source_path] += 1

        node.metadata = {
            "file_name": node.metadata["file_name"],
            "source_path": source_path,
            "section_path": section_path,
            "chunk_index": chunk_index,
        }
        node.excluded_embed_metadata_keys = ["chunk_index"]
        node.excluded_llm_metadata_keys = ["chunk_index"]
        node.id_ = _stable_id(
            f"{source_path}\0{section_path}\0{chunk_index}\0{node.text}"
        )

    _log(f"Created {len(nodes)} chunks from {len(chunk_counts)} documents")
    return nodes


def preview_policy_nodes(nodes: Sequence[BaseNode], limit_per_file: int = 2) -> None:
    """Print representative chunks and their citation metadata without remote writes."""
    counts: defaultdict[str, int] = defaultdict(int)
    for node in nodes:
        counts[str(node.metadata["source_path"])] += 1

    print(f"Prepared {len(nodes)} chunks from {len(counts)} documents.")
    for source_path, count in sorted(counts.items()):
        print(f"- {source_path}: {count} chunks")

    shown: defaultdict[str, int] = defaultdict(int)
    for node in nodes:
        source_path = str(node.metadata["source_path"])
        if shown[source_path] >= limit_per_file:
            continue
        shown[source_path] += 1
        excerpt = " ".join(node.text.split())[:360]
        print(
            f"\n[{source_path} | {node.metadata['section_path']} "
            f"| chunk {node.metadata['chunk_index']}]\n{excerpt}"
        )


def _section_path(node: BaseNode) -> str:
    parent_path = str(node.metadata.get("header_path", ""))
    sections = [part.strip() for part in parent_path.strip("/").split("/") if part.strip()]
    heading_match = re.search(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", node.text)
    if heading_match:
        heading = heading_match.group(1).strip()
        if not sections or sections[-1] != heading:
            sections.append(heading)
    if not sections:
        sections.append(Path(str(node.metadata["file_name"])).stem.replace("_", " "))
    return " > ".join(sections)


def _paragraph_section_path(section_path: str, paragraph: str) -> str:
    label_match = re.match(r"^([A-Z][A-Za-z0-9 &/()'’\-]{1,48}):\s", paragraph)
    if not label_match:
        return section_path
    return f"{section_path} > {label_match.group(1).strip()}"


def _has_body_text(text: str) -> bool:
    heading_pattern = re.compile(r"\s{0,3}#{1,6}\s+.+?\s*#*\s*")
    return any(
        line.strip() and not heading_pattern.fullmatch(line)
        for line in text.splitlines()
    )


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _save_manifest(manifest: dict[str, list[str]]) -> None:
    INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = MANIFEST_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary_path, MANIFEST_PATH)


def _pinecone_vector_id(node: BaseNode) -> str:
    return f"{node.ref_doc_id}#{node.node_id}"


def _list_namespace_vector_ids(pinecone_index) -> set[str]:
    vector_ids: set[str] = set()
    page_number = 0
    for page in pinecone_index.list(namespace=PINECONE_NAMESPACE, limit=100):
        page_number += 1
        vector_ids.update(
            entry if isinstance(entry, str) else entry.id
            for entry in page
        )
        _log(f"Read Pinecone vector page {page_number} ({len(vector_ids)} IDs so far)")
    _log(f"Found {len(vector_ids)} existing vectors in namespace '{PINECONE_NAMESPACE}'")
    return vector_ids


def _save_bm25_index(nodes: Sequence[BaseNode]) -> None:
    from llama_index.retrievers.bm25 import BM25Retriever

    _log(f"Building local BM25 index from {len(nodes)} chunks")
    INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    staging_dir = INDEX_CACHE_DIR / f".bm25-{uuid.uuid4().hex}"
    backup_dir = INDEX_CACHE_DIR / f".bm25-backup-{uuid.uuid4().hex}"
    retriever = BM25Retriever.from_defaults(nodes=list(nodes), similarity_top_k=20)
    retriever.persist(str(staging_dir))

    if BM25_INDEX_DIR.exists():
        BM25_INDEX_DIR.rename(backup_dir)
    staging_dir.rename(BM25_INDEX_DIR)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    _log(f"Saved BM25 index to {BM25_INDEX_DIR.relative_to(PROJECT_ROOT)}")


def _get_pinecone_index(create_index: bool):
    from config import settings
    from pinecone import Pinecone, ServerlessSpec

    client = Pinecone(api_key=settings.pinecone_api_key)
    index_name = settings.pinecone_index_name
    _log(f"Checking Pinecone index '{index_name}'")
    index_names = client.list_indexes().names()

    if index_name not in index_names:
        if not create_index:
            raise RuntimeError(
                f"Pinecone index '{index_name}' does not exist. "
                "Preview first, then pass --write --create-index to create it."
            )
        client.create_index(
            name=index_name,
            dimension=settings.ollama_embedding_dimensions,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
            timeout=60,
        )
        _log(f"Created Pinecone index '{index_name}'")

    description = client.describe_index(index_name)
    if description.dimension != settings.ollama_embedding_dimensions:
        raise ValueError(
            f"Pinecone index '{index_name}' has dimension {description.dimension}; "
            f"Askly is configured for {settings.ollama_embedding_dimensions}."
        )
    if description.metric != "cosine":
        raise ValueError(
            f"Pinecone index '{index_name}' uses '{description.metric}', but Askly "
            "expects cosine similarity."
        )
    _log(
        f"Pinecone index ready: dimension={description.dimension}, "
        f"metric={description.metric}, namespace='{PINECONE_NAMESPACE}'"
    )
    return client.Index(index_name)


def write_policy_index(nodes: Sequence[BaseNode], create_index: bool = False) -> None:
    """Embed and upsert chunks, remove stale Askly chunk IDs, and persist BM25."""
    from config import settings
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.vector_stores.pinecone import PineconeVectorStore

    _log(f"Checking Ollama embedding model '{settings.ollama_embedding_model}'")
    embedding_model = OllamaEmbedding(
        model_name=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )
    actual_dimension = len(embedding_model.get_text_embedding(EMBEDDING_PROBE_TEXT))
    if actual_dimension != settings.ollama_embedding_dimensions:
        raise ValueError(
            f"Ollama returned {actual_dimension}-dimensional embeddings; "
            f"Askly is configured for {settings.ollama_embedding_dimensions}."
        )
    _log(f"Ollama embedding check passed ({actual_dimension} dimensions)")

    pinecone_index = _get_pinecone_index(create_index=create_index)
    vector_store = PineconeVectorStore(
        pinecone_index=pinecone_index,
        namespace=PINECONE_NAMESPACE,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    previous_vector_ids = _list_namespace_vector_ids(pinecone_index)
    new_manifest: defaultdict[str, list[str]] = defaultdict(list)
    for node in nodes:
        new_manifest[str(node.metadata["source_path"])].append(
            _pinecone_vector_id(node)
        )
    current_vector_ids = {
        vector_id
        for vector_ids in new_manifest.values()
        for vector_id in vector_ids
    }

    _log(f"Upserting {len(nodes)} chunks into '{settings.pinecone_index_name}'")
    VectorStoreIndex(
        nodes=list(nodes),
        storage_context=storage_context,
        embed_model=embedding_model,
        show_progress=True,
    )
    _log("Pinecone upsert completed")

    stale_ids = sorted(previous_vector_ids - current_vector_ids)
    _log(f"Removing {len(stale_ids)} stale vectors")
    for start in range(0, len(stale_ids), 1000):
        pinecone_index.delete(
            ids=stale_ids[start : start + 1000],
            namespace=PINECONE_NAMESPACE,
        )

    _save_bm25_index(nodes)
    _log("Saving the source-to-vector manifest")
    _save_manifest(dict(new_manifest))
    print(
        f"Indexed {len(nodes)} chunks into '{settings.pinecone_index_name}' "
        f"namespace '{PINECONE_NAMESPACE}'. Removed {len(stale_ids)} stale vectors."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview or index Askly policy documents.")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Upsert prepared chunks into Pinecone and save the local BM25 index.",
    )
    parser.add_argument(
        "--create-index",
        action="store_true",
        help="Create the configured Pinecone index if it does not exist; requires --write.",
    )
    parser.add_argument(
        "--preview-per-file",
        type=int,
        default=2,
        help="How many chunks per source file to print (default: 2).",
    )
    args = parser.parse_args()
    if args.create_index and not args.write:
        parser.error("--create-index can only be used together with --write")

    _log("Starting one-time ingestion run" if args.write else "Starting preview-only run")
    documents = load_policy_documents()
    nodes = create_policy_nodes(documents)
    preview_policy_nodes(nodes, limit_per_file=args.preview_per_file)

    if args.write:
        write_policy_index(nodes, create_index=args.create_index)
    else:
        print("Preview only: nothing was written to Pinecone or the local index cache.")


if __name__ == "__main__":
    main()