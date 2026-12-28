from pathlib import Path
from ingestion.loader import load_data,load_single_resume
from ingestion.chunker import chunk_documents
from ingestion.metadata import build_candidate_id
from ingestion.embedder import embed_texts
from ingestion.vector_store import upsert_chunks
from ingestion.dedup import handle_deduplication
from observability.langfuse import observation


def ingest_resume(file_path: str) -> dict:
    """
      Steps:
    1. Load PDF → LlamaIndex Documents
    2. Chunk documents → TextNodes
    3. Extract email → candidate_id
    4. Embed chunks → dense vectors
    5. Upsert to Pinecone
    
    """

    with observation(
        "resume-ingestion",
        input={"file_type": Path(file_path).suffix.lower()},
    ) as trace:
        file_name = Path(file_path).name
        print(f"\nProcessing: {file_name}")
        documents = load_single_resume(file_path)
        nodes = chunk_documents(documents)

        full_text = " ".join([doc.text for doc in documents])
        candidate_id = build_candidate_id(full_text, file_name)

        print(f"  candidate_id: {candidate_id}")
        # Step 4 — Deduplication
        # was_existing = handle_deduplication(candidate_id)
        chunk_texts = [node.text for node in nodes]
        embeddings = embed_texts(chunk_texts)
        metadata_list = [node.metadata for node in nodes]

        upsert_chunks(
            candidate_id=candidate_id,
            chunks=chunk_texts,
            embeddings=embeddings,
            metadata_list=metadata_list,
        )
        result = {
            "candidate_id": candidate_id,
            "file_name": file_name,
            "chunks": len(nodes),
            "status": "success"
        }
        if trace:
            trace.update(output={"chunk_count": len(nodes), "status": "success"})
        print(f"  Result: {result}")

        return result

  # Result: {'candidate_id': 'andrew.green@email.com', 
  #          'file_name': 'Andrew_Green_Resume_27.pdf', 
  #          'chunks': 2, 'status': 'success'}