from ingestion.pipeline import ingest_resume
# python scripts/test_ingestion.py resume/john_doe.pdf
# Load → Chunk → Email extract → Dedup → Embed → Upsert to Pinecone


if __name__ == "__main__":

    file_path =  "resume/Angela_Lewis_Resume_09.pdf"
    # Previous code counted the keys in the result dictionary, not the chunks:
    # nodes = ingest_resume(file_path)
    # print(f"Created {len(nodes)} chunk(s) from {file_path}")
    result = ingest_resume(file_path)
    print(f"Created {result['chunks']} chunk(s) from {file_path}")