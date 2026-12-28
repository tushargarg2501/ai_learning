
import os
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone
import json

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index = pc.Index("sbi-credit-policies")

# Read one existing chunk ID from your JSONL file
jsonl_file = BASE_DIR / "data" / "child_chunks.jsonl"

with open(jsonl_file, "r", encoding="utf-8") as f:
    first_record = json.loads(next(line for line in f if line.strip()))

chunk_id = (
    first_record.get("chunk_id")
    or first_record.get("id")
)

print("Chunk ID:", chunk_id)

result = index.fetch(
    ids=[str(chunk_id)],
    namespace="sbi-policies"
)

for vector_id, vector in result.vectors.items():
    print("\nVector ID:", vector_id)
    print("Metadata keys:", list(vector.metadata.keys()))
    print("Metadata values:")

    for key, value in vector.metadata.items():
        print(f"{key}: {str(value)[:300]}")
