import os
from pathlib import Path
from dotenv import load_dotenv

# Find the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# PDF location
PDF_PATH = BASE_DIR / "documents" / "SBI_Credit_Card_Policy_Chunking_Test.pdf"

# Local chunk storage
DATA_DIR = BASE_DIR / "data"

DATA_FILE = DATA_DIR / "chunks.jsonl"

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# Pinecone namespace
PINECONE_NAMESPACE = "sbi-policies"

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "banking-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

#
#EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text")
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.2:3b")

VECTOR_SIZE = 768

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

TOP_K = 10
FINAL_TOP_K = 3
