from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

def create_embedding(text: str) -> list[float]:
    """Create an embedding for the given text using the SentenceTransformer model."""
    return embedding_model.encode(text, normalize_embeddings=True).tolist()

def create_embeddings(texts: list[str]) -> list[list[float]]:
    """Create embeddings for a list of texts using the SentenceTransformer model."""
    return embedding_model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True).tolist()
