from typing import List

from langchain_ollama import OllamaEmbeddings
from config import settings

# Previous OpenAI implementation retained for reference:
# from openai import OpenAI
# _client = None
# def _get_client() -> OpenAI:
#     global _client
#     if _client is None:
#         _client = OpenAI(api_key=settings.openai_api_key)
#     return _client
# def embed_texts(texts: List[str]) -> List[List[float]]:
#     client = _get_client()
#     all_embeddings = []
#     batch_size = 100
#     for i in range(0, len(texts), batch_size):
#         batch = texts[i: i + batch_size]
#         response = client.embeddings.create(
#             model=settings.openai_embedding_model,
#             input=batch,
#         )
#         all_embeddings.extend(item.embedding for item in response.data)
#     return all_embeddings

_embedder: OllamaEmbeddings | None = None


def _get_embedder() -> OllamaEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
        )
    return _embedder


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate dense embeddings with the locally running Ollama model.
    """
    if not texts:
        return []

    embedder = _get_embedder()
    all_embeddings: List[List[float]] = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        all_embeddings.extend(embedder.embed_documents(batch))

    for vector in all_embeddings:
        if len(vector) != settings.ollama_embedding_dimensions:
            raise ValueError(
                f"Ollama embedding model {settings.ollama_embedding_model!r} "
                f"returned {len(vector)} dimensions; expected "
                f"{settings.ollama_embedding_dimensions}."
            )
    return all_embeddings


def embed_single(text: str) -> List[float]:
    """
    Embed a single text using the same model used for resume ingestion.
    """
    return embed_texts([text])[0]