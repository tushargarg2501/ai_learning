from typing import List

# Previous OpenAI query embedding implementation retained for reference:
# from openai import OpenAI
# from config import settings
# _client = None
# def _get_client() -> OpenAI:
#     global _client
#     if _client is None:
#         _client = OpenAI(api_key=settings.openai_api_key)
#     return _client
# def embed_query(text: str) -> List[float]:
#     client = _get_client()
#     response = client.embeddings.create(
#         model=settings.openai_embedding_model,
#         input=text,
#     )
#     return response.data[0].embedding

from ingestion.embedder import embed_single


def embed_query(text: str) -> List[float]:
    """
    Embed a JD or search query in the same Ollama vector space as resumes.
    """
    return embed_single(text)