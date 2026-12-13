from langchain_ollama import ChatOllama

from config import settings

# Previous OpenAI chat implementation retained for reference:
# from langchain_openai import ChatOpenAI
# _llm = None
# _llm = ChatOpenAI(
#     model=settings.openai_llm_model,
#     api_key=settings.openai_api_key,
#     temperature=0,
#     streaming=True,
# )
# def get_llm() -> ChatOpenAI:
#     global _llm
#     if _llm is None:
#         _llm = ChatOpenAI(
#             model=settings.openai_llm_model,
#             api_key=settings.openai_api_key,
#             temperature=0,
#             streaming=True,
#         )
#     return _llm
_llm: ChatOllama | None = None


def get_llm() -> ChatOllama:
    """
    Return a cached local Ollama chat model.
    """
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
    return _llm