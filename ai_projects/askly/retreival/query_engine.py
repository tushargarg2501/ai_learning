import argparse
from functools import lru_cache

from llama_index.core import VectorStoreIndex
from llama_index.core.base.response.schema import Response
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from ingestion.pipeline import BM25_INDEX_DIR, PINECONE_NAMESPACE


DENSE_TOP_K = 20
FUSED_TOP_K = 20
RERANKED_TOP_K = 3
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

ANSWER_PROMPT = PromptTemplate(
    """You are Askly, an assistant for company policy questions.
Answer the user's question with one concise, consistent response using only the supplied policy context.
Treat medical leave, sick leave, and family leave as separate categories. Do not use one category's rules to answer another.
If the context directly answers the question, answer it and do not later claim that the same question is unanswered.
If the context gives an example, identify its scope and do not generalize it into a broader rule.
If a specific process detail is absent, state only that detail is not specified.
Preserve every stated alternative, condition, and action; do not reduce "A or B" to only A.
Do not invent application steps, eligibility rules, required documents, deadlines, or source labels. The application displays retrieved source citations separately.

Policy context:
{context_str}

Question:
{query_str}

Answer:"""
)


@lru_cache(maxsize=1)
def get_query_engine() -> RetrieverQueryEngine:
    """Build and cache the Pinecone + BM25 + RRF + reranker QueryEngine."""
    from config import settings

    if not BM25_INDEX_DIR.is_dir():
        raise FileNotFoundError(
            f"BM25 index was not found at {BM25_INDEX_DIR}. "
            "Review the ingestion preview, then run ingestion with --write first."
        )

    pinecone_client = Pinecone(api_key=settings.pinecone_api_key)
    index_names = pinecone_client.list_indexes().names()
    if settings.pinecone_index_name not in index_names:
        raise RuntimeError(
            f"Pinecone index '{settings.pinecone_index_name}' was not found. "
            "Create/index it with the ingestion command before querying."
        )

    index_description = pinecone_client.describe_index(settings.pinecone_index_name)
    if index_description.dimension != settings.ollama_embedding_dimensions:
        raise ValueError(
            f"Pinecone index dimension is {index_description.dimension}; "
            f"the configured Ollama embedding dimension is "
            f"{settings.ollama_embedding_dimensions}."
        )
    if index_description.metric != "cosine":
        raise ValueError(
            f"Pinecone index metric is '{index_description.metric}'; Askly expects cosine."
        )

    embedding_model = OllamaEmbedding(
        model_name=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )
    vector_store = PineconeVectorStore(
        pinecone_index=pinecone_client.Index(settings.pinecone_index_name),
        namespace=PINECONE_NAMESPACE,
    )
    vector_index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model,
    )
    vector_retriever = vector_index.as_retriever(similarity_top_k=DENSE_TOP_K)
    bm25_retriever = BM25Retriever.from_persist_dir(str(BM25_INDEX_DIR))
    llm = Ollama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
    )

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        llm=llm,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=FUSED_TOP_K,
        num_queries=1,
        use_async=False,
    )
    reranker = SentenceTransformerRerank(
        model=CROSS_ENCODER_MODEL,
        top_n=RERANKED_TOP_K,
        device="cpu",
    )

    return RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        llm=llm,
        node_postprocessors=[reranker],
        response_mode="simple_summarize",
        text_qa_template=ANSWER_PROMPT,
    )


def query_policies(query: str) -> Response:
    """Retrieve and synthesize an answer for a standalone policy question."""
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("The policy query cannot be blank.")
    return get_query_engine().query(normalized_query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question of the Askly policy index.")
    parser.add_argument("query", help="A standalone question about company policies.")
    args = parser.parse_args()

    response = query_policies(args.query)
    print(response.response or "No answer was synthesized.")
    for source_node in response.source_nodes:
        metadata = source_node.node.metadata
        print(
            f"\nSource: {metadata.get('file_name', 'unknown')}"
            f" | Section: {metadata.get('section_path', 'unknown')}"
        )
        print(" ".join(source_node.node.text.split())[:400])


if __name__ == "__main__":
    main()