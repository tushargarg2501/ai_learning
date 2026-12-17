import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status

from api.schemas.chat import ChatRequest, ChatResponse, SourceCitation
from retreival.query_engine import query_policies


router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
def create_chat_response(request: ChatRequest) -> ChatResponse:
    """Run the policy QueryEngine and return its answer and evidence to the UI."""
    try:
        result = query_policies(request.message)
    except Exception as error:
        logger.exception("Askly policy query failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Policy search could not complete. Check that Ollama, Pinecone, "
                "and the local BM25 index are available."
            ),
        ) from error

    answer = (result.response or "").strip()
    sources: list[SourceCitation] = []
    seen_sources: set[tuple[str, str | None, str | None]] = set()
    for source_node in result.source_nodes:
        node = source_node.node
        metadata = node.metadata
        document = str(metadata.get("file_name") or metadata.get("source_path") or "unknown")
        section = metadata.get("section_path")
        excerpt = " ".join(node.text.split())
        source_key = (document, section, excerpt)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        sources.append(
            SourceCitation(
                document=document,
                section=section,
                excerpt=excerpt,
            )
        )

    if not answer:
        answer = "The retrieved policy passages did not produce an answer."

    return ChatResponse(
        conversation_id=request.conversation_id or uuid4().hex,
        status="answered" if sources else "insufficient_context",
        answer=answer,
        sources=sources,
    )