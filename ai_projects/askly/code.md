# Askly Chat: Code Changes Guide

This document explains how the Streamlit chat UI connects to FastAPI and what remains before the RAG workflow is connected.

## Current UI Behavior

In `ui/app.py`, Streamlit displays the chat input. When a user presses Enter, Streamlit reruns the script and provides the submitted text. The `if question:` block calls `submit_question(question)`.

`submit_question()` now adds the user message to Streamlit session state, sends the new message and recent history to FastAPI, and adds the API response to the chat. The local sample-answer function has been removed. The API currently returns an explicit `insufficient_context` response because policy retrieval is not connected yet.

## Target Request Flow

1. The user submits a message in Streamlit.
2. The UI collects the new message, conversation ID, and recent conversation history.
3. The UI sends a JSON `POST` request to FastAPI at `/api/v1/chat`.
4. FastAPI validates the JSON as a `ChatRequest` using Pydantic.
5. The chat route calls the LlamaIndex QueryEngine, maps its answer and source nodes to `ChatResponse`, and returns them to Streamlit. Conversation history is accepted by the API, but standalone-query rewriting is still a later step.
6. FastAPI validates the returned object as a `ChatResponse` and sends it to Streamlit as JSON.
7. Streamlit displays the answer, source references, and optional suggestions.

Streamlit's Python process makes this HTTP request, so browser CORS configuration is not needed for this design. CORS would matter if JavaScript in the browser called the API directly.

## Pydantic API Models

The API request and response models define the contract between Streamlit and FastAPI. They validate data at the application boundary; they are separate from the Pydantic output parser used later to validate LLM output.

### `ChatMessage`

Represents one previous message in the conversation:

- `role`: `user` or `assistant`
- `content`: the message text

The UI should send recent conversation history so a follow-up such as "And what about sick leave?" can be understood in context. The first implementation can keep that history in Streamlit session state and send a bounded number of recent messages with each request. It does not need a database yet.

### `ChatRequest`

Represents the new message being sent to the API:

- `conversation_id`: identifies the current conversation
- `message`: the latest user message
- `history`: previous user and assistant messages, defaulting to an empty list

Example request:

```json
{
  "conversation_id": "chat-123",
  "message": "And what about sick leave?",
  "history": [
    {"role": "user", "content": "How do I apply for medical leave?"},
    {"role": "assistant", "content": "The policy says to request applicable medical leave and attach supporting documentation."}
  ]
}
```

### `SourceCitation`

Represents evidence shown with an answer:

- `document`: source filename
- `section`: section heading, when known
- `page`: page number, when known
- `excerpt`: short supporting text, when appropriate

### `ChatResponse`

Represents the validated response returned by the API:

- `conversation_id`: the conversation identifier
- `status`: `answered` or `insufficient_context`
- `answer`: the response text
- `sources`: a list of source citations; empty if there is no supporting evidence
- `suggestions`: optional, grounded next steps

For a question the documents do not answer, the API should use `insufficient_context` and explain the limitation instead of inventing a policy.

## API Router

`APIRouter` groups related endpoints; it does not send requests from the UI. FastAPI creates the application and registers the router. A chat route can be declared with a response model so FastAPI validates what it returns.

Proposed layout:

```text
api/
  main.py                 # Create FastAPI app and register routers
  routes/
    chat_router.py        # POST /chat endpoint using APIRouter
  schemas/
    chat.py               # ChatMessage, ChatRequest, SourceCitation, ChatResponse
  services/
    chat_service.py       # Chat workflow; temporary stub first, RAG later
```

The chat router would use a prefix such as `/chat`, and `main.py` would register it under `/api/v1`. Together these produce `POST /api/v1/chat`. A small `GET /health` endpoint can confirm that the API process is running; it does not verify Ollama or Pinecone connectivity.

The route should handle HTTP concerns: accept the validated request, call the chat service, and return a validated response. It should not contain the retrieval or prompt-building logic. That keeps the API easy to understand and lets the RAG workflow evolve separately.

## Streamlit Change

The UI/API connection is implemented inside `submit_question()`:

- Keep adding the submitted user message to the visible conversation.
- Build a JSON request from the message, the current conversation ID, and recent history.
- Send that request to `http://localhost:8000/api/v1/chat` using `httpx`.
- On success, use the response fields to render the answer, citations, and suggestions.
- On a network or API error, show a clear error state; do not silently fall back to a fake policy answer.

The source renderer currently expects local dictionaries with `title`, `section`, and `excerpt`. It will be adjusted to use the API's `document`, `section`, `page`, and `excerpt` fields. The initial preloaded demo exchange and `get_reply()` will be removed or disabled once the API is supplying answers, so users can distinguish demo content from real responses.

The UI keeps one stable `conversation_id` in Streamlit session state. The API returns the same ID, and the UI uses it on later turns. For now, the browser session owns history; server-side conversation storage is a later decision.

## Build and Review Order

The connection steps are implemented:

1. Pydantic chat schemas validate request and response data.
2. FastAPI registers the chat router and health endpoint; the chat route calls the LlamaIndex QueryEngine and returns answer plus citations.
3. Streamlit sends the request to FastAPI and renders its response, citations, and network/API errors. The live UI-to-API path has been exercised with the medical-leave and sick-leave questions.
4. Conversation-aware query rewriting and broader retrieval-quality evaluation remain later steps. RAGAs remains deferred as planned.

The future LLM output model/parser is an internal validation step: it checks the answer and evidence generated by the model. The `ChatResponse` remains the external API contract returned to the UI. They may share citation types where appropriate, but they serve different boundaries.

## Local Run Commands

Run these from the Askly project directory in separate terminals, after the API files have been created:

```bash
source .venv/bin/activate
uvicorn api.main:app --reload --port 8001
```

```bash
source .venv/bin/activate
streamlit run ui/app.py --server.port 8501
```

`httpx` is declared explicitly in `requirements.txt`. The UI defaults to the API at `http://127.0.0.1:8001/api/v1/chat`; set `ASKLY_API_URL` if you run FastAPI on another port.