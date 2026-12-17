import os
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
API_URL = os.getenv("ASKLY_API_URL", "http://127.0.0.1:8001/api/v1/chat")
MAX_HISTORY_MESSAGES = 15


st.set_page_config(
    page_title="Askly | HR policy assistant",
    page_icon=":material/forum:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

    html, body, [class*="css"] {
        font-family: "DM Sans", "Avenir Next", sans-serif;
        letter-spacing: 0;
    }
    [data-testid="stAppViewContainer"] {
        background: #f5f7f4;
    }
    [data-testid="stSidebar"] {
        background: #eaf0ec;
        border-right: 1px solid #dce5de;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }
    .main .block-container {
        max-width: 1060px;
        padding-top: 2.1rem;
        padding-bottom: 7rem;
    }
    h1, h2, h3 {
        font-family: "DM Serif Display", Georgia, serif;
        letter-spacing: 0;
        color: #173c32;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 0.72rem;
        margin: 0.2rem 0 1.7rem;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 2.55rem;
        height: 2.55rem;
        border-radius: 9px;
        background: #174f3e;
        color: #f7f8f4;
        font-family: "DM Serif Display", Georgia, serif;
        font-size: 1.5rem;
    }
    .brand-name {
        color: #173c32;
        font-size: 1.25rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .brand-caption, .eyebrow, .sidebar-label {
        color: #63766b;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .sidebar-label {
        margin: 1.55rem 0 0.55rem;
    }
    .doc-row {
        color: #354d42;
        font-size: 0.84rem;
        padding: 0.3rem 0;
    }
    .main-heading {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1.5rem;
        margin-bottom: 1.4rem;
    }
    .main-heading h1 {
        margin: 0.25rem 0 0.15rem;
        font-size: 2.35rem;
        line-height: 1.1;
    }
    .main-subtitle {
        color: #617168;
        font-size: 0.95rem;
    }
    .preview-label {
        margin-top: 0.55rem;
        padding: 0.45rem 0.7rem;
        border-left: 3px solid #d28a3d;
        background: #fff3e4;
        color: #75491d;
        font-size: 0.76rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .welcome-title {
        max-width: 42rem;
        margin: 2.5rem auto 0.6rem;
        color: #173c32;
        font-family: "DM Serif Display", Georgia, serif;
        font-size: 2rem;
        text-align: center;
    }
    .welcome-copy {
        max-width: 37rem;
        margin: 0 auto 1.7rem;
        color: #617168;
        text-align: center;
    }
    [data-testid="stChatMessage"] {
        border: 0;
        padding: 0.65rem 0.2rem;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        line-height: 1.65;
    }
    [data-testid="stChatInput"] {
        border-color: #cbd8cf;
        background: #ffffff;
    }
    [data-testid="stExpander"] {
        border: 1px solid #dce5de;
        border-radius: 7px;
        background: #fbfcfa;
    }
    div.stButton > button {
        border-radius: 7px;
        border-color: #cbd8cf;
        color: #214f40;
    }
    div.stButton > button[kind="primary"] {
        border-color: #174f3e;
        background: #174f3e;
        color: #ffffff;
    }
    .fine-print {
        color: #718078;
        font-size: 0.76rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def submit_question(question: str) -> None:
    history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages[-MAX_HISTORY_MESSAGES:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    payload = {
        "conversation_id": st.session_state.conversation_id,
        "message": question,
        "history": history,
    }

    try:
        with st.spinner("Sending your question to Askly..."):
            response = httpx.post(API_URL, json=payload, timeout=30.0)
            response.raise_for_status()
        reply = response.json()
        assistant_message = {
            "role": "assistant",
            "content": reply["answer"],
            "status": reply["status"],
            "sources": reply.get("sources", []),
            "suggestions": reply.get("suggestions", []),
        }
        st.session_state.conversation_id = reply["conversation_id"]
    except httpx.HTTPStatusError as error:
        detail = error.response.json().get("detail", "The API returned an error.")
        assistant_message = {
            "role": "assistant",
            "content": f"The Askly API returned an error: {detail}",
            "sources": [],
            "suggestions": [],
        }
    except httpx.RequestError:
        assistant_message = {
            "role": "assistant",
            "content": (
                "I couldn't reach the Askly API. Check that the FastAPI server is "
                "running, then try again."
            ),
            "sources": [],
            "suggestions": [],
        }

    st.session_state.messages.append(assistant_message)


if not st.session_state.get("api_mode_initialized"):
    st.session_state.messages = []
    st.session_state.conversation_id = uuid4().hex
    st.session_state.api_mode_initialized = True

with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">A</div>
            <div>
                <div class="brand-name">Askly</div>
                <div class="brand-caption">People policy assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "New conversation",
        icon=":material/add_comment:",
        type="primary",
        width="stretch",
    ):
        st.session_state.messages = []
        st.session_state.conversation_id = uuid4().hex
        st.rerun()

    st.markdown('<div class="sidebar-label">Workspace</div>', unsafe_allow_html=True)
    st.markdown("**HR policies**")
    st.caption("Live policy assistant")

    st.markdown('<div class="sidebar-label">Documents</div>', unsafe_allow_html=True)
    document_paths = sorted(DOCS_DIR.glob("*.md")) if DOCS_DIR.exists() else []
    st.caption(f"{len(document_paths)} Markdown source files indexed")
    for document_path in document_paths:
        document_label = document_path.stem.replace("_", " ").title()
        st.markdown(f'<div class="doc-row">{document_label}</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown(
        '<div class="fine-print">FastAPI connected | LlamaIndex policy search</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="main-heading">
        <div>
            <div class="eyebrow">EMPLOYEE KNOWLEDGE</div>
            <h1>Askly</h1>
            <div class="main-subtitle">A clearer way to find your people policies.</div>
        </div>
        <div class="preview-label">FASTAPI + LLAMAINDEX</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown('<div class="welcome-title">What can I help you find?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="welcome-copy">Ask a question about workplace policies. Your message will be sent to the Askly API.</div>',
        unsafe_allow_html=True,
    )
    prompt_columns = st.columns(2)
    starter_questions = [
        "How do I apply for medical leave?",
        "What does the sick leave policy say?",
    ]
    for column, question in zip(prompt_columns, starter_questions):
        with column:
            if st.button(question, width="stretch"):
                submit_question(question)
                st.rerun()

for message in st.session_state.messages:
    avatar = ":material/auto_awesome:" if message["role"] == "assistant" else ":material/person:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(f"Source: {source['document']}"):
                if source.get("section"):
                    st.markdown(f"**Section:** {source['section']}")
                if source.get("page"):
                    st.markdown(f"**Page:** {source['page']}")
                if source.get("excerpt"):
                    st.caption(source["excerpt"])
        if message.get("status") == "insufficient_context":
            st.caption("No policy sources were returned for this response.")
        for suggestion in message.get("suggestions", []):
            st.info(f"A useful next step: {suggestion}", icon=":material/lightbulb:")

question = st.chat_input("Ask about leave, benefits, or workplace policies")
if question:
    submit_question(question)
    st.rerun()