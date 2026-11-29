"""
Streamlit UI for the General-Purpose Conditional Agentic RAG Assistant.

Expected project structure:
    project/
    ├── agentic_rag.py       # Your existing backend code (uploaded script)
    ├── streamlit_app.py     # This file
    ├── .env                 # GROQ_API_KEY=...
    └── requirements.txt

Run:
    streamlit run streamlit_app.py
"""

import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

# Import and reuse your existing RAG backend.
# Save your uploaded Python backend file as agentic_rag.py.
from frontend import agentic_rag as rag


# ------------------------------------------------------------
# Page configuration and styling
# ------------------------------------------------------------

st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }
        .stApp {
            background:
                radial-gradient(circle at 85% 0%, rgba(99,102,241,.10), transparent 28%),
                #0e1117;
        }
        [data-testid="stSidebar"] {
            background: #11151e;
            border-right: 1px solid rgba(148,163,184,.13);
        }
        .hero {
            padding: 1.35rem 1.5rem;
            border: 1px solid rgba(148,163,184,.18);
            border-radius: 18px;
            background: linear-gradient(120deg, rgba(99,102,241,.16), rgba(14,17,23,.72));
            margin-bottom: 1.25rem;
        }
        .hero-kicker {
            color: #a5b4fc;
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .13em;
            text-transform: uppercase;
        }
        .hero h1 {
            font-size: clamp(1.8rem, 4vw, 2.5rem);
            line-height: 1.15;
            margin: .35rem 0 .45rem 0;
            color: #f8fafc;
        }
        .hero p {
            color: #aab4c5;
            margin: 0;
            font-size: .98rem;
        }
        .info-card {
            border: 1px solid rgba(148,163,184,.16);
            border-radius: 14px;
            padding: 13px 15px;
            background: rgba(30,41,59,.38);
            min-height: 88px;
        }
        .info-label {
            color: #94a3b8;
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .08em;
        }
        .info-value {
            color: #f1f5f9;
            font-weight: 650;
            font-size: 1rem;
            margin-top: 6px;
        }
        .sidebar-note {
            color: #94a3b8;
            font-size: .82rem;
            line-height: 1.5;
        }
        div[data-testid="stChatMessage"] {
            border: 1px solid rgba(148,163,184,.10);
            border-radius: 14px;
            padding: .75rem 1rem;
            background: rgba(30,41,59,.22);
        }
        .stButton button {
            border-radius: 10px;
            font-weight: 600;
        }
        [data-testid="stFileUploader"] {
            border: 1px dashed rgba(129,140,248,.45);
            border-radius: 12px;
            padding: .4rem;
            background: rgba(99,102,241,.045);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------

def init_state():
    defaults = {
        "session_id": str(uuid.uuid4()),
        "thread_id": str(uuid.uuid4()),
        "messages": [],
        "graph": None,
        "vectorstore": None,
        "uploaded_names": [],
        "document_count": 0,
        "chunk_count": 0,
        "index_ready": False,
        "processing_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()
load_dotenv()


# ------------------------------------------------------------
# Backend helpers
# ------------------------------------------------------------

def build_empty_document_tool():
    """Allows general chat even when the user has not uploaded PDFs."""

    @tool("search_uploaded_documents")
    def search_uploaded_documents(query: str) -> str:
        """Search the user's uploaded PDF documents for document-specific information."""
        return (
            "No PDF documents have been uploaded and indexed in this chat. "
            "Do not invent document content. Ask the user to upload a PDF "
            "if the question requires information from their documents."
        )

    return search_uploaded_documents


def build_session_graph():
    if st.session_state.vectorstore is not None:
        document_tool = rag.build_rag_tool(st.session_state.vectorstore)
    else:
        document_tool = build_empty_document_tool()

    return rag.build_graph(document_tool)


def process_uploaded_pdfs(uploaded_files):
    """Save uploaded PDFs, create embeddings and build a session-specific FAISS index."""
    if not uploaded_files:
        raise ValueError("Upload at least one PDF before indexing.")

    upload_dir = Path(".streamlit_uploads") / st.session_state.session_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Remove previous files for this session so the new upload set is authoritative.
    for old_file in upload_dir.glob("*.pdf"):
        old_file.unlink()

    saved_paths = []
    for uploaded_file in uploaded_files:
        if not uploaded_file.name.lower().endswith(".pdf"):
            continue

        safe_name = Path(uploaded_file.name).name
        destination = upload_dir / safe_name
        destination.write_bytes(uploaded_file.getvalue())
        saved_paths.append(destination)

    if not saved_paths:
        raise ValueError("No valid PDF files were selected.")

    pages = []
    for pdf_path in saved_paths:
        pages.extend(rag.load_pdfs(str(pdf_path)))

    cleaned_pages = rag.clean_documents(pages)
    chunks = rag.split_documents(cleaned_pages)

    if not chunks:
        raise ValueError("No readable text chunks were created from the PDFs.")

    embeddings = HuggingFaceEmbeddings(
        model_name=rag.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    st.session_state.vectorstore = vectorstore
    st.session_state.graph = None
    st.session_state.uploaded_names = [p.name for p in saved_paths]
    st.session_state.document_count = len(saved_paths)
    st.session_state.chunk_count = len(chunks)
    st.session_state.index_ready = True
    st.session_state.processing_error = None

    # A new document set starts a fresh conversation to avoid mixing old PDF context.
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def get_graph():
    if st.session_state.graph is None:
        st.session_state.graph = build_session_graph()
    return st.session_state.graph


def clear_conversation():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("## ✦ Agentic RAG")
    st.caption("General AI + your uploaded PDFs")
    st.divider()

    st.markdown("### Your documents")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one PDF or multiple PDFs.",
    )

    if st.button("Process documents", type="primary", use_container_width=True):
        try:
            with st.spinner("Reading PDFs, creating chunks and building FAISS index..."):
                process_uploaded_pdfs(uploaded_files)
            st.success(
                f"Indexed {st.session_state.document_count} PDF(s) "
                f"into {st.session_state.chunk_count} chunks."
            )
        except Exception as exc:
            st.session_state.processing_error = f"{type(exc).__name__}: {exc}"

    if st.session_state.processing_error:
        st.error(st.session_state.processing_error)

    if st.session_state.index_ready:
        st.success("PDF knowledge base is ready")
        st.markdown("**Indexed files**")
        for name in st.session_state.uploaded_names:
            st.markdown(f"- `{name}`")
        st.caption(
            f"{st.session_state.document_count} document(s) · "
            f"{st.session_state.chunk_count} chunks"
        )
    else:
        st.info("No PDFs indexed. You can still ask general questions.")

    st.divider()

    st.markdown("### Web Search")

    allow_web_search = st.toggle(
        "Allow Wikipedia search",
        value=False,
        help=(
            "When enabled, the assistant can search Wikipedia "
            "for general knowledge questions."
        )
    )

    if allow_web_search:
        st.success("Wikipedia search enabled")
    else:
        st.info("Using general LLM knowledge")    

    st.divider()
    st.markdown("### Chat controls")
    if st.button("＋ New conversation", use_container_width=True):
        clear_conversation()
        st.rerun()

    st.markdown(
        """
        <div class="sidebar-note">
        <b>How it works</b><br>
        • General questions are answered by the LLM.<br>
        • PDF-related questions use document retrieval.<br>
        • PDF answers must be supported by retrieved content.<br>
        • Missing PDF information should be reported, not guessed.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### Configuration")
    st.caption(f"LLM: `{rag.GEMINI_MODEL}`")
    st.caption(f"Embeddings: `{rag.EMBEDDING_MODEL}`")
    st.caption(f"Retriever top-k: `{rag.TOP_K}`")


# ------------------------------------------------------------
# Main page
# ------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Your intelligent knowledge assistant</div>
        <h1>Ask anything. Explore your documents.</h1>
        <p>
            Chat about general topics or ask questions grounded in your PDFs.
            Document-based answers should only use evidence found in your files.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        f"""<div class="info-card">
        <div class="info-label">Chat mode</div>
        <div class="info-value">{"PDF + General AI" if st.session_state.index_ready else "General AI"}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""<div class="info-card">
        <div class="info-label">PDF documents</div>
        <div class="info-value">{st.session_state.document_count}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""<div class="info-card">
        <div class="info-label">Knowledge chunks</div>
        <div class="info-value">{st.session_state.chunk_count}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("")


# Welcome / suggested questions
if not st.session_state.messages:
    st.markdown("#### Start a conversation")
    st.caption("Try one of these examples, or type your own question below.")
    suggestions = [
        "What is artificial intelligence?",
        "Summarize the uploaded PDF.",
        "What are the main requirements mentioned in my document?",
    ]
    suggestion_cols = st.columns(3)
    for index, suggestion in enumerate(suggestions):
        with suggestion_cols[index]:
            if st.button(suggestion, use_container_width=True, key=f"suggestion_{index}"):
                st.session_state.pending_prompt = suggestion
                st.rerun()


# Render existing conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input and processing
prompt = st.chat_input("Ask a question...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        try:
            with st.spinner("Thinking..."):
                graph = get_graph()
                result = graph.invoke(
                    {
                        "messages": [
                        HumanMessage(content=prompt)
                    ]
                },
                {
                    "configurable": {
                "thread_id": st.session_state.thread_id,
                "allow_web_search": allow_web_search
                }
            },
            )
                answer = result["messages"][-1].content

            if isinstance(answer, list):
                # Some chat models return multimodal/text content blocks.
                answer = "\n".join(
                    str(part.get("text", part))
                    if isinstance(part, dict)
                    else str(part)
                    for part in answer
                )

            if not answer:
                answer = "I couldn't generate a response. Please try asking again."

            response_placeholder.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as exc:

            if (
                "429" in str(exc)
                or "RateLimit" in type(exc).__name__
            ):

                error_message = """
        ⚠️ **API Rate Limit Reached**

        Your Gemeni model has reached its token usage limit.

        Please wait until the limit resets or select another model.
        """

            else:

                error_message = f"""
        ❌ **Something went wrong**

        Error: `{type(exc).__name__}: {exc}`

        Please check your API configuration and backend.
        """

            response_placeholder.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message
                }
            )

st.markdown(
    """
    <div style="text-align:center;color:#64748b;font-size:.76rem;padding:1.5rem 0 .5rem 0;">
        Conditional Agentic RAG · LangGraph · FAISS · Hugging Face Embeddings · Groq
    </div>
    """,
    unsafe_allow_html=True,
)
