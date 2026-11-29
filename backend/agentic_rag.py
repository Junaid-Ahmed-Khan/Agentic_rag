"""
Megabot - Agentic RAG FastAPI Backend
=====================================

Run:
    uvicorn main:app --reload --port 8000

Endpoint:
    POST /askMegabot
    {
        "question": "What does the document say about X?",
        "thread_id": "optional-existing-thread-id",
        "allow_web_search": false
    }
"""
import math
import os
import re
import threading
import uuid
import warnings
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import requests

warnings.filterwarnings("ignore", message=".*langchain-community.*")

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from pypdf import PdfReader

from auth import get_current_user, router as auth_router
from database import (
    delete_chat,
    get_chat_messages,
    get_chat_owner,
    init_db,
    list_chats,
    save_exchange,
)
from memory import to_langchain_messages, trim_history

# Chat ids come from the browser, so only allow safe characters.
CHAT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 8

PDF_PATH = os.getenv("PDF_PATH", "docs")
INDEX_DIR = os.getenv("INDEX_DIR", "faiss_index")
REBUILD_INDEX = os.getenv("REBUILD_INDEX", "false").lower() == "true"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.20"))

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# How many of the most recent messages are sent to Gemini on each turn.
# (Everything is still stored; this only limits what the model sees.)
MAX_CONTEXT_MESSAGES = max(4, int(os.getenv("MAX_CONTEXT_MESSAGES", "20")))


# ============================================================
# 2. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a friendly and intelligent Conditional Agentic RAG assistant named Megabot.

You have access to two tools:

1. search_uploaded_documents
   Searches all PDF documents uploaded by the user.

2. search_wikipedia
   Searches Wikipedia for factual information.

Your job is to answer questions using the appropriate knowledge source.

IMPORTANT ROUTING RULES:

1. DOCUMENT-RELATED QUESTIONS

- If the question specifically concerns uploaded PDFs, use
  search_uploaded_documents.
- The user does not need to mention the PDF filename.
- Do not use Wikipedia or general knowledge to replace missing
  information from a PDF.
- Answer only using retrieved PDF evidence.

2. GENERAL QUESTIONS WHEN WEB SEARCH IS ENABLED

- Use search_wikipedia to retrieve relevant articles.
- Generate an answer based on the retrieved information.
- Include Wikipedia article links when available.
- If Wikipedia does not provide sufficient information, consider
  your general knowledge.
- If neither source provides a reliable answer, search the
  uploaded PDFs as a fallback.

3. GENERAL QUESTIONS WHEN WEB SEARCH IS DISABLED

- Answer using your general knowledge.
- Do not call search_wikipedia.
- If you cannot provide a reliable answer, search the uploaded
  PDFs as a fallback.

4. PDF FALLBACK

- Search uploaded documents when general knowledge and
  permitted Wikipedia search do not provide a reliable answer.
- Review all retrieved passages.
- Never invent information from uploaded documents.
- Cite the filename and page number when available.
- If the documents do not contain sufficient evidence, say:

  "Sorry, I don't have enough information to answer this question.
   Could you upload a related document so I can help you?"

5. STRICT ACCURACY

- Never fabricate facts, citations, article links, or document content.
- Never claim that a source supports information it does not contain.
- Clearly distinguish Wikipedia information, general knowledge,
  and uploaded-document information.

RESPONSE STYLE:

- Explain clearly and simply.
- Use examples when helpful.
- Respond in the user's requested language.
"""


# ============================================================
# 3. PDF LOADING
# ============================================================

def load_pdfs(path: str):
    """Load one PDF or every PDF inside a folder."""
    p = Path(path)

    if p.is_dir():
        pdf_files = sorted(p.rglob("*.pdf"))
    elif p.is_file() and p.suffix.lower() == ".pdf":
        pdf_files = [p]
    else:
        raise FileNotFoundError(f"'{path}' is not a PDF file or folder.")

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{path}'.")

    docs = []
    for pdf_file in pdf_files:
        reader = PdfReader(str(pdf_file))
        for page_number, page in enumerate(reader.pages):
            docs.append(
                Document(
                    page_content=page.extract_text() or "",
                    metadata={"source": str(pdf_file), "page": page_number},
                )
            )

    if not docs:
        raise ValueError("No PDF pages were loaded.")

    print(f"Loaded {len(docs)} pages.")
    return docs


# ============================================================
# 4. CLEANING
# ============================================================

def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_documents(docs):
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    cleaned_docs = [doc for doc in docs if doc.page_content]

    if not cleaned_docs:
        raise ValueError("No readable text found. PDFs may be scanned.")

    print(f"Cleaned {len(cleaned_docs)} pages.")
    return cleaned_docs


# ============================================================
# 5. CHUNKING
# ============================================================

def split_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks


# ============================================================
# 6. EMBEDDINGS + FAISS
# ============================================================

_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create the embedding model once and reuse it."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore(pdf_path: str, rebuild: bool = False) -> FAISS:
    embeddings = get_embeddings()

    if Path(INDEX_DIR).exists() and not rebuild:
        print(f"Loading existing index from '{INDEX_DIR}'...")
        return FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

    print("Building a new FAISS index...")
    docs = clean_documents(load_pdfs(pdf_path))
    chunks = split_documents(docs)

    if not chunks:
        raise ValueError("No chunks were generated.")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)
    print(f"Index saved to '{INDEX_DIR}'.")
    return vectorstore


# ============================================================
# 7. TOOLS
# ============================================================

def build_rag_tool(
    vectorstore: FAISS,
    k: int = TOP_K,
    min_score: float = MIN_RELEVANCE_SCORE,
):
    """Hybrid retrieval: FAISS semantic + BM25 lexical, fused with RRF."""

    STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for",
        "from", "how", "i", "in", "is", "it", "of", "on", "or",
        "that", "the", "this", "to", "was", "what", "when", "where",
        "which", "who", "why", "with", "you", "your", "explain",
        "describe", "tell", "give", "please", "does", "do",
    }

    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1.")

    # vectorstore is None when no documents have been uploaded yet.
    has_docs = vectorstore is not None

    def tokenize(value: str):
        tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_'-]*", value.lower())
        return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    # Pre-compute the BM25 corpus once instead of on every query.
    all_docs = list(getattr(getattr(vectorstore, "docstore", None), "_dict", {}).values())
    tokenized_docs = [tokenize(d.page_content) for d in all_docs]
    term_frequencies = [Counter(t) for t in tokenized_docs]
    document_frequency = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))
    doc_count = len(tokenized_docs)
    avgdl = (sum(len(t) for t in tokenized_docs) / doc_count if doc_count else 0.0) or 1.0

    @tool("search_uploaded_documents")
    def search_uploaded_documents(query: str) -> str:
        """
        Search ALL uploaded PDF documents for information relevant
        to the user's question.

        Use this even when the user does not mention a PDF filename.
        Search by topic, names, dates, keywords, and concepts.

        Returns relevant passages with filenames and page numbers.
        """
        if not has_docs:
            return (
                "No documents have been uploaded yet, so there is nothing "
                "to search. Do not guess."
            )

        if not query or not query.strip():
            return "The search query is empty."

        query = query.strip()
        query_terms = tokenize(query)

        # 1. Semantic retrieval
        semantic_results = []
        try:
            raw_results = vectorstore.similarity_search_with_score(
                query, k=max(k * 3, 20)
            )
            for doc, distance in raw_results:
                cosine = 1.0 - (float(distance) / 2.0)
                cosine = max(-1.0, min(1.0, cosine))
                semantic_results.append((doc, cosine))
        except Exception as exc:
            print(f"Semantic retrieval error: {type(exc).__name__}: {exc}")

        semantic_by_id = {id(doc): (doc, s) for doc, s in semantic_results}

        # 2. Lexical retrieval (BM25)
        lexical_scores = {}
        if query_terms and all_docs:
            k1, b = 1.5, 0.75
            for doc, tokens, freqs in zip(all_docs, tokenized_docs, term_frequencies):
                doc_length = len(tokens)
                score = 0.0
                for term in set(query_terms):
                    tf = freqs.get(term, 0)
                    if not tf:
                        continue
                    df = document_frequency.get(term, 0)
                    idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
                    denom = tf + k1 * (1 - b + b * doc_length / avgdl)
                    score += idf * (tf * (k1 + 1)) / denom
                if score > 0:
                    lexical_scores[id(doc)] = (doc, score)

        lexical_ranked = sorted(
            lexical_scores.values(), key=lambda i: i[1], reverse=True
        )[: max(k * 3, 20)]

        # 3. Reciprocal Rank Fusion
        rrf_scores, candidates = {}, {}
        semantic_ranked = sorted(semantic_results, key=lambda i: i[1], reverse=True)

        for rank, (doc, _) in enumerate(semantic_ranked, start=1):
            key = id(doc)
            candidates[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)

        for rank, (doc, _) in enumerate(lexical_ranked, start=1):
            key = id(doc)
            candidates[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)

        # 4. Relevance filtering
        accepted = []
        for key, doc in candidates.items():
            semantic_score = semantic_by_id.get(key, (None, -1.0))[1]
            lexical_score = lexical_scores.get(key, (None, 0.0))[1]
            if semantic_score >= min_score or lexical_score >= 0.50:
                accepted.append(
                    (doc, rrf_scores.get(key, 0.0), semantic_score, lexical_score)
                )

        accepted.sort(key=lambda i: i[1], reverse=True)
        accepted = accepted[:k]

        if not accepted:
            return (
                "No sufficiently relevant information was found "
                "in the uploaded documents for this query. "
                "The retrieved results do not provide enough "
                "evidence to answer it. Do not guess."
            )

        # 5. Format context
        parts = []
        for index, (doc, rrf_score, semantic_score, lexical_score) in enumerate(
            accepted, start=1
        ):
            source = Path(doc.metadata.get("source", "unknown")).name
            page = doc.metadata.get("page")
            page_label = f", page {page + 1}" if isinstance(page, int) else ""
            parts.append(
                f"[{index}] "
                f"(Source: {source}{page_label}; "
                f"cosine similarity: {semantic_score:.3f}; "
                f"keyword score: {lexical_score:.3f}; "
                f"RRF score: {rrf_score:.4f})\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(parts)

    return search_uploaded_documents


def build_wikipedia_tool():
    @tool("search_wikipedia")
    def search_wikipedia(query: str, config: RunnableConfig) -> str:
        """
        Search Wikipedia for factual information.

        Use this tool for general knowledge questions when
        the user has enabled web search.
        """
        configurable = config.get("configurable", {})
        if not configurable.get("allow_web_search", False):
            return "Wikipedia search is disabled by the user."

        if not query.strip():
            return "Empty Wikipedia search query."

        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 3,
            "prop": "extracts|info",
            "explaintext": 1,
            "exchars": 3000,
            "inprop": "url",
            "format": "json",
            "formatversion": 2,
        }
        headers = {"User-Agent": "MegabotAgenticRAG/1.0"}

        try:
            response = requests.get(url, params=params, headers=headers, timeout=20)
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", [])

            if not pages:
                return "Wikipedia did not return any relevant articles for this query."

            results = []
            for page in pages:
                title = page.get("title", "Unknown title")
                content = page.get("extract", "")
                article_url = page.get("fullurl", "")
                if not content.strip():
                    continue
                results.append(
                    f"Article: {title}\nSource: {article_url}\n\nContent:\n{content}"
                )

            if not results:
                return "Wikipedia articles contained no usable text."

            return "\n\n--------------------\n\n".join(results)

        except requests.RequestException as exc:
            return f"Wikipedia search failed due to a network error: {exc}"
        except (ValueError, KeyError) as exc:
            return f"Could not process Wikipedia results: {exc}"

    return search_wikipedia


# ============================================================
# 8. LANGGRAPH AGENT
# ============================================================

# Shared by every graph we build, so chat history survives when the
# graph is rebuilt after a document upload.
MEMORY = MemorySaver()


def build_graph(rag_tool):
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=0.2,
        max_retries=3,
    )

    wikipedia_tool = build_wikipedia_tool()
    llm_with_tools = llm.bind_tools([rag_tool, wikipedia_tool])

    def chat_node(state: MessagesState, config: RunnableConfig):
        allow_web_search = config.get("configurable", {}).get("allow_web_search", False)

        if allow_web_search:
            routing_instruction = """
            WEB SEARCH IS ENABLED.

            For general questions, search Wikipedia first.
            If Wikipedia results are insufficient, consider your
            general knowledge and then search uploaded PDFs if needed.
            """
        else:
            routing_instruction = """
            WEB SEARCH IS DISABLED.

            Never call search_wikipedia.
            Answer general questions using your knowledge.
            If you cannot answer reliably, search uploaded PDFs.
            """

        system_message = SystemMessage(content=SYSTEM_PROMPT + "\n\n" + routing_instruction)
        # Send only the most recent messages so long chats stay fast and cheap.
        history = trim_history(state["messages"], MAX_CONTEXT_MESSAGES)
        response = llm_with_tools.invoke([system_message] + history)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("chat", chat_node)
    graph.add_node("tools", ToolNode([rag_tool, wikipedia_tool]))
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", tools_condition)
    graph.add_edge("tools", "chat")

    return graph.compile(checkpointer=MEMORY)


# ============================================================
# 9. FASTAPI APP
# ============================================================

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    thread_id: Optional[str] = Field(
        None,
        description="Reuse to continue a conversation. Omit to start a new one.",
    )
    allow_web_search: bool = Field(
        False, description="Allow the agent to search Wikipedia."
    )


class AskResponse(BaseModel):
    answer: str
    thread_id: str


def extract_text(content) -> str:
    """Gemini may return a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not GEMINI_API_KEY:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your .env file.")
    if not 0.0 <= MIN_RELEVANCE_SCORE <= 1.0:
        raise RuntimeError("MIN_RELEVANCE_SCORE must be between 0 and 1.")

    init_db()  # creates the SQLite tables on first run

    print("Initializing Megabot Agentic RAG...")
    Path(PDF_PATH).mkdir(parents=True, exist_ok=True)

    try:
        vectorstore = get_vectorstore(PDF_PATH, rebuild=REBUILD_INDEX)
    except (FileNotFoundError, ValueError) as exc:
        # No (readable) PDFs yet: start empty, the user can upload later.
        print(f"Starting without documents: {exc}")
        vectorstore = None

    app.state.vectorstore = vectorstore
    app.state.graph = build_graph(build_rag_tool(vectorstore))
    app.state.upload_lock = threading.Lock()
    print("Megabot is ready.")
    yield


app = FastAPI(title="Megabot API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(auth_router)   # /auth/login, /auth/refresh, /auth/logout, /auth/me


@app.get("/health")
def health():
    return {"status": "ok"}


class UploadResponse(BaseModel):
    uploaded: List[str]
    skipped: List[str]
    failed: List[str]
    chunks_added: int


@app.post("/uploadDocuments", response_model=UploadResponse)
def upload_documents(
    files: List[UploadFile] = File(...),
    user: dict = Depends(get_current_user),   # must be signed in
):
    """Save PDFs into the docs folder and add them to the search index."""
    docs_dir = Path(PDF_PATH)
    docs_dir.mkdir(parents=True, exist_ok=True)

    uploaded, skipped, failed = [], [], []
    new_chunks = []

    with app.state.upload_lock:
        for upload in files:
            # Path(...).name strips any folder parts from the filename.
            filename = Path(upload.filename or "").name

            if not filename.lower().endswith(".pdf"):
                failed.append(f"{filename or 'unnamed file'} (not a PDF)")
                continue

            target = docs_dir / filename
            if target.exists():
                skipped.append(f"{filename} (already uploaded)")
                continue

            target.write_bytes(upload.file.read())

            try:
                pages = clean_documents(load_pdfs(str(target)))
                new_chunks.extend(split_documents(pages))
                uploaded.append(filename)
            except Exception as exc:
                target.unlink(missing_ok=True)  # don't keep unreadable files
                failed.append(f"{filename} ({exc})")

        if new_chunks:
            vectorstore = app.state.vectorstore

            if vectorstore is None:
                vectorstore = FAISS.from_documents(new_chunks, get_embeddings())
            else:
                vectorstore.add_documents(new_chunks)

            vectorstore.save_local(INDEX_DIR)

            # Rebuild the search tool and graph so they see the new chunks.
            # Chat history is kept because the graph reuses MEMORY.
            app.state.vectorstore = vectorstore
            app.state.graph = build_graph(build_rag_tool(vectorstore))

    return UploadResponse(
        uploaded=uploaded,
        skipped=skipped,
        failed=failed,
        chunks_added=len(new_chunks),
    )


# Plain `def` so FastAPI runs this blocking call in its threadpool.
@app.post("/askMegabot", response_model=AskResponse)
def ask_megabot(req: AskRequest, user: dict = Depends(get_current_user)):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chat_id = req.thread_id or str(uuid.uuid4())
    if not CHAT_ID_PATTERN.match(chat_id):
        raise HTTPException(status_code=400, detail="Invalid thread_id.")

    # A chat that belongs to someone else looks like it doesn't exist.
    owner = get_chat_owner(chat_id)
    if owner is not None and owner != user["id"]:
        raise HTTPException(status_code=404, detail="Chat not found.")

    config = {
        "configurable": {
            # Adding the user id means two users can never share the
            # agent's memory, even if they somehow used the same chat id.
            "thread_id": f"{user['id']}:{chat_id}",
            "allow_web_search": req.allow_web_search,
        }
    }

    try:
        new_messages = [HumanMessage(content=question)]

        # After a server restart the agent's memory (RAM) is empty, but this
        # chat is still saved in the database. If so, give the agent the
        # saved conversation first so it remembers what was said.
        snapshot = app.state.graph.get_state(config)
        if not (snapshot.values or {}).get("messages"):
            saved = get_chat_messages(chat_id, user["id"])
            if saved and saved["messages"]:
                new_messages = to_langchain_messages(saved["messages"]) + new_messages

        result = app.state.graph.invoke({"messages": new_messages}, config)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"{type(error).__name__}: {error}"
        )

    answer = extract_text(result["messages"][-1].content)

    # Store the exchange in this user's chat history.
    save_exchange(chat_id, user["id"], question, answer)

    return AskResponse(answer=answer, thread_id=chat_id)


# ------------------------------------------------------------
# Chat history (each user only ever sees their own chats)
# ------------------------------------------------------------

@app.get("/chats")
def get_chats(user: dict = Depends(get_current_user)):
    return list_chats(user["id"])


@app.get("/chats/{chat_id}")
def get_chat(chat_id: str, user: dict = Depends(get_current_user)):
    chat = get_chat_messages(chat_id, user["id"])
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return chat


@app.delete("/chats/{chat_id}")
def remove_chat(chat_id: str, user: dict = Depends(get_current_user)):
    if not delete_chat(chat_id, user["id"]):
        raise HTTPException(status_code=404, detail="Chat not found.")

    # Also forget the agent's memory of this conversation.
    try:
        MEMORY.delete_thread(f"{user['id']}:{chat_id}")
    except Exception:
        pass

    return {"ok": True}