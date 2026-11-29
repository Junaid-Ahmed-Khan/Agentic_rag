# Agentic RAG

Megabot is an agentic retrieval-augmented generation (RAG) assistant. Its browser interface is built with HTML, CSS, and JavaScript, and its API uses FastAPI, LangGraph, Gemini, FAISS, and Hugging Face embeddings.

## Features

- Ask questions about PDFs uploaded to the assistant.
- Get answers from general model knowledge, with optional Wikipedia search.
- Sign up and sign in using JWT access and refresh tokens.
- Save and retrieve chat history in SQLite.
- Index PDF documents for semantic search with FAISS.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
- A modern browser

## Setup

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the backend dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the repository root. For example:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
JWT_SECRET=replace_with_a_long_random_secret
```

You can also copy `env (1).example` and fill in the values. Set a stable `JWT_SECRET` so existing refresh sessions remain valid after restarting the server.

Optional backend settings:

```dotenv
GEMINI_MODEL=gemini-3.5-flash-lite
PDF_PATH=docs
INDEX_DIR=faiss_index
REBUILD_INDEX=false
CORS_ORIGINS=http://localhost:5500
AUTH_DB=megabot.db
```

The backend reads `PDF_PATH`, `INDEX_DIR`, and `AUTH_DB` relative to its working directory. By default, its PDF folder and generated data are under `backend/`.

## Run the application

Start the API from the `backend` directory:

```bash
cd backend
uvicorn agentic_rag:app --reload --port 8000
```

In a second terminal, serve the static frontend from the `frontend` directory:

```bash
cd frontend
python -m http.server 5500
```

Open [http://localhost:5500](http://localhost:5500). The JavaScript frontend currently points to the API at `http://localhost:8000` (`API_URL` in `frontend/script.js`). The API's interactive documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and its health check is `GET /health`.

If you serve the frontend from a different origin, update `API_URL` in `frontend/script.js` and set `CORS_ORIGINS` in `.env` to that frontend origin before starting the API.

## API routes

- `POST /auth/signup`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`
- `POST /uploadDocuments` — upload and index PDF documents (authenticated)
- `POST /askMegabot` — ask a question (authenticated)
- `GET /chats`, `GET /chats/{chat_id}`, `DELETE /chats/{chat_id}` — manage saved chats (authenticated)

See `/docs` for request and response schemas. Authenticated routes expect a Bearer access token.

## Project structure

```text
backend/
  agentic_rag.py   FastAPI app, RAG pipeline, and API routes
  auth.py          Signup, login, JWT, and refresh-token handling
  database.py      SQLite users, chats, messages, and token storage
  memory.py        Chat history conversion and context trimming
frontend/
  index.html       Browser interface
  style.css        Frontend styles
  script.js        API requests, authentication, and chat behavior
  bot3d.js         3D bot rendering
requirements.txt   Backend Python dependencies
```

## Notes

- The first embedding run may download the Hugging Face embedding model.
- Keep API keys and `.env` files private. Do not commit credentials or generated database/index files.
