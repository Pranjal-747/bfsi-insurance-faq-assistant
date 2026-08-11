# BFSI Insurance FAQ Assistant

A RAG (Retrieval-Augmented Generation) pipeline that answers questions
about insurance/BFSI PDF documents, grounded only in the uploaded
content -- no hallucinated answers.

**Stack:** Groq (Llama3-8b) + LangChain (LCEL) + PGVector (PostgreSQL)
+ HuggingFace embeddings (free, local) + FastAPI + Streamlit

## Architecture

```
PDF documents
     |
     v
ingest.py  -->  chunk (RecursiveCharacterTextSplitter)
     |          -->  embed (HuggingFace, all-MiniLM-L6-v2)
     |          -->  store (PGVector / PostgreSQL)
     v
chain.py   -->  retriever | prompt | llm | parser  (LCEL)
     |
     +--> main.py   (FastAPI /ask endpoint)
     +--> app.py    (Streamlit UI)
```

`chain.py` is the single source of truth for how questions get
answered -- both the API and the UI call the exact same function,
so there's no duplicated logic.

## Setup

### 1. Start PostgreSQL with PGVector (Docker)

```bash
docker run --name bfsi-postgres -e POSTGRES_PASSWORD=yourpassword -e POSTGRES_DB=bfsi_db -p 5432:5432 -d pgvector/pgvector:pg16
docker exec -it bfsi-postgres psql -U postgres -d bfsi_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```
Then edit `.env` and fill in:
- `GROQ_API_KEY` -- from https://console.groq.com
- `PG_CONNECTION_STRING` -- matches the password you set in step 1

### 4. Add your documents

Drop 1-3 insurance/BFSI PDFs into the `docs/` folder.

### 5. Ingest the documents

```bash
python ingest.py
```
Run this once, and again any time you add new PDFs.

### 6. Run it

**Option A -- FastAPI (the real backend):**
```bash
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs and try the `/ask` endpoint.

**Option B -- Streamlit (quick visual demo):**
```bash
streamlit run app.py
```

## What's deliberately NOT included yet

These are known next steps, not oversights:
- **Redis caching** -- repeat questions currently re-run the full
  pipeline every time. Adding Redis will cache repeat queries.
- **Conversation memory** -- the bot currently treats every question
  independently; it doesn't remember earlier turns in the chat.
- **Tool calling / LangGraph agent** -- this pipeline is a fixed chain,
  not yet an agent that can decide its own steps.
- **Few-shot / chain-of-thought prompting** -- the current prompt is
  a single zero-shot instruction; not yet tuned with examples.

## Why these specific design choices

- **Low temperature (0.2)**: this is a factual BFSI use case --
  hallucination is a real business risk, so the model is set to
  favor its most confident answer rather than creative variation.
- **HuggingFace embeddings instead of OpenAI**: fully free, runs
  locally, no billing account required -- unlike OpenAI's embeddings
  API, which needs a paid key.
- **PGVector instead of FAISS**: lets embeddings live in the same
  database as any other relational BFSI data (policies, customers),
  and is queryable with plain SQL if needed.
- **chain.py separated from main.py/app.py**: the retrieval chain is
  the reusable "brain" -- keeping it independent of any one interface
  is what makes it easy to expose via API, UI, or (later) a
  LangGraph agent node, without rewriting the core logic.


