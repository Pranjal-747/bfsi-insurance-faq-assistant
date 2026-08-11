"""
main.py
-------
Exposes the RAG chain as a real API using FastAPI.

Run with:
    uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI
and try the /ask endpoint directly from the browser.
"""

import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from chain import build_chain

app = FastAPI(
    title="BFSI Insurance FAQ Assistant",
    description="Ask questions about your uploaded insurance/BFSI PDFs.",
)

# Built once at startup, reused across requests -- avoids reloading
# the embedding model and reconnecting to Postgres on every call.
retrieval_chain = None


@app.on_event("startup")
def startup_event():
    global retrieval_chain
    retrieval_chain = build_chain()


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: Question):
    if retrieval_chain is None:
        raise HTTPException(status_code=503, detail="Chain not initialised yet.")

    start = time.process_time()
    response = retrieval_chain.invoke({"input": payload.question})
    elapsed = time.process_time() - start

    return {
        "answer": response["answer"],
        "response_time_seconds": round(elapsed, 3),
        "sources": [
            doc.page_content[:300] for doc in response.get("context", [])
        ],
    }
