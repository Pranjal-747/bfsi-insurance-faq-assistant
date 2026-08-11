"""
ingest.py
---------
Step 1 of the pipeline: PDF -> chunks -> embeddings -> PGVector.

Run this once (or whenever you add new documents to /docs) to
(re)build the vector store. It does NOT talk to the LLM at all --
that only happens later, at question-answering time.

Usage:
    python ingest.py
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector

load_dotenv()

CONNECTION_STRING = os.getenv("PG_CONNECTION_STRING")
COLLECTION_NAME = "bfsi_docs"
DOCS_DIR = "./docs"

# Free, local, no API cost -- runs on your own machine.
# Avoids Google's current AQ. key rollout issues entirely.
# 384 = the vector dimension this specific model outputs.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def ingest():
    if not CONNECTION_STRING:
        raise ValueError(
            "PG_CONNECTION_STRING is not set. Copy .env.example to .env "
            "and fill in your Postgres connection string."
        )

    print(f"[1/4] Loading PDFs from {DOCS_DIR} ...")
    loader = PyPDFDirectoryLoader(DOCS_DIR)
    docs = loader.load()
    if not docs:
        print(
            f"No PDFs found in {DOCS_DIR}. Add at least one insurance/BFSI "
            "PDF there before running ingest.py."
        )
        return
    print(f"    Loaded {len(docs)} page(s).")

    print("[2/4] Splitting into chunks ...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"    Created {len(chunks)} chunk(s).")

    print("[3/4] Loading embedding model (first run downloads it, ~90MB) ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("[4/4] Embedding chunks and storing them in PGVector ...")
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        connection=CONNECTION_STRING,
        collection_name=COLLECTION_NAME,
    )

    print("Done. Your Postgres vector store is ready to query.")


if __name__ == "__main__":
    ingest()
