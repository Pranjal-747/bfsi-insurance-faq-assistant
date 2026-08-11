"""
chain.py
--------
Builds the RAG retrieval chain: retriever | prompt | llm | parser.

This is the "brain" of the project. Both main.py (FastAPI) and
app.py (Streamlit) import build_chain() from here, so there is
exactly ONE place that defines how questions get answered.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_community.cache import RedisCache
from langchain_core.globals import set_llm_cache
import redis

# Set up Redis caching once, at module load time -- applies to
# every LLM call made afterward, automatically, no extra code
# needed anywhere else in the chain.
redis_client = redis.Redis(host="localhost", port=6379, db=0)
set_llm_cache(RedisCache(redis_client))

load_dotenv()

CONNECTION_STRING = os.getenv("PG_CONNECTION_STRING")
COLLECTION_NAME = "bfsi_docs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = ChatPromptTemplate.from_template(
    """
You are a helpful BFSI (insurance) assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say you don't have that
information in the uploaded documents -- do not make anything up.

<context>
{context}
</context>

Question: {input}
"""
)


def build_chain(temperature: float = 0.2):
    """
    Returns a ready-to-use retrieval chain.

    temperature is kept low by default (0.1-0.3) on purpose --
    this is a factual BFSI use case, not a creative one.
    See the Temperature topic notes for why.
    """
    if not CONNECTION_STRING:
        raise ValueError(
            "PG_CONNECTION_STRING is not set. Copy .env.example to .env "
            "and fill in your Postgres connection string."
        )
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is not set in your .env file.")

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="openai/gpt-oss-20b",
        temperature=temperature,
    )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectors = PGVector(
        embeddings=embeddings,
        connection=CONNECTION_STRING,
        collection_name=COLLECTION_NAME,
    )

    retriever = vectors.as_retriever(search_kwargs={"k": 4})

    document_chain = create_stuff_documents_chain(llm, PROMPT)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain
