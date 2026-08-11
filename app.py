"""
app.py
------
Streamlit UI for the BFSI Insurance FAQ Assistant.

This calls the SAME chain.py used by main.py -- proof that the
retrieval chain is decoupled from any one interface.

Run with:
    streamlit run app.py

Note: make sure you've already run `python ingest.py` at least once
so there is data in PGVector to query against.
"""

import time
import streamlit as st
from chain import build_chain

st.set_page_config(page_title="BFSI Insurance FAQ Assistant")
st.title("BFSI Insurance FAQ Assistant")
st.caption("RAG pipeline: Gemini/Groq + LangChain + PGVector")

if "retrieval_chain" not in st.session_state:
    with st.spinner("Connecting to Postgres and loading the model..."):
        st.session_state.retrieval_chain = build_chain()

question = st.text_input("Ask a question about your uploaded policy documents:")

if question:
    start = time.process_time()
    response = st.session_state.retrieval_chain.invoke({"input": question})
    elapsed = time.process_time() - start

    st.write(response["answer"])
    st.caption(f"Response time: {elapsed:.2f}s")

    with st.expander("Sources used for this answer"):
        for i, doc in enumerate(response.get("context", [])):
            st.markdown(f"**Chunk {i + 1}**")
            st.write(doc.page_content)
            st.divider()
