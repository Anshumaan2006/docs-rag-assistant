import sys
sys.path.insert(0, "src")

import streamlit as st
from answer import ask

st.set_page_config(page_title="scikit-learn Docs Assistant")
st.title("scikit-learn Docs Assistant")
st.caption("Ask a question. Answers come only from the documentation PDFs, with sources.")

question = st.text_input("Your question")

if st.button("Ask") and question.strip():
    with st.spinner("Searching the docs..."):
        answer, chunks = ask(question)
    st.subheader("Answer")
    st.write(answer)
    st.subheader("Sources")
    for text, meta in chunks:
        with st.expander(f"{meta['source']} (page {meta['page']})"):
            st.write(text)