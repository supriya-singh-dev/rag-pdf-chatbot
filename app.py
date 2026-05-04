import streamlit as st
import tempfile
import os
from rag_engine import load_pdf, create_vector_store, create_chain, ask_question

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📄", layout="centered")
st.title("📄 RAG PDF Chatbot")
st.markdown("Upload any PDF and ask questions about it using AI.")

if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file:
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("Processing PDF..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                documents = load_pdf(tmp_path)
                vector_store = create_vector_store(documents)
                st.session_state.chain = create_chain(vector_store)
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chat_history = []
                os.unlink(tmp_path)
            st.success(f"Ready! {uploaded_file.name}")
            st.info(f"Pages: {len(documents)}")

    if st.session_state.pdf_name:
        st.markdown("---")
        st.markdown(f"**Active:** {st.session_state.pdf_name}")
    st.markdown("---")
    st.markdown("Built with LangChain · FAISS · Groq · Streamlit")

if not st.session_state.chain:
    st.info("Please upload a PDF from the sidebar to start chatting.")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input("Ask anything about your PDF...")

    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(
                    st.session_state.chain,
                    user_input,
                    st.session_state.chat_history
                )
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})