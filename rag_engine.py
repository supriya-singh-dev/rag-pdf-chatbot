import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents

def create_vector_store(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    
    # TF-IDF — no download needed!
    texts = [chunk.page_content for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words=None, min_df=1, token_pattern=r'(?u)\b\w+\b')
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    return {
        "texts": texts,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix
    }

def create_chain(vector_store):
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )
    return {"llm": llm, "store": vector_store}

def get_relevant_chunks(store, question, k=3):
    vectorizer = store["vectorizer"]
    tfidf_matrix = store["tfidf_matrix"]
    texts = store["texts"]
    
    query_vec = vectorizer.transform([question])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[-k:][::-1]
    
    return [texts[i] for i in top_indices]

def ask_question(chain, question, chat_history=[]):
    llm = chain["llm"]
    store = chain["store"]
    
    relevant_chunks = get_relevant_chunks(store, question)
    context = "\n\n".join(relevant_chunks)
    
    history_text = ""
    for msg in chat_history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"
    
    messages = [
        SystemMessage(content=f"""You are a helpful assistant that answers questions 
based ONLY on the provided document context. If the answer is not in the context, 
say 'I could not find this in the document.'

Context:
{context}

Previous conversation:
{history_text}"""),
        HumanMessage(content=question)
    ]
    
    response = llm.invoke(messages)
    return response.content