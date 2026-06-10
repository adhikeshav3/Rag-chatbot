import os
import streamlit as st
import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

st.title("🤖 Simple RAG Chatbot with Groq")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    uploaded_files = st.file_uploader("Upload PDF Documents", type="pdf", accept_multiple_files=True)
    process_button = st.button("Process Documents")

if not api_key:
    st.warning("Please enter your Groq API Key to continue.")
    st.stop()

# Initialize session state for vector store
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def get_pdf_text(docs):
    text = ""
    for doc in docs:
        pdf_reader = pypdf.PdfReader(doc)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

if process_button and uploaded_files:
    with st.spinner("Processing documents..."):
        try:
            # Extract text
            raw_text = get_pdf_text(uploaded_files)
            
            # Split text
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_text(raw_text)
            
            # Create vector store
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_texts(chunks, embedding=embeddings)
            st.session_state.vector_store = vector_store
            st.success("Documents processed successfully! You can now ask questions.")
        except Exception as e:
            st.error(f"Error processing documents: {e}")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if user_question := st.chat_input("Ask a question about your documents:"):
    if not st.session_state.vector_store:
        st.error("Please upload and process documents first.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)
            
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = ChatGroq(
                        groq_api_key=api_key,
                        model_name="llama-3.3-70b-versatile", 
                        temperature=0.2
                    )
                    
                    prompt = ChatPromptTemplate.from_template("""
                    Answer the following question based only on the provided context. 
                    If you cannot answer the question based on the context, say "I don't have enough information to answer that."
                    
                    Context:
                    {context}
                    
                    Question: {input}
                    """)
                    
                    document_chain = create_stuff_documents_chain(llm, prompt)
                    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                    retrieval_chain = create_retrieval_chain(retriever, document_chain)
                    
                    response = retrieval_chain.invoke({"input": user_question})
                    answer = response["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"An error occurred during generation: {e}")
