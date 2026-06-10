import os
PORT = int(os.environ.get("PORT", 7860))
import io
import uuid
import pypdf

from flask import Flask, request, jsonify, session, send_from_directory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

# In-memory store for vector stores per session
vector_stores = {}
embeddings_model = None

def get_embeddings():
    global embeddings_model
    if embeddings_model is None:
        embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return embeddings_model

def get_pdf_text(file_bytes_list):
    text = ""
    for file_bytes in file_bytes_list:
        pdf_reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return send_from_directory(".", "index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    files = request.files.getlist("files")
    if not files:
        return jsonify({"success": False, "error": "No files uploaded."})

    try:
        file_bytes_list = [f.read() for f in files]
        raw_text = get_pdf_text(file_bytes_list)

        if not raw_text.strip():
            return jsonify({"success": False, "error": "Could not extract text from the uploaded PDF(s)."})

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len
        )
        chunks = text_splitter.split_text(raw_text)

        embeddings = get_embeddings()
        vector_store = FAISS.from_texts(chunks, embedding=embeddings)
        vector_stores[session["session_id"]] = vector_store

        return jsonify({"success": True, "message": f"Processed {len(files)} file(s) into {len(chunks)} chunks."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question", "").strip()
    api_key = data.get("api_key", "").strip()

    if not api_key:
        return jsonify({"success": False, "error": "Groq API key is required."})
    if not question:
        return jsonify({"success": False, "error": "Question cannot be empty."})

    sid = session.get("session_id")
    if not sid or sid not in vector_stores:
        return jsonify({"success": False, "error": "No documents processed yet. Please upload PDFs first."})

    try:
        llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.3-70b-versatile", temperature=0.2)

        prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context.
If you cannot answer the question based on the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {input}
""")

        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = vector_stores[sid].as_retriever(search_kwargs={"k": 3})
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        response = retrieval_chain.invoke({"input": question})
        answer = response["answer"]

        return jsonify({"success": True, "answer": answer})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/clear", methods=["POST"])
def clear():
    sid = session.get("session_id")
    if sid and sid in vector_stores:
        del vector_stores[sid]
    return jsonify({"success": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)
