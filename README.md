---
title: RAG Chatbot with Groq
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: A RAG chatbot that answers questions from your PDF documents using Groq LLM and FAISS vector search.
---

# 🤖 RAG Chatbot — Powered by Groq

An intelligent Retrieval-Augmented Generation (RAG) chatbot that lets you upload PDF documents and ask questions about them. Powered by **Groq's ultra-fast LLM inference** (Llama 3), **LangChain**, and **FAISS** vector search.

## ✨ Features

- 📄 Upload multiple PDF documents
- 🔍 Semantic search with FAISS + HuggingFace Embeddings
- ⚡ Ultra-fast answers via Groq API (Llama 3)
- 💬 Clean, modern dark-themed chat UI
- 🔐 Bring your own Groq API key

## 🚀 How to Use

1. Get a free API key from [console.groq.com](https://console.groq.com)
2. Enter your **Groq API Key** in the sidebar
3. Upload one or more **PDF files**
4. Click **Process Documents**
5. Start asking questions!

## 🔑 Setting a Default API Key (Space Owners)

Go to your Space **Settings → Secrets** and add:
```
GROQ_API_KEY = your_api_key_here
```
This will pre-fill the key for all users.

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| Backend | Flask |
| LLM | Groq API (llama3-8b-8192) |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Vector DB | FAISS (in-memory) |
| PDF parsing | PyPDF |
| Orchestration | LangChain |
