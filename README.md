# 🛒 Amazon AI Assistant with RAG & Audio Support

An AI-powered Amazon Shopping Assistant built with Streamlit, Google Gemini LLM, ChromaDB vector search, and gTTS (Text-to-Speech) audio response capabilities.

---

## 📌 Project Overview
This application helps users query Amazon product catalogs and customer reviews using natural language. It utilizes Retrieval-Augmented Generation (RAG) to find relevant product contexts and produces conversational AI responses alongside real-time voice audio playback.

---

## 🏗️ Project Structure
```text
├── data/
│   └── amazon_products.csv  # Sample product dataset
├── screenshots/             # Interface screenshots
├── app.py                   # Streamlit frontend application
├── rag_pipeline.py          # Vector embedding & ChromaDB logic
├── requirements.txt         # Dependencies
├── .env.example             # API key template
└── README.md                # Documentation
