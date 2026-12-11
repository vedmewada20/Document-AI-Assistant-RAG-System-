# Document-AI-Assistant-RAG-System

# ✨ Document AI Assistant (RAG System)

An end-to-end **Retrieval-Augmented Generation (RAG)** application that allows users to query PDF and text documents using natural language. Powered by **Groq (`openai/gpt-oss-120b`)**, **LangChain**, **HuggingFace Embeddings**, **ChromaDB**, and a **Streamlit** chat interface.

---

## 🚀 Key Features
- **Grounded Answers Only:** Uses strict system prompting so the LLM answers strictly from retrieved document context and avoids hallucinations.
- **MMR Retrieval:** Uses Maximal Marginal Relevance (`mmr`) in ChromaDB to fetch diverse, high-relevance text chunks.
- **100% Free Local Embeddings:** Runs `HuggingFaceEmbeddings` locally without needing a paid OpenAI API key.
- **Fast Inference:** Powered by Groq's ultra-fast LLM API (`openai/gpt-oss-120b`).
- **Interactive UI:** Clean chat interface built with Streamlit, including expandable source context previews.
python-dotenv
---

## 🛠️ Tech Stack
- **Language:** Python 3.12+
- **LLM Provider:** Groq (`openai/gpt-oss-120b`)
- **Framework:** LangChain (`langchain-groq`, `langchain-huggingface`, `langchain-community`)
- **Vector Database:** ChromaDB
- **Frontend UI:** Streamlit
- **Package Manager:** `uv`

---

## 📂 Project Structure
```text
RAG system/
├── app.py                # Streamlit web UI for the RAG chatbot
├── main.py               # CLI-based RAG question-answering script
├── create_db.py          # Loads PDFs, splits text into chunks, and builds Chroma_db
├── retriever/            # Retriever experiments (MMR, multi-query, etc.)
├── vactor store/         # Vector store setup and testing scripts
├── deeplearning.pdf      # Sample knowledge base PDF
├── GRU.pdf               # Sample knowledge base PDF
├── notes.txt             # Sample text file for summarization/testing
├── requirements.txt      # Project dependencies
├── .gitignore            # Excludes .env, .venv, and local caches
└── README.md             # Project documentation
```
[requirements.txt]
(https://github.com/user-attachments/files/36213591/requirements.txt)

[notes.txt]
(https://github.com/user-attachments/files/36213588/notes.txt)

[main.py]
(https://github.com/user-attachments/files/36213586/main.py)

[GRU.pdf]
(https://github.com/user-attachments/files/36213581/GRU.pdf)

[deeplearning.pdf]
(https://github.com/user-attachments/files/36213516/deeplearning.pdf)

[create_db.py]
(https://github.com/user-attachments/files/36213509/create_db.py)

#Project UI:
Image 1 :- <img width="1917" height="902" alt="Screenshot 2026-12-11 171023" src="https://github.com/user-attachments/assets/a0d876cc-e5a8-492d-9b41-cafaab28c450" />
Image 2 :- <img width="1447" height="905" alt="Screenshot 2026-12-11 171138" src="https://github.com/user-attachments/assets/64f4a797-853f-484d-8f47-fa52e572a029" /> 
Image 3 :-<img width="1502" height="897" alt="Screenshot 2026-12-11 171158" src="https://github.com/user-attachments/assets/567386fb-6ea2-4f61-b334-00857850bfd1" />
