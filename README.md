# 🤖 AI Knowledge Assistant (RAG)

Chat with your PDFs like ChatGPT using local AI models (Ollama).
Ask questions, compare documents, and get answers with sources — all offline.

---

## 🚀 Features

* 📄 Upload multiple PDFs
* 💬 Chat with documents (ChatGPT-style UI)
* 🔍 Semantic search using FAISS
* 🧠 Local embeddings (HuggingFace)
* 🤖 Fully offline LLM support (Ollama)
* 📚 Source-based answers (citations)
* 📥 Download chat history
* ⚖️ Compare multiple documents
* 📄 Summarize documents

---

## 🛠 Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **LLM:** Ollama (Llama3 / Mistral / Phi)
* **Framework:** LangChain
* **Vector DB:** FAISS
* **Embeddings:** HuggingFace (all-MiniLM-L6-v2)

---

## 📸 Demo

### 🖥 Upload Interface

![Upload UI](assets/upload-ui.png)

### 💬 Chat Interface

![Chat UI](assets/chat-ui.png)

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/roopendraganesh01/AI-Knowledge-Assistant-RAG.git
cd AI-Knowledge-Assistant-RAG
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

---

## 🧠 Models Used

* llama3
* mistral
* phi (low RAM friendly)

---

## 📌 Use Cases

* Resume analysis
* Job description matching
* Document Q&A
* Research assistant
* Multi-document comparison

---

## 🧩 How It Works

1. Upload PDFs
2. Text is split into chunks
3. Embeddings are created using HuggingFace
4. Stored in FAISS vector database
5. Query is matched with relevant chunks
6. Ollama LLM generates answer based on context

---

## 👨‍💻 Author

**Roopendra Ganesh**
AI/ML Engineer (Aspiring)

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!
