import streamlit as st
from dotenv import load_dotenv
import json
import base64

load_dotenv()

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferMemory

# ✅ ADDED (Prompt Fix)
from langchain.prompts import PromptTemplate

# UI CONFIG
st.set_page_config(page_title="AI Knowledge Assistant", layout="wide")

# CHATGPT STYLE UI
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0f172a;
}

.block-container {
    padding-top: 2rem;
    max-width: 900px;
}

.stChatInput {
    border-radius: 20px !important;
    border: 1px solid #2a2f3a !important;
    padding: 10px !important;
}

[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 10px;
}

[data-testid="stChatMessage"][data-role="user"] {
    background-color: #1e293b;
}

[data-testid="stChatMessage"][data-role="assistant"] {
    background-color: #020617;
}

section[data-testid="stSidebar"] {
    background-color: #020617;
}

.stButton button {
    border-radius: 10px;
    background-color: #2563eb;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<h1 style='text-align: center; font-size: 32px;'>AI Knowledge Assistant</h1>
<p style='text-align: center; color: gray;'>Ask questions from your documents like ChatGPT</p>
""", unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")

# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history")

# FILE UPLOAD
uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type="pdf",
    accept_multiple_files=True
)

# SIDEBAR
with st.sidebar:
    st.title("📂 Documents")

    if uploaded_files:
        for file in uploaded_files:
            st.write(file.name)

    model_choice = st.selectbox(
        "Choose Model (Low RAM)",
        ["phi", "tinyllama"]
    )

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []

    st.download_button(
        "⬇️ Download Chat",
        json.dumps(st.session_state.messages),
        file_name="chat.json"
    )

# PDF PREVIEW
def display_pdf(file):
    file.seek(0)
    base64_pdf = base64.b64encode(file.read()).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="500"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)
    file.seek(0)

# PROCESS FILES
if uploaded_files:

    all_docs = []

    for file in uploaded_files:
        with open("temp.pdf", "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader("temp.pdf")
        docs = loader.load()
        all_docs.extend(docs)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    split_docs = text_splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(split_docs, embeddings)

    st.session_state.vectorstore = vectorstore

    st.success("Documents processed successfully!")

    display_pdf(uploaded_files[0])

# LOAD LLM
llm = Ollama(model=model_choice)

# ✅ PROMPT TEMPLATE (FIX)
prompt_template = """
You are an AI assistant. Answer ONLY from the provided documents.

Rules:
- Do NOT make up names
- If answer not found, say "Not found in documents"
- Be accurate and concise

Context:
{context}

Question:
{question}

Answer:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# QA CHAIN
qa_chain = None
if st.session_state.vectorstore:
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}  # ✅ ONLY CHANGE APPLIED
    )

# EXTRA BUTTONS
if qa_chain:

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📄 Summarize Documents"):
            result = qa_chain.invoke({"query": "Summarize all documents"})
            st.write(result["result"])

    with col2:
        if st.button("⚖️ Compare Documents"):
            result = qa_chain.invoke({"query": "Compare all uploaded documents"})
            st.write(result["result"])

# CHAT
st.subheader("💬 Chat with your documents")

# HISTORY
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"]=="user" else "🤖"):
        st.markdown(msg["content"])

# INPUT
user_input = st.chat_input("Message your AI assistant...")

if user_input and qa_chain:

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):

        st.toast("🤖 Generating answer...")

        try:
            result = qa_chain.invoke({"query": user_input})

            answer = result["result"]
            sources = result["source_documents"]

            st.markdown(answer)

            st.markdown("### 📚 Sources")

            for doc in sources[:3]:
                source = doc.metadata.get("source", "Unknown File")
                st.markdown(f"**📄 {source}**")
                st.write(doc.page_content[:200] + "...")

        except Exception as e:
            st.error("⚠️ Model ran out of memory. Try 'tinyllama' or close other apps.")
            answer = "Model failed due to low memory."

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )