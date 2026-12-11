import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- Page Setup & Creative Styling ---
st.set_page_config(page_title="AI Knowledge Assistant", page_icon="✨", layout="centered")

st.markdown("""
<style>
    .title-text {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle-text {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 24px;
    }
    .stChatMessage {
        border-radius: 14px;
        padding: 10px 14px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title-text">✨ Document AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Ask questions directly from your ChromaDB knowledge base</div>', unsafe_allow_html=True)

# --- Load Your Exact RAG Pipeline (Cached) ---
@st.cache_resource
def init_rag():
    embedding_model = HuggingFaceEmbeddings()

    vectorestore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    retriever = vectorestore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    llm = ChatGroq(model="openai/gpt-oss-120b")
    return retriever, llm

retriever, llm = init_rag()

# --- Your Exact Prompt Template ---
prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    st.info("Connected to: `chroma_db`\n\nModel: `openai/gpt-oss-120b`")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Chat History State ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Your RAG system is ready. Ask me anything from your document."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat Input & Response ---
if query := st.chat_input("Ask a question about your document..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching document..."):
            docs = retriever.invoke(query)

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            response = llm.invoke(final_prompt)
            answer = response.content

            st.markdown(answer)

            with st.expander("📄 View Retrieved Context"):
                for i, doc in enumerate(docs, 1):
                    st.caption(f"Chunk {i}")
                    st.write(doc.page_content)

    st.session_state.messages.append({"role": "assistant", "content": answer})