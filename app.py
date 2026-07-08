"""
Basic RAG Medical Chatbot with smart ingestion
- Upload a PDF in the sidebar.
- If that filename was already ingested before -> skip re-ingesting, jump straight to chat.
- If it's a new filename -> ingest it (split, embed, upload to Pinecone), then chat.

Run: streamlit run app.py
"""

import os
import json
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medical-chatbot")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MANIFEST_PATH = "ingested_files.json"  # tracks which filenames are already in Pinecone

st.set_page_config(page_title="Medical Chatbot", page_icon="🩺")
st.title("🩺 Medical Chatbot (RAG)")
st.caption("Upload a medical PDF, then ask questions about it.")

# ---------------------------------------------------------------------
# Manifest helpers — tracks which PDF filenames have already been ingested
# ---------------------------------------------------------------------
def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r") as f:
            return json.load(f)
    return {}

def save_manifest(manifest):
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

# ---------------------------------------------------------------------
# Cached objects — created once per session
# ---------------------------------------------------------------------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def get_vectorstore():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing_indexes = [i["name"] for i in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=get_embeddings(),
        pinecone_api_key=PINECONE_API_KEY,
    )

@st.cache_resource
def get_qa_chain(_vectorstore):
    retriever = _vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant",
        temperature=0.2,
    )

    prompt_template = """You are a helpful medical assistant.
Use ONLY the context below to answer the question.
If the answer isn't in the context, say you don't know — do not make up medical facts.

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )

# ---------------------------------------------------------------------
# Ingestion — only runs for a filename not already in the manifest
# ---------------------------------------------------------------------
def ingest_pdf(uploaded_file, vectorstore, manifest):
    filename = uploaded_file.name

    # Save to a temp file so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    # Tag every chunk with the original filename (not the temp path)
    for chunk in chunks:
        chunk.metadata["source"] = filename

    vectorstore.add_documents(chunks)

    manifest[filename] = {"chunks": len(chunks)}
    save_manifest(manifest)

    os.remove(tmp_path)
    return len(chunks)

# ---------------------------------------------------------------------
# Sidebar — upload + status
# ---------------------------------------------------------------------
manifest = load_manifest()
vectorstore = get_vectorstore()

with st.sidebar:
    st.header("📄 Knowledge base")
    uploaded_file = st.file_uploader("Upload a medical PDF", type=["pdf"])

    if uploaded_file is not None:
        if uploaded_file.name in manifest:
            st.info(f"'{uploaded_file.name}' is already indexed. Skipping ingestion — go ahead and ask questions.")
        else:
            with st.spinner(f"Ingesting '{uploaded_file.name}' for the first time..."):
                num_chunks = ingest_pdf(uploaded_file, vectorstore, manifest)
            st.success(f"Ingested '{uploaded_file.name}' ({num_chunks} chunks). Ready to chat.")

    if manifest:
        st.markdown("**Already indexed files:**")
        for fname, info in manifest.items():
            st.write(f"- {fname} ({info['chunks']} chunks)")
    else:
        st.write("No files indexed yet.")

# ---------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------
qa_chain = get_qa_chain(vectorstore)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a medical question...")

if user_input:
    if not manifest:
        st.warning("Please upload a PDF first so there's something to search.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base..."):
                result = qa_chain.invoke({"query": user_input})
                answer = result["result"]
                sources = result.get("source_documents", [])

                st.markdown(answer)

                if sources:
                    with st.expander("Sources"):
                        for i, doc in enumerate(sources, 1):
                            page = doc.metadata.get("page", "N/A")
                            source_file = doc.metadata.get("source", "unknown")
                            st.write(f"**{i}.** {source_file} (page {page})")

        st.session_state.messages.append({"role": "assistant", "content": answer})