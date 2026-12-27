import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Enterprise RAG Document Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("Enterprise RAG Document Assistant")
st.caption("Upload PDFs, index them into ChromaDB with Ollama embeddings, and ask grounded questions.")

# --- Sidebar: Health & Document Management ---
with st.sidebar:
    st.header("System Status")
    try:
        health_resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if health_resp.ok:
            h = health_resp.json()
            badge = "🟢 Healthy" if h["status"] == "ok" else "🟡 Degraded"
            st.write(f"**Status:** {badge}")
            st.write(f"**Chat Model:** `{h['chat_model']}` ({'ok' if h['chat_model_available'] else 'missing'})")
            st.write(f"**Embed Model:** `{h['embed_model']}` ({'ok' if h['embed_model_available'] else 'missing'})")
            st.write(f"**Indexed:** {h['indexed_documents']} docs / {h['indexed_chunks']} chunks")
        else:
            st.error(f"Health check failed ({health_resp.status_code})")
    except requests.RequestException as exc:
        st.error(f"FastAPI backend unreachable at {API_BASE_URL}: {exc}")

    st.divider()
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is not None and st.button("Index Document", use_container_width=True):
        with st.spinner("Extracting text, chunking, and generating embeddings..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                resp = requests.post(f"{API_BASE_URL}/documents/upload", files=files, timeout=180)
                if resp.status_code == 201:
                    doc = resp.json()["document"]
                    st.success(
                        f"Indexed `{doc['filename']}` "
                        f"({doc['page_count']} pages, {doc['chunk_count']} chunks)."
                    )
                    st.rerun()
                else:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Upload failed ({resp.status_code}): {detail}")
            except requests.RequestException as exc:
                st.error(f"Request error: {exc}")

    st.divider()
    st.header("Indexed Documents")
    try:
        docs_resp = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        if docs_resp.ok:
            docs = docs_resp.json().get("documents", [])
            if not docs:
                st.info("No documents indexed yet.")
            for doc in docs:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**{doc['filename']}**  \n`{doc['page_count']}p` · `{doc['chunk_count']} chunks`")
                with col2:
                    if st.button("🗑️", key=f"del_{doc['document_id']}", help="Delete document"):
                        del_resp = requests.delete(
                            f"{API_BASE_URL}/documents/{doc['document_id']}",
                            timeout=15,
                        )
                        if del_resp.ok:
                            st.success("Deleted.")
                            st.rerun()
                        else:
                            st.error(del_resp.text)
    except requests.RequestException:
        st.caption("Start FastAPI to view indexed documents.")

# --- Main Area: Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=10, value=5)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources & Retrieval Diagnostics ({len(msg['sources'])} chunks)"):
                st.json(msg["diagnostics"])
                for idx, src in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**{idx}. {src['filename']}** — Page `{src['page_number']}` "
                        f"| Chunk `{src['chunk_index']}` | Similarity `{src['similarity_score']}`"
                    )
                    st.caption(src["excerpt"])

question = st.chat_input("Ask a question about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating grounded answer..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/chat",
                    json={"question": question, "top_k": top_k},
                    timeout=180,
                )
                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    if not data["grounded"]:
                        st.warning(answer)
                    else:
                        st.markdown(answer)

                    with st.expander("Sources & Retrieval Diagnostics"):
                        st.json(data["diagnostics"])
                        for idx, src in enumerate(data["sources"], start=1):
                            st.markdown(
                                f"**{idx}. {src['filename']}** — Page `{src['page_number']}` "
                                f"| Chunk `{src['chunk_index']}` | Similarity `{src['similarity_score']}`"
                            )
                            st.caption(src["excerpt"])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": data["sources"],
                            "diagnostics": data["diagnostics"],
                        }
                    )
                else:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Chat request failed ({resp.status_code}): {detail}")
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI backend: {exc}")
