import html
import os
import re
import tempfile
import time
from collections import Counter

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
SUGGESTIONS = ["Summarize the key points", "List key risks mentioned in the documents"]
CITE_RE = re.compile(r"\[(\d+)\]")

st.set_page_config(
    page_title="DocMind",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Geist:wght@400;500;600&family=Space+Mono&family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block');

:root {
  --primary: #0037B0;
  --primary-2: #1D4ED8;
  --on-primary: #FFFFFF;
  --secondary-c: #86F2E4;
  --on-secondary-c: #004D46;
  --bg: #FAF8FF;
  --surface-low: #F3F2FE;
  --surface-high: #E8E7F3;
  --text: #1A1B23;
  --text-2: #434655;
  --outline: #C4C5D7;
  --error: #BA1A1A;
  --error-c: #FFDAD6;
}

.material-symbols-outlined {
  font-family: 'Material Symbols Outlined';
  font-weight: normal;
  font-style: normal;
  font-size: 20px;
  line-height: 1;
  letter-spacing: normal;
  text-transform: none;
  display: inline-block;
  white-space: nowrap;
  word-wrap: normal;
  direction: ltr;
  -webkit-font-smoothing: antialiased;
  vertical-align: middle;
}

.stApp, .stApp p, .stApp label, .stApp button, .stApp textarea, .stApp input {
  font-family: 'Geist', sans-serif;
}
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
[data-testid="stHeader"] { background: transparent; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { max-width: 768px; padding: 1.5rem 1.5rem 7rem; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--surface-low); border-right: 1px solid var(--outline); }
[data-testid="stSidebar"] .block-container { padding: 0 1.5rem 1.5rem; }
.section-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
.section-left { display: flex; align-items: center; gap: 8px; }
.section-left .material-symbols-outlined { color: var(--primary); font-size: 22px; }
.section-head h2, .section-left h2 { font-size: 18px; font-weight: 600; margin: 0; letter-spacing: -0.1px; color: var(--text); }
.pill {
  display: inline-flex; align-items: center; padding: 2px 10px; border-radius: 999px;
  background: var(--secondary-c); color: var(--on-secondary-c);
  font-size: 12px; font-weight: 500; letter-spacing: 0.3px; white-space: nowrap;
}
.pill.muted { background: var(--surface-high); color: var(--text-2); }

[data-testid="stFileUploaderDropzone"] {
  background: #FFFFFF; border: 1px dashed var(--outline); border-radius: 12px; padding: 16px;
}
[data-testid="stFileUploaderDropzone"] button {
  background: #FFFFFF; color: var(--text); border: 1px solid var(--outline); border-radius: 4px;
}
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--surface-high); color: var(--text); }

.file-card {
  display: flex; align-items: center; gap: 8px; background: #FFFFFF;
  border: 1px solid var(--outline); border-radius: 8px; padding: 8px 10px; min-width: 0;
}
.file-card .material-symbols-outlined { color: #006A61; font-size: 20px; }
.file-name { font-size: 14px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.file-meta { font-family: 'Space Mono', monospace; font-size: 12px; color: var(--text-2); }

.mono-box {
  background: #FFFFFF; border: 1px solid var(--outline); border-radius: 8px;
  padding: 8px 12px; font-family: 'Space Mono', monospace; font-size: 12px; color: var(--text-2);
  margin-top: 8px;
}
.sb-foot { border-top: 1px solid var(--outline); padding-top: 12px; margin-top: 24px; font-size: 12px; color: var(--text-2); }
.sb-foot p { margin: 0 0 4px; }

/* Buttons */
.stButton > button {
  font-weight: 500; font-size: 14px; border-radius: 4px; border: 1px solid var(--outline);
  background: #FFFFFF; color: var(--text); box-shadow: none;
  transition: background-color 120ms ease-out, border-color 120ms ease-out;
}
.stButton > button:hover { background: var(--surface-high); color: var(--text); border-color: var(--outline); }
.stButton > button:focus:not(:active) { border-color: var(--primary); box-shadow: 0 0 0 2px rgba(0, 55, 176, 0.2); }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--primary); color: #FFFFFF; border: none;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: var(--primary-2); color: #FFFFFF;
}
.stButton > button:disabled { opacity: 0.5; }
.st-key-sb-actions .stButton > button { width: 100%; }
[class*="st-key-rm-"] .stButton > button {
  min-height: 0; padding: 4px 8px; border: none; background: transparent; color: var(--text-2);
}
[class*="st-key-rm-"] .stButton > button:hover { background: var(--error-c); color: var(--error); }

/* Suggestion chips */
.st-key-chips .stButton > button { border-radius: 999px; padding: 6px 16px; font-size: 14px; }
.st-key-chips .stButton > button:hover { border-color: var(--primary); }

/* Hero */
.hero-row { display: flex; align-items: center; gap: 12px; margin-top: 8px; }
.hero-row h1 {
  font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 36px; line-height: 44px;
  letter-spacing: -0.75px; margin: 0; color: var(--text);
}
.hero-sub { font-size: 15px; line-height: 24px; color: var(--text-2); margin: 4px 0 0; }

/* Metric cards */
.metric {
  background: #FFFFFF; border: 1px solid var(--outline); border-radius: 12px; padding: 16px;
  display: flex; flex-direction: column; gap: 4px; min-height: 96px; box-sizing: border-box;
}
.metric-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.metric-label { font-size: 12px; font-weight: 500; color: var(--text-2); letter-spacing: 0.2px; }
.metric .material-symbols-outlined { font-size: 20px; color: var(--primary); }
.metric-value { font-family: 'Space Mono', monospace; font-size: 14px; color: var(--text); }

/* Chat */
[data-testid="stChatMessage"] { background: transparent; padding: 0; }
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
  background: #FFFFFF; border: 1px solid var(--outline); border-radius: 12px; padding: 24px; margin-bottom: 16px;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--surface-low); border-radius: 12px; padding: 12px 16px; margin-bottom: 16px;
}
[data-testid="chatAvatarIcon-user"] { background: var(--primary) !important; color: #FFFFFF !important; border-radius: 8px; }
[data-testid="chatAvatarIcon-assistant"] { background: var(--secondary-c) !important; color: var(--on-secondary-c) !important; border-radius: 8px; }

.ans-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.ans-title { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 15px; }
.ans-ico {
  width: 32px; height: 32px; border-radius: 8px; background: var(--secondary-c);
  color: var(--on-secondary-c); display: inline-flex; align-items: center; justify-content: center;
}
.meta { font-family: 'Space Mono', monospace; font-size: 12px; color: var(--text-2); }
.cite-badge {
  display: inline-flex; align-items: center; justify-content: center; padding: 0 8px;
  border-radius: 999px; background: var(--secondary-c); color: var(--on-secondary-c);
  font-family: 'Space Mono', monospace; font-size: 12px; line-height: 20px; vertical-align: middle;
}

/* Sources */
[data-testid="stExpander"] { border: none !important; background: transparent; margin-top: 12px; }
[data-testid="stExpander"] details { border: none !important; border-top: 1px solid var(--outline) !important; border-radius: 0; background: transparent; }
[data-testid="stExpander"] summary { color: var(--primary); font-weight: 600; font-size: 14px; padding: 10px 0; }
[data-testid="stExpander"] summary p { color: var(--primary); font-weight: 600; }
.src-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; }
.src { background: var(--surface-low); border-radius: 12px; padding: 12px 16px; display: flex; flex-direction: column; gap: 6px; }
.src-head { display: flex; justify-content: space-between; gap: 8px; }
.src-page { font-family: 'Space Mono', monospace; font-size: 12px; color: #006A61; }
.src-file { font-size: 12px; color: var(--text-2); text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.src-text { font-size: 12px; line-height: 18px; color: var(--text); margin: 0; }

/* Bottom bar / chat input */
[data-testid="stBottom"] { background: var(--bg); border-top: 1px solid var(--outline); }
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] {
  border: 1px solid var(--outline) !important; border-radius: 12px !important;
  background: #FFFFFF; box-shadow: none;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--primary) !important; box-shadow: 0 0 0 1px var(--primary); }
[data-testid="stChatInput"] textarea { font-size: 14px; }
[data-testid="stChatInputSubmitButton"] { background: var(--primary) !important; color: #FFFFFF !important; border-radius: 8px; }

/* Slider accent */
[data-testid="stSlider"] [role="slider"] { background-color: var(--primary) !important; border-color: var(--primary) !important; }
[data-testid="stSliderThumbValue"] { color: var(--primary); font-family: 'Space Mono', monospace; }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful and reliable AI assistant.

Follow these instructions:
1. Use only the provided context to answer the question.
2. Do not use external knowledge or make assumptions.
3. If the context contains partial information, answer only the parts supported by the context.
4. If the answer is not available in the context, say: "I don't know based on the provided context."
5. Keep answers clear, accurate, and relevant.
6. Use headings and bullet points when appropriate.
7. After each claim, cite the passage it came from using its number, such as [1] or [2].

CONTEXT:
{context}
"""),
    ("human", """QUESTION:
{question}

Answer in Markdown format."""),
])


# ---------- Cached resources ----------
@st.cache_resource(show_spinner="Loading embedding model…")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource
def get_llm():
    return ChatGroq(model=LLM_MODEL, temperature=0.5)


def get_vectorstore():
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())


# ---------- Index helpers ----------
def index_pdf(uploaded_file) -> int:
    """Load, split, embed and store one PDF. Re-indexing the same file replaces its old chunks."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    try:
        pages = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    for page in pages:
        page.metadata["source"] = uploaded_file.name

    chunks = SPLITTER.split_documents(pages)

    vs = get_vectorstore()
    existing = vs.get(where={"source": uploaded_file.name})
    if existing["ids"]:
        vs.delete(ids=existing["ids"])
    vs.add_documents(chunks)
    return len(chunks)


def remove_source(name: str):
    vs = get_vectorstore()
    ids = vs.get(where={"source": name})["ids"]
    if ids:
        vs.delete(ids=ids)


def clear_all():
    try:
        get_vectorstore().delete_collection()
    except Exception:
        pass


def get_index_stats():
    data = get_vectorstore().get(include=["metadatas"])
    metas = [(m or {}) for m in data["metadatas"]]
    chunk_count = len(data["ids"])
    file_counts = Counter(m.get("source", "unknown") for m in metas)
    return chunk_count, file_counts


# ---------- Answer helpers ----------
def doc_location(doc):
    file = os.path.basename(str(doc.metadata.get("source", "document")))
    page = doc.metadata.get("page")
    return file, (page + 1 if isinstance(page, int) else None)


def format_context(docs):
    if not docs:
        return "No relevant context was retrieved."
    parts = []
    for i, d in enumerate(docs, 1):
        file, page = doc_location(d)
        parts.append(f"[{i}] (File: {file}, Page: {page})\n{d.page_content}")
    return "\n\n".join(parts)


def build_sources(docs):
    out = []
    for d in docs:
        file, page = doc_location(d)
        out.append({
            "file": file,
            "page": page,
            "snippet": d.page_content[:180].replace("\n", " "),
        })
    return out


def stream_answer(question, docs):
    prompt_value = PROMPT.invoke({"context": format_context(docs), "question": question})
    for chunk in get_llm().stream(prompt_value):
        if chunk.content:
            yield chunk.content


def render_sources(sources):
    if not sources:
        return
    cards = ""
    for i, s in enumerate(sources, 1):
        page_label = f"[{i}] Page {s['page']}" if s["page"] else f"[{i}]"
        cards += (
            '<div class="src">'
            f'<div class="src-head"><span class="src-page">{page_label}</span>'
            f'<span class="src-file">{html.escape(s["file"])}</span></div>'
            f'<p class="src-text">{html.escape(s["snippet"])}…</p>'
            "</div>"
        )
    with st.expander(f"Sources ({len(sources)} retrieved chunks)", expanded=True):
        st.markdown(f'<div class="src-grid">{cards}</div>', unsafe_allow_html=True)


def render_answer(answer, sources, k, elapsed):
    st.markdown(
        '<div class="ans-head">'
        '<div class="ans-title"><span class="ans-ico material-symbols-outlined">auto_awesome</span>DocMind Answer</div>'
        f'<span class="meta">k={k} • {elapsed:.1f}s</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    badged = CITE_RE.sub(r'<span class="cite-badge">[\1]</span>', answer)
    st.markdown(badged, unsafe_allow_html=True)
    render_sources(sources)


def metric_html(label, icon, value):
    return (
        '<div class="metric">'
        f'<div class="metric-head"><span class="metric-label">{label}</span>'
        f'<span class="material-symbols-outlined">{icon}</span></div>'
        f'<div class="metric-value">{html.escape(value)}</div>'
        "</div>"
    )


# ---------- Session state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("pending", None)

if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"))

vs = get_vectorstore()
chunk_count, file_counts = get_index_stats()
has_docs = chunk_count > 0
n_docs = len(file_counts)
top_k_default = 4

# ---------- Sidebar ----------
with st.sidebar:
    pill_cls = "" if n_docs else "muted"
    st.markdown(
        '<div class="section-head">'
        '<div class="section-left"><span class="material-symbols-outlined">description</span>'
        '<h2>Knowledge base</h2></div>'
        f'<span class="pill {pill_cls}">{n_docs} PDFs</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    uploads = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    with st.container(key="sb-actions"):
        c1, c2 = st.columns(2)
        if c1.button("Index", type="primary", disabled=not uploads):
            with st.spinner("Splitting, embedding & storing…"):
                total = sum(index_pdf(f) for f in uploads)
            st.session_state.uploader_key += 1
            st.session_state.flash = f"Indexed {total} chunks from {len(uploads)} PDF(s)."
            st.rerun()
        if c2.button("Clear"):
            clear_all()
            st.session_state.messages = []
            st.session_state.flash = "Knowledge base cleared."
            st.rerun()

    for i, (name, n) in enumerate(file_counts.items()):
        col_a, col_b = st.columns([6, 1], vertical_alignment="center")
        col_a.markdown(
            '<div class="file-card"><span class="material-symbols-outlined">picture_as_pdf</span>'
            '<div style="min-width:0">'
            f'<div class="file-name">{html.escape(name)}</div>'
            f'<div class="file-meta">{n} chunks</div></div></div>',
            unsafe_allow_html=True,
        )
        with col_b.container(key=f"rm-{i}"):
            if st.button(":material/close:", key=f"rmbtn-{i}", help=f"Remove {name}"):
                remove_source(name)
                st.session_state.flash = f"Removed {name}."
                st.rerun()

    st.markdown(
        '<div class="section-head" style="margin-top:24px">'
        '<div class="section-left"><span class="material-symbols-outlined">tune</span>'
        '<h2>Retrieval</h2></div></div>',
        unsafe_allow_html=True,
    )
    top_k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=top_k_default)
    fetch_k = max(10, top_k * 2)
    st.markdown(f'<div class="mono-box">MMR • fetch_k={fetch_k} • λ=0.5</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="sb-foot"><p>Embeddings: all-MiniLM-L6-v2</p>'
        "<p>Vector DB: ChromaDB • LLM: Groq</p></div>",
        unsafe_allow_html=True,
    )

# ---------- Main ----------
st.markdown(
    '<div class="hero-row"><h1>DocMind</h1>'
    f'<span class="pill {"" if has_docs else "muted"}">{"Ready" if has_docs else "No documents"}</span></div>'
    '<p class="hero-sub">Ask your documents anything — grounded answers, streamed in real time.</p>',
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.markdown(metric_html("Chunks indexed", "dataset", str(chunk_count)), unsafe_allow_html=True)
m2.markdown(metric_html("Embedding model", "hub", "MiniLM-L6-v2"), unsafe_allow_html=True)
m3.markdown(metric_html("LLM", "bolt", "gpt-oss-120b"), unsafe_allow_html=True)

if not has_docs:
    st.info("Upload a PDF in the sidebar and click **Index** to get started.")

# Chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            render_answer(msg["content"], msg["sources"], msg["k"], msg["elapsed"])

# Chip click or typed question
def _set_pending(text):
    st.session_state.pending = text


question = st.chat_input("Ask a question about your documents...", disabled=not has_docs)
question = question or st.session_state.pop("pending", None)

if question and has_docs:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        try:
            t0 = time.perf_counter()
            retriever = vs.as_retriever(
                search_type="mmr",
                search_kwargs={"k": top_k, "fetch_k": fetch_k, "lambda_mult": 0.5},
            )
            docs = retriever.invoke(question)

            placeholder = st.empty()
            answer = ""
            for piece in stream_answer(question, docs):
                answer += piece
                placeholder.markdown(answer)
            placeholder.empty()

            elapsed = time.perf_counter() - t0
            sources = build_sources(docs)
            render_answer(answer, sources, top_k, elapsed)
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "k": top_k,
                "elapsed": elapsed,
            })
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# Suggestion chips
if has_docs:
    with st.container(key="chips"):
        c1, c2 = st.columns(2)
        c1.button(SUGGESTIONS[0], on_click=_set_pending, args=(SUGGESTIONS[0],), key="chip-0")
        c2.button(SUGGESTIONS[1], on_click=_set_pending, args=(SUGGESTIONS[1],), key="chip-1")