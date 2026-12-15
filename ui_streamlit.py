"""Streamlit interface for the Enterprise Knowledge Assistant.

Kept deliberately thin: it renders state and calls ``RAGPipeline``. No
retrieval, prompting or access-control logic lives here, so the same pipeline
can sit behind a FastAPI service without change.

Run:  streamlit run ui_streamlit.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from app import monitoring
from app.auth import ACL_CHOICES, USERS, get_user
from app.corpus import sample_specs
from app.embeddings import LAST_EMBEDDER_ERROR
from app.config import SETTINGS
from app.ingest import IngestError
from app.rag import RAGPipeline

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = get_pipeline()

if "history" not in st.session_state:
    st.session_state.history = []
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Knowledge Assistant")

    st.subheader("Signed in as")
    username = st.selectbox(
        "User", list(USERS.keys()), format_func=lambda u: USERS[u].display_name, label_visibility="collapsed"
    )
    user = get_user(username)
    st.caption("Role **{0}** · clearances: {1}".format(user.role, ", ".join(sorted(user.clearances))))

    st.divider()
    st.subheader("Knowledge base")
    stats = pipeline.store.stats()
    if stats:
        for row in stats:
            st.caption("**{0}** · {1} chunks · `{2}`".format(row["filename"], row["chunks"], row["acl"]))
    else:
        st.caption("_Empty — load the sample corpus or upload a document._")

    if st.button("Load sample corpus", use_container_width=True):
        specs = sample_specs()
        if not specs:
            st.error("No samples found. Run: python scripts/make_samples.py")
        else:
            with st.spinner("Indexing..."):
                pipeline.rebuild_from(specs)
            st.success("Indexed {0} documents".format(len(specs)))
            st.rerun()

    if st.button("Clear index", use_container_width=True):
        pipeline.store.clear()
        pipeline.store.persist()
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.subheader("Upload")
    uploaded = st.file_uploader(
        "PDF, DOCX or TXT", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    acl = st.selectbox(
        "Who may read this?", list(ACL_CHOICES.keys()), index=1, format_func=lambda a: ACL_CHOICES[a]
    )
    if uploaded and st.button("Index uploaded files", type="primary", use_container_width=True):
        for item in uploaded:
            suffix = Path(item.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(item.getbuffer())
                tmp_path = Path(tmp.name)
            # Preserve the real filename for citations, not the temp name.
            target = tmp_path.parent / item.name
            try:
                tmp_path.replace(target)
                result = pipeline.ingest_file(target, acl)
                st.success("{0}: {1} chunks".format(result.filename, result.chunks))
            except IngestError as exc:
                st.error(str(exc))
            except Exception as exc:  # unexpected: log, don't crash the app
                monitoring.log_error(where="upload", message=str(exc))
                st.error("Unexpected error indexing {0}: {1}".format(item.name, exc))
            finally:
                for candidate in (target, tmp_path):
                    try:
                        candidate.unlink()
                    except OSError:
                        pass
        st.rerun()

    st.divider()
    st.caption("Embedder: **{0}**".format(pipeline.embedder.name))
    if LAST_EMBEDDER_ERROR:
        st.warning("Semantic model unavailable, using lexical fallback.\n\n`{0}`".format(LAST_EMBEDDER_ERROR))
    st.caption("LLM: **{0}**".format(SETTINGS.llm_model if SETTINGS.has_llm else "none (extractive mode)"))
    if not SETTINGS.has_llm:
        st.info("Set `GOOGLE_API_KEY` in `.env` for generated answers.")

# -------------------------------------------------------------- main panel
st.title("Enterprise AI Knowledge Assistant")
st.caption(
    "Answers are generated only from indexed documents you are cleared to read. "
    "If the documents do not contain the answer, the assistant says so."
)

tab_chat, tab_monitor = st.tabs(["Ask", "Monitoring"])

with tab_chat:
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                answer = pipeline.answer(question, user, st.session_state.history[:-1])
            st.markdown(answer.text)
            st.session_state.last_answer = answer
            st.session_state.history.append({"role": "assistant", "content": answer.text})

            if answer.citations:
                st.markdown("**Sources**")
                for citation in answer.citations:
                    with st.expander("{0} {1}  ·  score {2:.3f}".format(
                            citation.get("marker", ""), citation["citation"], citation["score"])):
                        st.text(citation["text"])

            bits = ["{0:.0f} ms".format(answer.latency_ms), answer.provider]
            if answer.usage.get("total_tokens"):
                bits.append("{0} tokens".format(answer.usage["total_tokens"]))
            if answer.candidates_before_acl:
                bits.append("{0} chunks searched".format(answer.candidates_before_acl))
            st.caption(" · ".join(str(b) for b in bits))
            if answer.error:
                st.warning(answer.error)

    if st.session_state.last_answer is not None:
        st.divider()
        col_a, col_b, _ = st.columns([1, 1, 6])
        last = st.session_state.last_answer
        if col_a.button("👍 Helpful"):
            monitoring.log_feedback(user=user.username, question=last.question, helpful=True)
            st.toast("Thanks — logged.")
        if col_b.button("👎 Not helpful"):
            monitoring.log_feedback(user=user.username, question=last.question, helpful=False)
            st.toast("Thanks — logged.")

with tab_monitor:
    st.subheader("Recent events")
    events = monitoring.read_events(100)
    if not events:
        st.caption("_No events yet._")
    else:
        queries = [e for e in events if e.get("event") == "query"]
        if queries:
            col1, col2, col3 = st.columns(3)
            col1.metric("Queries", len(queries))
            col2.metric("Median latency", "{0:.0f} ms".format(
                sorted(q["latency_ms"] for q in queries)[len(queries) // 2]))
            col3.metric("Abstention rate", "{0:.0%}".format(
                sum(1 for q in queries if q.get("abstained")) / len(queries)))
        st.dataframe(list(reversed(events)), use_container_width=True, height=420)
