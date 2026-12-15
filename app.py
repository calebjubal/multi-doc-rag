import io
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()
SAMPLES = Path(__file__).parent / "samples"
EXAMPLES = ["How many days can I work from home?", "What is the hotel limit per night?",
            "Can I bring my dog to the office?"]

st.set_page_config(page_title="Ask your documents", layout="centered")
st.title("Ask your documents")


@st.cache_resource(show_spinner="Loading the search model...")
def embedder():
    return rag.load_embedder()


@st.cache_resource(show_spinner="Reading documents...", max_entries=5)
def build_index(files):
    passages, skipped = [], []
    for name, data in files:
        try:
            passages += rag.read_file(name, io.BytesIO(data))
        except Exception as error:  # one unreadable file must not block the others
            skipped.append(f"{name}: {error}")
    return (rag.Index(passages, embedder()) if passages else None), len(passages), skipped


def show_sources(sources):
    if sources:
        with st.expander("Sources: " + "; ".join(dict.fromkeys(p.source for _, p in sources))):
            for n, p in sources:
                st.markdown(f"**[{n}] {p.source}**")
                st.text(p.text)


with st.sidebar:
    st.subheader("Documents")
    uploads = st.file_uploader("PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads:
        files = tuple((u.name, u.getvalue()) for u in uploads)
    else:
        files = tuple((p.name, p.read_bytes()) for p in sorted(SAMPLES.glob("*.pdf")))
        st.caption("Using two sample policies from a fictional company.")
    index, count, skipped = build_index(files)
    for message in skipped:
        st.warning(f"Skipped {message}")
    st.caption(f"{len(files) - len(skipped)} documents, {count} passages")
    if not rag.has_llm():
        st.info("No AI key set, so answers are the matching passages, word for word.")
    if st.button("Clear chat"):
        st.session_state.pop("chat", None)

if index is None:
    st.error("None of these files contain readable text.")
    st.stop()
if st.session_state.get("files") != files:  # a new set of documents starts a new chat
    st.session_state["files"], st.session_state["chat"] = files, []
chat = st.session_state.setdefault("chat", [])

picked = None
if not chat:
    st.write("Every answer shows the file and page it came from.")
    if not uploads:
        for example in EXAMPLES:
            if st.button(example):
                picked = example
for turn in chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        show_sources(turn.get("sources"))

question = st.chat_input("Ask a question") or picked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    # Short follow-ups ("and for managers?") only make sense with the question before them.
    previous = [t["content"] for t in chat if t["role"] == "user"][-1:]
    passages = index.search(question)
    if not passages and previous and len(question.split()) <= 5:
        passages = index.search(f"{previous[0]} {question}")
    with st.chat_message("assistant"):
        if not rag.has_llm():
            text = passages[0].text if passages else rag.NOT_FOUND
            sources = list(enumerate(passages[:1], 1))
        else:
            history = [{"role": t["role"], "content": t["content"]} for t in chat[-6:]]
            try:
                with st.spinner("Reading the passages..."):
                    text, sources = rag.answer(question, passages, history)
            except Exception as error:
                st.error(f"The AI provider returned an error ({type(error).__name__}). Check your key and model.")
                st.stop()
        st.markdown(text)
        show_sources(sources)
    chat += [{"role": "user", "content": question}, {"role": "assistant", "content": text, "sources": sources}]
