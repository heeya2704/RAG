"""Streamlit RAG chatbot app for Pragati Pinnacle Academy Student Handbook."""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

TASK3_DIR = Path(__file__).resolve().parents[1] / "Task_3"
sys.path.insert(0, str(TASK3_DIR))

from pdf_chatbot import MODEL_NAME, answer_question  # noqa: E402

LOG_PATH = Path(__file__).resolve().parent / "chat_log.csv"


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per Streamlit server process."""
    return SentenceTransformer(MODEL_NAME)


def append_chat_log(question: str, answer: str, pages: list[int]) -> None:
    """Append each question, answer, and cited source pages to chat_log.csv."""
    file_exists = LOG_PATH.exists() and LOG_PATH.stat().st_size > 0
    with LOG_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "question", "answer", "source_pages"]
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "question": question,
                "answer": answer,
                "source_pages": ",".join(str(p) for p in pages),
            }
        )


def main() -> None:
    st.set_page_config(page_title="Pragati Pinnacle Handbook Chatbot", page_icon="📘")
    st.title("Pragati Pinnacle Academy — Handbook Chatbot")
    st.caption("Ask any question about fees, timings, attendance, tests, holidays, refunds, or doubt classes.")

    embedder = load_embedding_model()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("pages"):
                pages_text = ", ".join(f"Page {p}" for p in msg["pages"])
                st.caption(f"Source pages: {pages_text}")

    if prompt := st.chat_input("Ask a question from the student handbook..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching handbook..."):
                result = answer_question(prompt, embedder=embedder)
            answer = result["answer"]
            pages = result["pages"]

            st.markdown(answer)
            if pages:
                pages_text = ", ".join(f"Page {p}" for p in pages)
                st.caption(f"Source pages: {pages_text}")
            else:
                st.caption("Source pages: None")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "pages": pages}
        )
        append_chat_log(prompt, answer, pages)


if __name__ == "__main__":
    main()
