"""Section D (Step 2) — Debugged & Corrected Refund Policy RAG Script."""

import re
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

POLICY_FILE = Path(__file__).resolve().parent / "refund_policy.txt"


def split_into_sentence_chunks(text: str, max_words: int = 35) -> list[str]:
    """Group complete sentences into chunks up to max_words so sentences never split mid-way."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current and current_words + sent_words > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def main() -> None:
    print("=== Section D (Corrected) — Refund Policy RAG Assistant ===")
    text = POLICY_FILE.read_text(encoding="utf-8").strip()
    chunks = split_into_sentence_chunks(text, max_words=35)
    if not chunks:
        raise ValueError("Policy file is empty; cannot build FAISS index.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = np.asarray(model.encode(chunks), dtype="float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    print(f"Loaded {len(chunks)} sentence-aligned chunks. Type 'quit' to exit.")
    while True:
        try:
            raw_input = input("\nAsk a question: ")
        except EOFError:
            print("Goodbye!")
            break

        user_question = raw_input.strip()
        if user_question.lower() == "quit":
            print("Goodbye!")
            break
        if not user_question:
            print("Please enter a valid question (or type 'quit' to exit).")
            continue

        k = min(2, index.ntotal)
        q_vec = np.asarray(model.encode([user_question]), dtype="float32")
        _, indices = index.search(q_vec, k)
        retrieved = [chunks[i] for i in indices[0] if i != -1]

        context_blocks = "\n".join(f"[{n}] {c}" for n, c in enumerate(retrieved, start=1))
        prompt = (
            "System Role: You are a food delivery refund support assistant.\n\n"
            f"Context:\n{context_blocks}\n\n"
            f"Question: {user_question}\n\n"
            "Instruction: Answer ONLY using the provided context above. "
            "If the answer is not in the context, reply exactly 'I don't know.'."
        )

        print("\n[Retrieved Chunks]")
        for n, c in enumerate(retrieved, start=1):
            print(f"[{n}] {c}")
        print("\n[Assembled Prompt]")
        print(prompt)
        print("\n[Simulated Answer]")
        print(
            "Placeholder Answer: Missing-item claims filed within 2 hours qualify for a full "
            "item-level refund; UPI settles in 2 hours and cards in 3 to 5 business days."
        )


if __name__ == "__main__":
    main()
