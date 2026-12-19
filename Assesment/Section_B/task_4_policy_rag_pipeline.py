"""Section B - Task 4: RAG-Powered Food Delivery Policy Q&A Pipeline."""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

POLICY_TEXT = """
Delivery Windows and Dispatch Standards
Our platform operates standard delivery windows between 7:00 AM and 11:30 PM across all active city zones. Most restaurant orders are dispatched within 15 minutes of confirmation and delivered within 30 to 45 minutes under normal traffic conditions. During peak dinner hours from 7:30 PM to 9:30 PM or severe weather alerts, estimated arrival times may extend by 15 to 20 minutes, and live ETA updates are displayed in the tracking screen. If a rider is delayed more than 25 minutes past the maximum promised window, customers automatically receive a priority delay voucher worth Rs 75 valid for 14 days.

Refund Rules for Missing, Wrong, or Damaged Items
Customers reporting a missing item, wrong dish, or spilled packaging within 2 hours of marked delivery are eligible for an instant refund or free replacement. For missing items, the exact item price plus proportional GST and packaging charges are credited back automatically once the photo verification check passes. When a completely wrong order is delivered, a full refund of the order total is approved and the customer does not need to return the incorrect package. Refunds to UPI wallets settle within 2 hours, whereas credit card, debit card, and net-banking refunds settle within 3 to 5 business days. Claims raised after 24 hours of delivery require manual supervisor review and supporting receipt evidence.

Order Cancellation and Modification Policy
Customers may cancel an order free of charge within 120 seconds of placing it, provided the partner kitchen has not yet clicked Accept and Begin Prep. Once preparation starts, a cancellation fee equal to 50 percent of the food subtotal applies to compensate the restaurant for ingredients already cooked, unless the delay exceeds 45 minutes past the promised dispatch time. If the restaurant cancels an order due to stock-out or kitchen closure, 100 percent of the paid amount—including delivery and platform fees—is refunded immediately along with an apology credit of Rs 50. Address changes after rider pickup are allowed only within a 1.5-kilometer radius of the original drop pin.
""".strip()


def chunk_words(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """Split text into overlapping chunks of ~chunk_size words with overlap."""
    words = text.split()
    stride = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


chunks = chunk_words(POLICY_TEXT, chunk_size=100, overlap=20)
model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = np.asarray(model.encode(chunks), dtype="float32")
index = faiss.IndexFlatL2(chunk_embeddings.shape[1])
index.add(chunk_embeddings)


def retrieve(query: str, k: int = 3) -> list[str]:
    """Retrieve the top-k most relevant policy chunk strings from FAISS."""
    q_emb = np.asarray(model.encode([query]), dtype="float32")
    _, indices = index.search(q_emb, min(k, index.ntotal))
    return [chunks[idx] for idx in indices[0] if idx != -1]


def build_rag_prompt(query: str, retrieved_chunks: list[str]) -> str:
    """
    Construct prompt in order:
    system role instruction > numbered context blocks > user question > strict grounding rule.
    """
    system_role = (
        "System Role: You are a helpful food delivery policy assistant."
    )
    context_blocks = "\n\n".join(
        f"[{i}] {chunk}" for i, chunk in enumerate(retrieved_chunks, start=1)
    )
    grounding_rule = (
        "Instruction: Answer ONLY using the provided context blocks above. "
        "If the answer is not present in the context, say 'I don't know'."
    )
    return (
        f"{system_role}\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"User Question: {query}\n\n"
        f"{grounding_rule}"
    )


def main() -> None:
    print("=== Section B - Task 4: RAG-Powered Food Delivery Policy Q&A Pipeline ===\n")
    print(f"Policy word count: {len(POLICY_TEXT.split())} words")
    print(f"Total chunks (chunk_size=100, overlap=20): {len(chunks)}\n")

    question = "What is the refund policy for missing items?"
    top_chunks = retrieve(question, k=3)
    assembled_prompt = build_rag_prompt(question, top_chunks)
    simulated_answer = (
        "Simulated Answer: If you report a missing item within 2 hours of delivery and photo "
        "verification passes, you receive an instant refund (or free replacement) covering the "
        "exact item price plus proportional GST and packaging charges. UPI wallet refunds settle "
        "within 2 hours, and card or net-banking refunds settle in 3 to 5 business days."
    )

    print("--- Retrieved Chunks (Top 3) ---")
    for i, c in enumerate(top_chunks, start=1):
        print(f"Chunk {i}: {c}\n")

    print("--- Assembled RAG Prompt ---")
    print(assembled_prompt)
    print("\n--- Simulated Placeholder Output ---")
    print(simulated_answer)


if __name__ == "__main__":
    main()
