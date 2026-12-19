"""Section C — Mini Capstone Project: Food Delivery Help Desk Chatbot (RAG-Powered Console App)."""

from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
POLICY_PATH = BASE_DIR / "delivery_policy.txt"
LOG_PATH = BASE_DIR / "session_log.txt"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

FEW_SHOT_BANK: list[dict[str, str]] = [
    {
        "text": "My dinner order arrived 50 minutes past the estimated time and the food was lukewarm.",
        "category": "Late Delivery",
    },
    {
        "text": "The rider kept circling two blocks away and delivered my lunch over an hour late.",
        "category": "Late Delivery",
    },
    {
        "text": "I ordered a vegetarian paneer wrap, but the box contained a chicken burger instead.",
        "category": "Wrong Item",
    },
    {
        "text": "The restaurant sent iced coffee instead of the masala chai listed on my receipt.",
        "category": "Wrong Item",
    },
    {
        "text": "Two samosas and the mango lassi I paid for were completely missing from the sealed bag.",
        "category": "Missing Item",
    },
    {
        "text": "Only the main curry arrived; the garlic naans were left out of the package.",
        "category": "Missing Item",
    },
    {
        "text": "The french fries were soggy, cold, and the pizza crust tasted burnt and stale.",
        "category": "Poor Quality",
    },
    {
        "text": "The soup container leaked inside the bag and the noodles smelled sour.",
        "category": "Poor Quality",
    },
]


def chunk_policy(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """Split policy text into overlapping word chunks without losing boundary context."""
    words = text.split()
    stride = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_rag_prompt(query: str, chunks: list[str]) -> str:
    """Construct a structured RAG prompt from system role, numbered chunks, and query."""
    context_block = "\n\n".join(f"[{i}] {chunk}" for i, chunk in enumerate(chunks, start=1))
    return (
        "System Role: You are a helpful, policy-compliant food delivery help desk agent.\n\n"
        f"Retrieved Policy Context:\n{context_block}\n\n"
        f"Customer Question: {query}\n\n"
        "Instruction: Answer strictly using the retrieved policy context above. "
        "If the answer is not present, reply with 'I don't know.' and offer human escalation."
    )


def build_few_shot_prompt(complaint_text: str) -> str:
    """Assemble the few-shot classification prompt using the example bank."""
    categories = "'Late Delivery', 'Wrong Item', 'Missing Item', 'Poor Quality'"
    lines = [
        f"Classify the customer complaint into one of: {categories}.",
        "",
    ]
    for item in FEW_SHOT_BANK:
        lines.append(f"Input: {item['text']}")
        lines.append(f"Output: {item['category']}")
        lines.append("")
    lines.append(f"Input: {complaint_text}")
    lines.append("Output:")
    return "\n".join(lines)


def log_interaction(mode: str, query_text: str, output_text: str) -> None:
    """Append a structured session interaction line to session_log.txt."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"[{ts}] MODE={mode}\n"
        f"QUERY: {query_text}\n"
        f"OUTPUT: {output_text}\n"
        + "-" * 60
        + "\n"
    )
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(entry)


def prompt_non_empty(prompt_label: str, error_msg: str) -> str:
    """Re-prompt until the user enters non-blank text."""
    while True:
        try:
            value = input(prompt_label).strip()
        except EOFError:
            raise
        if value:
            return value
        print(f"Error: {error_msg}")


def main() -> None:
    print("=== Section C — Mini Capstone: Food Delivery Help Desk Chatbot ===")
    policy_text = POLICY_PATH.read_text(encoding="utf-8").strip()
    word_count = len(policy_text.split())
    if word_count < 500:
        raise ValueError(f"Policy text must be at least 500 words (found {word_count}).")

    chunks = chunk_policy(policy_text, chunk_size=100, overlap=20)
    print(f"Loaded policy ({word_count} words) -> {len(chunks)} chunks. Loading embeddings...")

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    chunk_embs = np.asarray(embedder.encode(chunks, normalize_embeddings=True), dtype="float32")
    policy_index = faiss.IndexFlatL2(chunk_embs.shape[1])
    policy_index.add(chunk_embs)

    bank_texts = [ex["text"] for ex in FEW_SHOT_BANK]
    bank_embs = np.asarray(embedder.encode(bank_texts, normalize_embeddings=True), dtype="float32")
    bank_index = faiss.IndexFlatL2(bank_embs.shape[1])
    bank_index.add(bank_embs)

    rag_count = 0
    classify_count = 0

    while True:
        print("\nMenu:")
        print("  1. Ask a policy question via RAG")
        print("  2. Classify a complaint using few-shot prompting")
        print("  3. Exit")

        try:
            choice = input("Select an option (1/2/3): ").strip()
        except EOFError:
            choice = "3"

        if choice == "1":
            try:
                question = prompt_non_empty(
                    "Enter your policy question: ",
                    "Question cannot be empty. Please type a policy question.",
                )
            except EOFError:
                break

            q_emb = np.asarray(
                embedder.encode([question], normalize_embeddings=True), dtype="float32"
            )
            _, indices = policy_index.search(q_emb, min(3, policy_index.ntotal))
            top_chunks = [chunks[idx] for idx in indices[0] if idx != -1]
            rag_prompt = build_rag_prompt(question, top_chunks)

            print("\n--- Retrieved Context (Top 3 Chunks) ---")
            for idx, chunk in enumerate(top_chunks, start=1):
                print(f"[{idx}] {chunk}\n")

            print("--- Complete Assembled RAG Prompt ---")
            print(rag_prompt)

            rag_count += 1
            log_interaction(
                mode="RAG",
                query_text=question,
                output_text=f"Retrieved {len(top_chunks)} chunks; top_chunk='{top_chunks[0][:90]}...'",
            )

        elif choice == "2":
            try:
                complaint = prompt_non_empty(
                    "Enter the customer complaint text: ",
                    "Complaint text cannot be blank. Please enter the customer's complaint.",
                )
            except EOFError:
                break

            few_shot_prompt = build_few_shot_prompt(complaint)
            c_emb = np.asarray(
                embedder.encode([complaint], normalize_embeddings=True), dtype="float32"
            )
            distances, indices = bank_index.search(c_emb, 1)
            best_idx = int(indices[0][0])
            closest_example = FEW_SHOT_BANK[best_idx]
            predicted_category = closest_example["category"]

            print("\n--- Few-Shot Classification Prompt ---")
            print(few_shot_prompt)
            print("\n--- Classification Result ---")
            print(f"Predicted Category: {predicted_category}")
            print(
                f"Closest Matching Example (L2={distances[0][0]:.4f}): "
                f"'{closest_example['text']}' [{closest_example['category']}]"
            )

            classify_count += 1
            log_interaction(
                mode="Classify",
                query_text=complaint,
                output_text=f"Category={predicted_category} | Closest='{closest_example['text']}'",
            )

        elif choice == "3":
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

    print("\n=== Session Summary ===")
    print(f"Policy questions asked: {rag_count}")
    print(f"Complaints classified:  {classify_count}")
    print(f"Session log saved to:   {LOG_PATH}")


if __name__ == "__main__":
    main()
