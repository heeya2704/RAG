"""Section D (Step 1) — Original AI-Generated Refund Policy RAG Script (Before Debugging)."""

from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

POLICY_FILE = Path(__file__).resolve().parent / "refund_policy.txt"

text = POLICY_FILE.read_text(encoding="utf-8")

# Issue 1: Fixed-size word slice can split mid-sentence and break policy rules across chunks
words = text.split()
chunk_size = 25
chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = np.asarray(model.encode(chunks), dtype="float32")
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

print("Refund Policy RAG Assistant (type 'quit' to exit)")
while True:
    user_question = input("\nAsk a question: ")
    # Issue 2: No .strip().lower(), so ' quit ' or 'Quit' fails to exit
    if user_question == "quit":
        print("Goodbye!")
        break

    q_vec = np.asarray(model.encode([user_question]), dtype="float32")
    # Issue 3: Assumes index always has >= 2 chunks; returns -1 index when index has 1 chunk
    _, indices = index.search(q_vec, 2)
    retrieved = [chunks[i] for i in indices[0]]

    context = "\n".join(retrieved)
    # Issue 4: Missing explicit instruction to answer ONLY from context or say 'I don't know'
    prompt = (
        "You are a food delivery assistant.\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_question}\n"
        "Answer:"
    )

    print("\n[Retrieved Chunks]")
    for c in retrieved:
        print("-", c)
    print("\n[Assembled Prompt]")
    print(prompt)
    print("\n[Simulated Answer]")
    print("Placeholder Answer: Refunds are processed back to your original payment method.")
