"""Section B - Task 3: Semantic Search Over Restaurant FAQs using FAISS IndexFlatL2."""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

FAQS = [
    "Delivery Time: Standard food orders are delivered within 30 to 45 minutes depending on restaurant distance and traffic.",
    "Order Cancellation: Orders can be cancelled without penalty within 2 minutes of placement before the restaurant starts cooking.",
    "Refund Policy: Full or partial refunds are issued to the original payment method within 3 to 5 business days for verified missing or damaged items.",
    "Item Substitution: You can request a dish swap or ingredient modification by calling the restaurant partner before kitchen preparation begins.",
    "Contact Support: Reach our 24/7 customer care desk via in-app live chat or by calling the toll-free helpline 1800-555-0199.",
    "Packaging & Hygiene: All partner kitchens seal meal containers with tamper-evident strips before handing them to delivery riders.",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
faq_embeddings = np.asarray(model.encode(FAQS), dtype="float32")

index = faiss.IndexFlatL2(faq_embeddings.shape[1])
index.add(faq_embeddings)


def search_faq(query: str, k: int = 2) -> list[tuple[str, float]]:
    """Encode query, search FAISS IndexFlatL2, and return top-k (faq_text, l2_distance) pairs."""
    query_vec = np.asarray(model.encode([query]), dtype="float32")
    distances, indices = index.search(query_vec, k)
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx != -1:
            results.append((FAQS[idx], float(dist)))
    return results


def main() -> None:
    print("=== Section B - Task 3: Semantic Search Over Restaurant FAQs ===\n")
    print(f"Total FAQs: {len(FAQS)} | FAISS index size (ntotal): {index.ntotal}")
    assert index.ntotal == len(FAQS)

    test_queries = [
        "How do I get money back?",
        "Can I swap a dish after placing my order?",
        "How do I speak to someone at helpdesk?",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        hits = search_faq(query, k=2)
        for rank, (faq_text, dist) in enumerate(hits, start=1):
            print(f"  Top {rank} (L2={dist:.4f}): {faq_text}")


if __name__ == "__main__":
    main()
