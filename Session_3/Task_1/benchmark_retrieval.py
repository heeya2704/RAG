"""Benchmark Top-3 retrieval hit rate and query latency across NumPy, FAISS, and ChromaDB."""

import csv
import json
import time
from pathlib import Path

import chromadb
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
SESSION3_DIR = BASE_DIR.parent
PROJECT_ROOT = SESSION3_DIR.parent

QUESTIONS_CSV = BASE_DIR / "retrieval_questions.csv"
COMPARISON_CSV = BASE_DIR / "retrieval_comparison.csv"
CHUNKS_PATH = PROJECT_ROOT / "Session_2" / "Task_1" / "handbook_chunks.json"
EMB_PATH = PROJECT_ROOT / "Session_2" / "Task_2" / "handbook_embeddings.npy"
FAISS_PATH = SESSION3_DIR / "Task_3" / "handbook.faiss"
CHROMA_DIR = SESSION3_DIR / "Task_4" / "handbook_chroma"


def contains_keyword(texts: list[str], keyword: str) -> bool:
    """Return True if any retrieved chunk text contains the gold keyword (case-insensitive)."""
    kw = keyword.lower()
    return any(kw in t.lower() for t in texts)


def main() -> None:
    with QUESTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    chunk_texts = [c["text"] for c in chunks]

    embeddings = np.load(EMB_PATH).astype("float32")
    faiss_index = faiss.read_index(str(FAISS_PATH))
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_col = chroma_client.get_or_create_collection(name="handbook")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    q_texts = [row["question"] for row in questions]
    q_embs = np.asarray(
        model.encode(q_texts, normalize_embeddings=True), dtype="float32"
    )

    # 1. Plain NumPy dot-product search
    t0 = time.perf_counter()
    numpy_hits = 0
    for i, row in enumerate(questions):
        scores = embeddings @ q_embs[i]
        top_idx = np.argsort(scores)[::-1][:3]
        top_docs = [chunk_texts[idx] for idx in top_idx]
        if contains_keyword(top_docs, row["gold_keyword"]):
            numpy_hits += 1
    numpy_ms = (time.perf_counter() - t0) * 1000.0

    # 2. FAISS IndexFlatIP search
    t0 = time.perf_counter()
    faiss_hits = 0
    for i, row in enumerate(questions):
        _, indices = faiss_index.search(q_embs[i : i + 1], 3)
        top_docs = [chunk_texts[idx] for idx in indices[0]]
        if contains_keyword(top_docs, row["gold_keyword"]):
            faiss_hits += 1
    faiss_ms = (time.perf_counter() - t0) * 1000.0

    # 3. ChromaDB search
    t0 = time.perf_counter()
    chroma_hits = 0
    for i, row in enumerate(questions):
        res = chroma_col.query(
            query_embeddings=[q_embs[i].tolist()],
            n_results=3,
            include=["documents"],
        )
        top_docs = res["documents"][0]
        if contains_keyword(top_docs, row["gold_keyword"]):
            chroma_hits += 1
    chroma_ms = (time.perf_counter() - t0) * 1000.0

    n = len(questions)
    rows = [
        {
            "method": "NumPy Dot Product",
            "top3_hits": numpy_hits,
            "total_questions": n,
            "total_time_ms": round(numpy_ms, 3),
            "avg_query_ms": round(numpy_ms / n, 3),
        },
        {
            "method": "FAISS IndexFlatIP",
            "top3_hits": faiss_hits,
            "total_questions": n,
            "total_time_ms": round(faiss_ms, 3),
            "avg_query_ms": round(faiss_ms / n, 3),
        },
        {
            "method": "ChromaDB",
            "top3_hits": chroma_hits,
            "total_questions": n,
            "total_time_ms": round(chroma_ms, 3),
            "avg_query_ms": round(chroma_ms / n, 3),
        },
    ]

    with COMPARISON_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "top3_hits",
                "total_questions",
                "total_time_ms",
                "avg_query_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"{r['method']:20s} | Hits: {r['top3_hits']}/{r['total_questions']} | "
            f"Total: {r['total_time_ms']:.3f} ms | Avg: {r['avg_query_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
