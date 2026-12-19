# Session 3 — Vector Retrieval (FAISS & ChromaDB)

This session moves from plain NumPy cosine similarity to dedicated vector stores (`FAISS` and `ChromaDB`), adds metadata-filtered retrieval, and benchmarks retrieval accuracy and query latency across all three approaches.

## Tasks

- **Task 3 (`Task_3/`)**: Built a FAISS `IndexFlatIP` index from `handbook_chunks.json` and `handbook_embeddings.npy`, saved `handbook.faiss`, and tested top-3 search on 3 queries.
- **Task 4 (`Task_4/`)**: Built a persistent ChromaDB collection `'handbook'` under `handbook_chroma/` with string IDs, document text, embeddings, and `section` metadata, and tested `query_embeddings`.
- **Task 2 (`Task_2/`)**: Implemented `retrieve(question, k=3, section=None)` using ChromaDB with optional `where={'section': name}` filtering, ran 3 unfiltered and 2 section-filtered queries, and saved `retrieval_samples.json`.
- **Task 1 (`Task_1/`)**: Created `retrieval_questions.csv` (10 handbook questions with `gold_keyword`) and ran `benchmark_retrieval.py` to compare Top-3 hit counts and total query times across FAISS, ChromaDB, and NumPy dot product (`retrieval_comparison.csv`).
