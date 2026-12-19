# Session 2 — Chunking & Embeddings

This session covers authoring a structured 7-section coaching handbook (`class_handbook.txt`), splitting it cleanly by section with overlapping word windows, generating normalized local Hugging Face embeddings (`all-MiniLM-L6-v2`), and testing semantic retrieval using NumPy cosine similarity.

## Tasks

- **Task 4 (`Task_4/`)**: Authored `class_handbook.txt` (700–900 words across 7 headed sections with concrete numbers and dates) and verified word count and section headers in `chunking_embeddings.ipynb`.
- **Task 1 (`Task_1/`)**: Implemented `chunk_text(text, chunk_size, overlap)` in `chunking_embeddings.ipynb`, compared chunk counts for sizes 50, 100, and 200 (overlap 20), and saved the 100-word chunks to `handbook_chunks.json`.
- **Task 2 (`Task_2/`)**: Embedded all chunks with `all-MiniLM-L6-v2` (`normalize_embeddings=True`) and saved the `(N, 384)` matrix to `handbook_embeddings.npy`.
- **Task 3 (`Task_3/`)**: Evaluated 8 handbook questions (including 2 paraphrase queries) via NumPy dot product, printed Top-1 and Top-3 hit counts, and saved `similarity_report.csv`.
