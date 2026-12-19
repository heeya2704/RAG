# Session 1 — Introduction to RAG

This session demonstrates why LLMs hallucinate or fail on private/fresh facts without context, how prompt engineering alone enforces honesty ("Not sure"), and how simple keyword retrieval (RAG) enables accurate, live-updatable answers.

## Tasks

- **Task 1 (`Task_1/`)**: Created `kirana_offers.txt` (15 fictional one-line facts for *Narmada Super Kirana*) and `kirana_questions.csv` (8 questions with single-word/number expected answers). Ran `rag_intro.ipynb` with no context at `temperature=0` and saved `plain_answers.csv`.
- **Task 2 (`Task_2/`)**: Implemented a pure-Python word-overlap retriever (lowercase, 20 stop words, top-2 lines, no embeddings/vector DB) in `rag_intro.ipynb`, saved `rag_answers.csv`, and verified live price-update behavior without code edits.
- **Task 3 (`Task_3/`)**: Built a prompt-engineering-only pipeline (role, fixed answer format, 2 worked examples on unrelated facts, and `'say Not sure if you do not know'` rule, without `kirana_offers.txt`) and saved `pe_answers.csv`.
- **Task 4 (`Task_4/`)**: Built the evaluation scorecard in `rag_intro.ipynb` (case-insensitive substring match against expected answers), printed the results table, and saved `rag_scorecard.csv`.
