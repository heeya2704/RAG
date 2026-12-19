# Section D — Exact Prompt Given to the AI Tool

```text
Write a Python 3 script that reads a plain-text food delivery refund policy file (`refund_policy.txt`) from disk, splits it into fixed-size chunks, generates embeddings with `sentence-transformers` (`all-MiniLM-L6-v2`), and stores them in a FAISS index.

Then run an interactive command-line loop where the user can type a question, retrieve the top-2 most relevant chunks from FAISS, build a structured RAG prompt with those chunks as context, and print the retrieved chunks, the assembled prompt, and a hardcoded placeholder answer string (no live LLM API call needed). Exit cleanly when the user types 'quit'.
```
