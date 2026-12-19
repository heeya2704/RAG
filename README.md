# RAG_Project

Complete end-to-end Retrieval-Augmented Generation (RAG) learning project organized across four progressive sessions:

1. **Session 1 — Intro to RAG (`Session_1/`)**: Comparing plain LLM prompting, prompt engineering, and keyword-based RAG over a fictional kirana store knowledge base (`kirana_offers.txt`).
2. **Session 2 — Chunking & Embeddings (`Session_2/`)**: Section-aware word chunking of a fictional coaching class handbook (`class_handbook.txt`), local Hugging Face embeddings (`all-MiniLM-L6-v2`), and cosine-similarity retrieval evaluation.
3. **Session 3 — Vector Retrieval (`Session_3/`)**: Building and benchmarking `FAISS` (`IndexFlatIP`), persistent `ChromaDB` (`handbook_chroma/`), metadata-filtered retrieval, and NumPy dot-product search.
4. **Session 4 — PDF RAG Chatbot & Evaluation (`Session_4/`)**: Exporting `class_handbook.pdf`, ingesting pages into ChromaDB (`handbook_pdf`), building a grounded Q&A engine (`pdf_chatbot.py`), evaluating 10 questions (`chatbot_outputs.csv`), and serving a Streamlit chat app (`handbook_chatbot_app.py`) with `chat_log.csv`.

## Project Structure

See [docs/project_architecture.md](docs/project_architecture.md) for the complete directory map and [docs/setup_guide.md](docs/setup_guide.md) for installation and execution instructions.
