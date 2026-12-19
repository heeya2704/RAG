# Session 4 — PDF RAG Chatbot, Evaluation & Streamlit UI

This session builds an end-to-end grounded PDF chatbot over `class_handbook.pdf`, evaluates in-domain and out-of-domain refusal behavior on 10 questions, and provides a Streamlit chat interface with source-page citations and session logging.

## Tasks

- **Task 2 (`Task_2/`)**: Exported `class_handbook.txt` into a multi-page `class_handbook.pdf` and wrote `ingest_pdf.py` to extract per-page text (`pypdf`), skip empty pages, chunk at 100 words (overlap 20), embed with `all-MiniLM-L6-v2`, and store in persistent ChromaDB collection `'handbook_pdf'` with `page` metadata.
- **Task 3 (`Task_3/`)**: Implemented `answer_question(question)` in `pdf_chatbot.py`, retrieving top-3 chunks from `'handbook_pdf'`, enforcing strict context-only grounding (`'Not in the handbook.'` fallback), calling the LLM at `temperature=0` using environment-variable credentials, and returning the answer with source page numbers.
- **Task 4 (`Task_4/`)**: Created `chatbot_questions.csv` (7 answerable + 3 unanswerable questions) and ran `evaluate_chatbot.py` to save `chatbot_outputs.csv` (`question`, `answer`, `source_pages`, `correct`) and `evaluation_summary.csv`.
- **Task 1 (`Task_1/`)**: Built `handbook_chatbot_app.py` with `st.chat_input`, `st.chat_message`, `st.session_state`, `@st.cache_resource`, source-page display, and `chat_log.csv` logging.
