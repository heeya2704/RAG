# Project Architecture

`RAG_Project` progresses through four modules from keyword retrieval to a full PDF-backed Streamlit RAG chatbot.

## Directory Map

```
RAG_Project/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── Session_1/
│   ├── README.md
│   ├── Task_1/  -> kirana_offers.txt, kirana_questions.csv, rag_intro.ipynb, plain_answers.csv
│   ├── Task_2/  -> rag_intro.ipynb, rag_answers.csv
│   ├── Task_3/  -> rag_intro.ipynb, pe_answers.csv
│   └── Task_4/  -> rag_intro.ipynb, rag_scorecard.csv
├── Session_2/
│   ├── README.md
│   ├── Task_1/  -> chunking_embeddings.ipynb, handbook_chunks.json
│   ├── Task_2/  -> chunking_embeddings.ipynb, handbook_embeddings.npy
│   ├── Task_3/  -> chunking_embeddings.ipynb, similarity_report.csv
│   └── Task_4/  -> class_handbook.txt, chunking_embeddings.ipynb
├── Session_3/
│   ├── README.md
│   ├── Task_1/  -> retrieval_questions.csv, retrieval_comparison.csv
│   ├── Task_2/  -> vector_retrieval.ipynb, retrieval_samples.json
│   ├── Task_3/  -> vector_retrieval.ipynb, handbook.faiss
│   └── Task_4/  -> vector_retrieval.ipynb, handbook_chroma/
├── Session_4/
│   ├── README.md
│   ├── Task_1/  -> handbook_chatbot_app.py, chat_log.csv
│   ├── Task_2/  -> class_handbook.pdf, ingest_pdf.py
│   ├── Task_3/  -> pdf_chatbot.py
│   └── Task_4/  -> chatbot_questions.csv, evaluate_chatbot.py, chatbot_outputs.csv, evaluation_summary.csv
└── docs/
    ├── project_architecture.md
    └── setup_guide.md
```

## Data Flow Across Sessions

1. **Session 1**: `kirana_offers.txt` + `kirana_questions.csv` -> Plain LLM (`plain_answers.csv`), Keyword Top-2 RAG (`rag_answers.csv`), Prompt Engineering (`pe_answers.csv`) -> Scorecard (`rag_scorecard.csv`).
2. **Session 2**: `class_handbook.txt` -> Section-aware chunking (`handbook_chunks.json`) -> `all-MiniLM-L6-v2` normalized embeddings (`handbook_embeddings.npy`) -> Cosine similarity report (`similarity_report.csv`).
3. **Session 3**: `handbook_chunks.json` + `handbook_embeddings.npy` -> `FAISS` (`handbook.faiss`) & `ChromaDB` (`handbook_chroma/`) -> Filtered `retrieve()` (`retrieval_samples.json`) & 3-way benchmark (`retrieval_comparison.csv`).
4. **Session 4**: `class_handbook.pdf` -> `ingest_pdf.py` -> ChromaDB `handbook_pdf` -> `pdf_chatbot.py` (`answer_question`) -> Evaluation (`chatbot_outputs.csv`) & Streamlit UI (`handbook_chatbot_app.py`, `chat_log.csv`).
