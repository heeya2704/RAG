# Setup Guide

## 1. Python Environment

Python 3.10+ is recommended. Install dependencies from the project root:

```powershell
cd RAG_Project
pip install -r requirements.txt
```

## 2. Configure LLM Backend

Copy `.env.example` to `.env` (never commit `.env` or hardcode API keys):

- **Google Gemini Free Tier**:
  Set `GEMINI_API_KEY` in `.env` or in your shell environment:
  ```powershell
  $env:GEMINI_API_KEY="your-key"
  ```
- **Local Ollama (1B-4B model)**:
  Install Ollama and pull a small model such as `llama3.2:3b` or `qwen2.5:3b`:
  ```powershell
  ollama pull llama3.2:3b
  ```
  Set `LLM_PROVIDER=ollama` in `.env`.
- **Groq Fallback (Optional)**:
  If `GROQ_API_KEY` is present in the environment and neither Gemini nor Ollama is configured, the helper falls back to Groq at `temperature=0`.

## 3. Running Sessions in Dependency Order

- **Session 1**: Run `Task_1/rag_intro.ipynb` -> `Task_2/rag_intro.ipynb` -> `Task_3/rag_intro.ipynb` -> `Task_4/rag_intro.ipynb`.
- **Session 2**: Run `Task_4/chunking_embeddings.ipynb` -> `Task_1/chunking_embeddings.ipynb` -> `Task_2/chunking_embeddings.ipynb` -> `Task_3/chunking_embeddings.ipynb`.
- **Session 3**: Run `Task_3/vector_retrieval.ipynb` -> `Task_4/vector_retrieval.ipynb` -> `Task_2/vector_retrieval.ipynb` -> `Task_1/run_comparison.py`.
- **Session 4**:
  1. `python Session_4/Task_2/ingest_pdf.py`
  2. `python Session_4/Task_4/evaluate_chatbot.py`
  3. `streamlit run Session_4/Task_1/handbook_chatbot_app.py`
