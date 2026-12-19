"""PDF-backed RAG question answering over the 'handbook_pdf' ChromaDB collection."""

import os
import re
from pathlib import Path
import chromadb
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

CHROMA_DIR = Path(__file__).resolve().parents[1] / "Task_2" / "handbook_pdf_chroma"
COLLECTION_NAME = "handbook_pdf"
MODEL_NAME = "all-MiniLM-L6-v2"

_embedder = None


def get_embedder() -> SentenceTransformer:
    """Lazily load and cache the local Hugging Face embedding model."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def get_collection():
    """Return the persistent ChromaDB 'handbook_pdf' collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _call_llm(prompt: str, temperature: float = 0.0) -> str:
    """Call Gemini free tier, local Ollama (1B-4B), or Groq fallback using env vars only."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    # 1. Gemini free tier
    if (provider == "gemini" or (not provider and gemini_key)) and gemini_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return (response.text or "").strip()

    # 2. Local Ollama (1B-4B model)
    if provider == "ollama" or (not gemini_key and not groq_key):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        resp = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    # 3. Groq fallback if GEMINI_API_KEY is absent and GROQ_API_KEY is configured in environment
    if groq_key:
        from groq import Groq

        client = Groq(api_key=groq_key)
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (completion.choices[0].message.content or "").strip()

    raise RuntimeError(
        "No LLM backend configured. Set GEMINI_API_KEY, run Ollama locally, or set GROQ_API_KEY."
    )


def answer_question(
    question: str,
    embedder: SentenceTransformer | None = None,
    top_k: int = 3,
) -> dict:
    """
    Retrieve top-k chunks from 'handbook_pdf', enforce strict context-only grounding,
    and return {'answer': str, 'pages': list[int], 'chunks': list[dict]}.
    """
    model = embedder or get_embedder()
    collection = get_collection()

    query_embedding = model.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    dists = results["distances"][0] if results["distances"] else []

    if not docs:
        return {"answer": "Not in the handbook.", "pages": [], "chunks": []}

    context_blocks = []
    chunks_info = []
    pages = []
    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        page_num = int(meta.get("page", 0))
        if page_num and page_num not in pages:
            pages.append(page_num)
        context_blocks.append(f"[Chunk {idx} | Page {page_num}]\n{doc}")
        chunks_info.append({"page": page_num, "distance": float(dist), "text": doc})

    context_str = "\n\n".join(context_blocks)
    prompt = (
        "You are a strict handbook Q&A assistant.\n"
        "Answer the question ONLY using the provided handbook excerpts below.\n"
        "If the excerpts do not contain enough information to answer the question, "
        "reply with the exact sentence: Not in the handbook.\n"
        "Do not use outside knowledge, do not guess, and keep the answer concise.\n\n"
        f"Handbook Excerpts:\n{context_str}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    answer = _call_llm(prompt, temperature=0.0)
    # Normalize Unicode narrow/non-breaking spaces so keyword checks and CSV output stay clean ASCII
    answer = re.sub(r"[\u00a0\u2009\u202f]+", " ", answer).strip()
    if "not in the handbook" in answer.lower():
        answer = "Not in the handbook."
        pages = []

    return {
        "answer": answer,
        "pages": sorted(pages),
        "chunks": chunks_info,
    }


if __name__ == "__main__":
    sample_q = "What is the early-bird tuition waiver before 15 May 2026?"
    res = answer_question(sample_q)
    print(f"Question: {sample_q}")
    print(f"Answer:   {res['answer']}")
    print(f"Pages:    {res['pages']}")
