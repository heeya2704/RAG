"""Ingest class_handbook.pdf into a persistent ChromaDB collection ('handbook_pdf')."""

from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "class_handbook.pdf"
CHROMA_DIR = BASE_DIR / "handbook_pdf_chroma"
COLLECTION_NAME = "handbook_pdf"
MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_words(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    """Split text into overlapping word-based chunks with stride (chunk_size - overlap)."""
    words = text.split()
    if not words:
        return []
    stride = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), stride):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def ingest_pdf(pdf_path: Path = PDF_PATH, chroma_dir: Path = CHROMA_DIR) -> tuple[int, int]:
    """Extract PDF pages, chunk at 100 words (overlap 20), embed, and persist in ChromaDB."""
    reader = PdfReader(str(pdf_path))
    non_empty_pages = 0
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    chunk_counter = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        non_empty_pages += 1
        page_chunks = chunk_words(text, chunk_size=100, overlap=20)
        for chunk in page_chunks:
            chunk_counter += 1
            ids.append(f"pdf_chunk_{chunk_counter:03d}")
            documents.append(chunk)
            metadatas.append({"page": page_num})

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(documents, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    # Recreate collection on fresh ingestion so stale chunks are never left behind
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"PDF pages processed (non-empty): {non_empty_pages} / {len(reader.pages)}")
    print(f"Total chunks stored in '{COLLECTION_NAME}': {collection.count()}")
    return non_empty_pages, collection.count()


if __name__ == "__main__":
    ingest_pdf()
