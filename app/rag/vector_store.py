"""
RAG Knowledge Base  (Foundry IQ equivalent)
============================================
Uses ChromaDB (in-memory/persistent) + sentence-transformers for embeddings.
Completely free, runs 100% locally with no internet required after first model download.
"""
import os
import glob
from pathlib import Path

# ChromaDB
import chromadb
from chromadb.config import Settings

# Sentence transformers for free local embeddings
from sentence_transformers import SentenceTransformer

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# KB_DIR = Path(__file__).parent / "knowledge_base"
KB_DIR = Path(__file__).parent.parent / "knowledge_base"
CHROMA_DIR = Path(__file__).parent.parent / ".chroma_db"

# --------------------------------------------------------------------------- #
# Singleton embedding model (loaded once)
# --------------------------------------------------------------------------- #
# _embedder: SentenceTransformer | None = None
from typing import Optional, Any

_embedder: Optional[SentenceTransformer] = None

def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        # all-MiniLM-L6-v2 is tiny (22 MB) and fast
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# --------------------------------------------------------------------------- #
# ChromaDB client (persistent so it survives restarts)
# --------------------------------------------------------------------------- #
# _chroma_client: chromadb.Client | None = None
_chroma_client: Any = None
_collection = None


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _chroma_client.get_or_create_collection(
            name="certpilot_knowledge",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# --------------------------------------------------------------------------- #
# Chunk a document into overlapping paragraphs
# --------------------------------------------------------------------------- #
def _chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# --------------------------------------------------------------------------- #
# Index all .txt files in knowledge_base/
# --------------------------------------------------------------------------- #
def build_knowledge_base(force_rebuild: bool = False) -> int:
    """
    Read every .txt file in knowledge_base/, chunk them, embed them,
    and store in ChromaDB.  Returns number of chunks indexed.
    """
    collection = _get_collection()
    embedder = _get_embedder()

    # Skip rebuild if already populated
    if not force_rebuild and collection.count() > 0:
        return collection.count()

    # Delete existing docs if rebuilding
    if force_rebuild and collection.count() > 0:
        existing = collection.get()
        if existing["ids"]:
            collection.delete(ids=existing["ids"])

    txt_files = glob.glob(str(KB_DIR / "*.txt"))
    total = 0
    for fpath in txt_files:
        source_name = Path(fpath).stem
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = _chunk_text(text)
        if not chunks:
            continue
        embeddings = embedder.encode(chunks).tolist()
        ids = [f"{source_name}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": source_name, "chunk": i} for i in range(len(chunks))]
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )
        total += len(chunks)

    return total


# --------------------------------------------------------------------------- #
# Retrieve top-k chunks for a query
# --------------------------------------------------------------------------- #
def retrieve(query: str, top_k: int = 4) -> list[dict]:
    """
    Retrieve the top_k most relevant chunks for a query.
    Returns list of {text, source, score} dicts.
    """
    collection = _get_collection()
    if collection.count() == 0:
        build_knowledge_base()

    embedder = _get_embedder()
    q_embedding = embedder.encode([query]).tolist()

    results = collection.query(
        query_embeddings=q_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "score": round(1 - dist, 3),   # cosine similarity
            }
        )
    return output


# --------------------------------------------------------------------------- #
# Build a grounded context block for LLM prompts
# --------------------------------------------------------------------------- #
def build_context(query: str, top_k: int = 3) -> str:
    chunks = retrieve(query, top_k=top_k)
    if not chunks:
        return "No relevant knowledge found."
    lines = ["GROUNDED KNOWLEDGE (cited sources):"]
    for i, c in enumerate(chunks, 1):
        lines.append(f"\n[{i}] Source: {c['source']} (relevance: {c['score']})")
        lines.append(c["text"])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Status
# --------------------------------------------------------------------------- #
def get_kb_status() -> dict:
    try:
        collection = _get_collection()
        return {
            "indexed": True,
            "chunk_count": collection.count(),
            "sources": list(
                {m["source"] for m in (collection.get(include=["metadatas"])["metadatas"] or [])}
            ),
        }
    except Exception as e:
        return {"indexed": False, "chunk_count": 0, "sources": [], "error": str(e)}