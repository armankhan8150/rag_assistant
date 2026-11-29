"""
ChromaDB vector store with sentence-transformers embeddings.
- Persistent storage in ./chroma_db
- Deduplication via MD5 hash of (source + text)
- Cosine similarity search with configurable threshold
"""

import hashlib

import chromadb
from sentence_transformers import SentenceTransformer

# ── Singleton embedding model (loaded once per session) ───────────────────────
_embedding_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


# ── Vector Store ──────────────────────────────────────────────────────────────
class VectorStore:
    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "knowledge_base"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # use cosine similarity
        )

    def _make_id(self, source: str, text: str) -> str:
        """MD5 hash of (source + text) used as a unique chunk ID for deduplication."""
        raw = f"{source}::{text}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def ingest(self, chunks: list[dict]) -> int:
        """
        Add chunks to ChromaDB. Uses upsert so the same file can be
        uploaded twice without creating duplicates.
        Returns number of chunks upserted.
        """
        if not chunks:
            return 0

        model = get_embedding_model()
        texts = [c["text"] for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()
        ids = [self._make_id(c["source"], c["text"]) for c in chunks]
        metadatas = [
            {k: str(v) for k, v in c.items() if k != "text"}  # ChromaDB needs str values
            for c in chunks
        ]

        self.collection.upsert(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        return len(chunks)

    def query(self, question: str, n_results: int = 3, threshold: float = 0.30) -> list[dict]:
        """
        Find the top-k most similar chunks to the question.
        Returns empty list if nothing passes the similarity threshold.
        """
        total = self.collection.count()
        if total == 0:
            return []

        model = get_embedding_model()
        query_embedding = model.encode([question], show_progress_bar=False).tolist()

        n = min(n_results, total)
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for i in range(len(results["documents"][0])):
            # Cosine distance (0 = identical, 2 = opposite) → similarity (0–1)
            distance = results["distances"][0][i]
            similarity = 1.0 - (distance / 2.0)

            if similarity < threshold:
                continue  # skip chunks that are not similar enough

            chunks.append({
                "text": results["documents"][0][i],
                "similarity": round(similarity, 3),
                **results["metadatas"][0][i],
            })

        return chunks

    def get_collection_info(self) -> list[dict]:
        """Return a summary of ingested documents grouped by source file."""
        if self.collection.count() == 0:
            return []

        results = self.collection.get(include=["metadatas"])
        sources: dict[str, dict] = {}
        for meta in results["metadatas"]:
            src = meta.get("source", "unknown")
            if src not in sources:
                sources[src] = {
                    "File": src,
                    "Type": meta.get("file_type", "—"),
                    "Chunks": 0,
                }
            sources[src]["Chunks"] += 1

        return list(sources.values())

    def total_chunks(self) -> int:
        return self.collection.count()

    def delete_source(self, source_name: str) -> int:
        """Remove all chunks belonging to a source file."""
        results = self.collection.get(where={"source": source_name})
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)
