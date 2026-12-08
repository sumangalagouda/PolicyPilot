"""Chroma-backed policy index. Embeddings are computed here (not by Chroma), so the
embedding model is a plain function and easy to swap or fake in tests."""
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import chromadb

from policypilot.knowledge.chunking import Chunk

Embedder = Callable[[list[str]], list[list[float]]]

MODELS = {
    "minilm": "all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}


def sentence_transformer_embedder(model_name: str) -> Embedder:
    """Load a sentence-transformers model once and return an embed function."""
    from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> list[list[float]]:
        # normalized vectors make Chroma's default L2 distance rank like cosine
        return model.encode(texts, normalize_embeddings=True).tolist()

    return embed


class PolicyIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        embed: Embedder,
        persist_dir: Optional[Path] = None,
        collection_name: str = "policies",
    ) -> None:
        self._embed = embed
        if persist_dir:
            client = chromadb.PersistentClient(path=str(persist_dir))
            try:
                client.delete_collection(collection_name)  # rebuild from scratch
            except Exception:
                pass
        else:
            client = chromadb.EphemeralClient()
            collection_name = f"{collection_name}-{uuid.uuid4().hex[:12]}"
        self.collection = client.create_collection(name=collection_name)
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embed([c.text for c in chunks]),
            metadatas=[
                {"clause_ids": ",".join(c.clause_ids), "category": c.category} for c in chunks
            ],
        )

    def search(self, query: str, k: int = 3, category: Optional[str] = None) -> list[dict[str, Any]]:
        res = self.collection.query(
            query_embeddings=self._embed([query]),
            n_results=min(k, self.collection.count()),
            where={"category": category} if category else None,
        )
        hits = []
        for i, chunk_id in enumerate(res["ids"][0]):
            meta = res["metadatas"][0][i]
            hits.append({
                "chunk_id": chunk_id,
                "text": res["documents"][0][i],
                "clause_ids": meta["clause_ids"].split(","),
                "category": meta["category"],
                "distance": res["distances"][0][i],
            })
        return hits