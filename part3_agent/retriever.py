"""
Part 3 Tasks 1-2 -- sentence-wise chunking, embedding, and vector index.

Primary path (used whenever dependencies + network are available):
    sentence-transformers (all-MiniLM-L6-v2) for embeddings + Faiss for the index.

Fallback path (auto-activated only if those imports fail, e.g. in an offline
sandbox with no internet to download the sentence-transformer weights):
    scikit-learn TfidfVectorizer + cosine similarity over dense numpy arrays.
This keeps the agent runnable end-to-end for development/testing without
network access. `pip install sentence-transformers faiss-cpu` upgrades the
same code path to the required primary implementation with no other changes.
"""
import json
import os
import re

import numpy as np

KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base", "docs.json")

# ---- Task 1: sentence-wise chunking -------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def load_documents(path: str = KB_PATH):
    with open(path) as f:
        return json.load(f)


def chunk_documents(docs):
    """Chunk sentence-wise; every chunk keeps a pointer back to its parent doc."""
    chunks = []
    for doc in docs:
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(doc["text"]) if s.strip()]
        for i, sent in enumerate(sentences):
            chunks.append({
                "chunk_id": f"{doc['id']}::s{i}",
                "doc_id": doc["id"],
                "title": doc["title"],
                "text": sent,
            })
    return chunks


# ---- Task 2: embedding backend (real, with local fallback) --------------

class EmbeddingIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self.backend = None
        self._build()

    def _build(self):
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
            self.backend = "sentence-transformers+faiss"
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = self.model.encode(self.texts, normalize_embeddings=True)
            embeddings = np.asarray(embeddings, dtype="float32")
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(embeddings)
        except Exception as e:  # ImportError, or no network to fetch weights
            self.backend = f"tfidf-fallback (reason: {type(e).__name__}: {e})"
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer()
            self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query: str, k: int = 3):
        if self.backend.startswith("sentence-transformers"):
            q_emb = self.model.encode([query], normalize_embeddings=True).astype("float32")
            scores, idxs = self.index.search(q_emb, k)
            results = [(self.chunks[i], float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]
        else:
            from sklearn.metrics.pairwise import cosine_similarity
            q_vec = self.vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.matrix)[0]
            top_idx = np.argsort(-sims)[:k]
            results = [(self.chunks[i], float(sims[i])) for i in top_idx]
        return results


def build_default_index():
    docs = load_documents()
    chunks = chunk_documents(docs)
    return EmbeddingIndex(chunks), docs, chunks


if __name__ == "__main__":
    index, docs, chunks = build_default_index()
    print(f"Loaded {len(docs)} documents -> {len(chunks)} sentence-level chunks")
    print(f"Embedding backend: {index.backend}")
    for query in ["How long can I return shoes?", "cash on delivery refund time"]:
        print(f"\nQuery: {query}")
        for chunk, score in index.search(query, k=3):
            print(f"  [{score:.3f}] ({chunk['doc_id']}) {chunk['text']}")
