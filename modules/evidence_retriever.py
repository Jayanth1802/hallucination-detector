"""
Module 2: Evidence Retriever (100% Local - No API)
Uses FAISS + sentence-transformers (runs locally) to retrieve
relevant Wikipedia evidence chunks for each atomic claim.
"""

import json
import faiss
import numpy as np
import wikipedia
from sentence_transformers import SentenceTransformer
from pathlib import Path

CORPUS_DIR = Path("corpus")
INDEX_PATH = CORPUS_DIR / "faiss.index"
CHUNKS_PATH = CORPUS_DIR / "chunks.json"

EMBED_MODEL = "all-MiniLM-L6-v2"   # ~80MB, runs on CPU, no API needed
CHUNK_SIZE = 150                     # words per chunk
CHUNK_OVERLAP = 40
TOP_K = 3

# Topics to seed the knowledge base
WIKI_TOPICS = [
    "Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin",
    "Stephen Hawking", "Nikola Tesla", "Richard Feynman",
    "Python (programming language)", "Java (programming language)",
    "Apollo 11", "Apollo program", "NASA",
    "World War II", "World War I", "Cold War",
    "United States", "India", "United Kingdom", "China",
    "Artificial intelligence", "Machine learning", "Deep learning",
    "Natural language processing", "Neural network",
    "Climate change", "DNA", "Quantum mechanics",
    "Theory of relativity", "Nobel Prize", "Olympic Games",
    "Solar System", "Photosynthesis", "Evolution",
    "Microsoft", "Apple Inc.", "Google", "Amazon (company)",
    "Internet", "World Wide Web", "Computer",
]


class EvidenceRetriever:
    def __init__(self, rebuild_corpus: bool = False):
        """
        Initialize retriever. Builds FAISS index on first run,
        loads from disk on subsequent runs.
        """
        self.model = SentenceTransformer(EMBED_MODEL)
        CORPUS_DIR.mkdir(exist_ok=True)

        if rebuild_corpus or not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
            print("Building Wikipedia corpus index (first-time setup ~3 min)...")
            self._build_index()
        else:
            self._load_index()

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping word chunks."""
        words = text.split()
        chunks = []
        step = CHUNK_SIZE - CHUNK_OVERLAP
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + CHUNK_SIZE])
            if len(chunk.split()) >= 25:
                chunks.append(chunk)
        return chunks

    def _build_index(self):
        """Fetch Wikipedia articles and build FAISS index from scratch."""
        all_chunks = []

        for topic in WIKI_TOPICS:
            try:
                page = wikipedia.page(topic, auto_suggest=False)
                chunks = self._chunk_text(page.content)
                all_chunks.extend(chunks)
                print(f"  ✓ {topic}: {len(chunks)} chunks")
            except wikipedia.exceptions.DisambiguationError as e:
                try:
                    page = wikipedia.page(e.options[0], auto_suggest=False)
                    chunks = self._chunk_text(page.content)
                    all_chunks.extend(chunks)
                    print(f"  ✓ {topic} (→ {e.options[0]}): {len(chunks)} chunks")
                except Exception:
                    print(f"  ✗ Skipping {topic}")
            except Exception as ex:
                print(f"  ✗ Skipping {topic}: {ex}")

        print(f"\nTotal chunks in corpus: {len(all_chunks)}")
        print("Encoding embeddings (this takes ~1-2 min on CPU)...")

        embeddings = self.model.encode(
            all_chunks,
            show_progress_bar=True,
            batch_size=64,
            convert_to_numpy=True
        ).astype("float32")

        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, str(INDEX_PATH))
        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False)

        self.index = index
        self.chunks = all_chunks
        print(f"Index saved to {INDEX_PATH}")

    def _load_index(self):
        """Load FAISS index and chunk list from disk."""
        self.index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            self.chunks = json.load(f)
        print(f"Corpus loaded: {len(self.chunks)} chunks")

    def retrieve(self, claim: str, top_k: int = TOP_K) -> list[str]:
        """
        Retrieve top-k most relevant evidence chunks for a claim.

        Args:
            claim: Atomic factual claim to find evidence for
            top_k: Number of evidence chunks to return

        Returns:
            List of relevant text strings from the corpus
        """
        query_emb = self.model.encode([claim], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_emb)

        scores, indices = self.index.search(query_emb, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0 and score > 0.15:
                results.append(self.chunks[int(idx)])

        if not results:
            return ["No relevant evidence found in the knowledge base."]

        return results

    def add_topic(self, topic: str):
        """
        Dynamically add a new Wikipedia topic to the corpus at runtime.
        Useful for extending the knowledge base without full rebuild.
        """
        try:
            page = wikipedia.page(topic, auto_suggest=False)
            new_chunks = self._chunk_text(page.content)

            new_embeddings = self.model.encode(
                new_chunks, convert_to_numpy=True
            ).astype("float32")
            faiss.normalize_L2(new_embeddings)

            self.index.add(new_embeddings)
            self.chunks.extend(new_chunks)

            # Persist updated index
            faiss.write_index(self.index, str(INDEX_PATH))
            with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, ensure_ascii=False)

            print(f"Added {len(new_chunks)} chunks from '{topic}'")
        except Exception as e:
            print(f"Could not add topic '{topic}': {e}")


if __name__ == "__main__":
    retriever = EvidenceRetriever()
    claim = "Albert Einstein was born in Germany in 1879"
    evidence = retriever.retrieve(claim)
    print(f"\nTop evidence for: '{claim}'")
    for i, e in enumerate(evidence, 1):
        print(f"\n[{i}] {e[:300]}...")
