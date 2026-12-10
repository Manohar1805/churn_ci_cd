"""RAG (retrieval-augmented generation) over the policy documents.

Why the agent retrieves instead of having policy baked into its prompt:
  * policy changes without redeploying the agent;
  * the prompt stays short (cost, latency, less to ignore);
  * you can show WHICH document justified a decision (auditability).

This uses TF-IDF so it runs offline with zero extra dependencies. The interface (`search(query, k)`)
is exactly what an embeddings + vector-database retriever would expose; only this file would change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class Chunk:
    source: str       # file name
    title: str        # the "## heading" the chunk sits under
    text: str


def load_chunks(policy_dir: Path) -> list[Chunk]:
    """Chunk by markdown section: policy sections are self-contained, so heading-based chunks keep each
    rule together with its context (better than blind fixed-size splitting for structured docs)."""
    chunks: list[Chunk] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        title, buf = path.stem, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if buf:
                    chunks.append(Chunk(path.name, title, "\n".join(buf).strip()))
                title, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        if buf and "\n".join(buf).strip():
            chunks.append(Chunk(path.name, title, "\n".join(buf).strip()))
    return [c for c in chunks if c.text]


class PolicyIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("no policy chunks found; is the policy directory empty?")
        self.chunks = chunks
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        # index the title too: a query like "escalation" should hit the section titled "Escalation"
        self.matrix = self.vec.fit_transform(f"{c.title} {c.title} {c.text}" for c in chunks)

    @classmethod
    def from_dir(cls, policy_dir: Path) -> "PolicyIndex":
        return cls(load_chunks(policy_dir))

    def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[dict]:
        query = re.sub(r"\s+", " ", query or "").strip()
        if not query:
            return []
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [{"source": self.chunks[i].source, "section": self.chunks[i].title,
                 "text": self.chunks[i].text, "score": round(float(scores[i]), 3)}
                for i in order if scores[i] >= min_score]
