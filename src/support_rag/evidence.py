"""Pick the few facts in a listing that could answer a question.

A listing has about 55 specs and a page of marketing text. Sending all of it to
the language model is slow and gives it more similar-looking facts to confuse.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import Product, Spec
from .search import Embedder

MAX_SENTENCE_WORDS = 60


@dataclass(frozen=True)
class Fact:
    id: str  # S1, S2, ... for specs and D1, D2, ... for sentences of the description
    text: str
    score: float
    spec: Spec | None = None


def sentences(description: str) -> list[str]:
    # WANDS puts spaces around punctuation, so "12.5" is safe and " . " ends a sentence.
    parts = re.split(r"\s[.!?;•]+(?:\s|$)|\s-\s(?=[a-z])", description)
    cleaned = (" ".join(part.split()[:MAX_SENTENCE_WORDS]) for part in parts)
    return [part for part in cleaned if len(part.split()) >= 3]


class EvidencePicker:
    """Compares the question with every spec name and sentence of one listing."""

    def __init__(self, embedder: Embedder, names: list[str], vectors: np.ndarray) -> None:
        self.embedder = embedder
        self.vectors = dict(zip(names, vectors, strict=True))

    @classmethod
    def load(cls, embedder: Embedder, path: Path) -> EvidencePicker:
        saved = np.load(path)
        return cls(embedder, saved["names"].tolist(), saved["vectors"])

    @staticmethod
    def build(embedder: Embedder, db_path: Path, path: Path) -> None:
        """Embed each spec name once. There are 7,700 names but 2.3 million specs."""
        with sqlite3.connect(db_path) as db:
            rows = db.execute("select name, label from attributes where not internal").fetchall()
        names, labels = zip(*rows, strict=True)
        np.savez(path, names=np.array(names), vectors=embedder.passages(list(labels)))

    def pick(
        self,
        question: str,
        product: Product,
        specs: list[Spec],
        n_specs: int = 8,
        n_sentences: int = 3,
    ) -> list[Fact]:
        texts = sentences(product.description)
        question_vector, *text_vectors = self.embedder.passages([question, *texts])

        facts = []
        if specs:
            scores = np.stack([self.vectors[s.attribute] for s in specs]) @ question_vector
            for rank, i in enumerate(np.argsort(-scores)[:n_specs], start=1):
                facts.append(Fact(f"S{rank}", specs[i].text(), float(scores[i]), specs[i]))
        if texts:
            scores = np.stack(text_vectors) @ question_vector
            for rank, i in enumerate(np.argsort(-scores)[:n_sentences], start=1):
                facts.append(Fact(f"D{rank}", texts[i], float(scores[i])))
        return facts
