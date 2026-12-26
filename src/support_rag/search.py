"""Find which product a question or a search is about.

Two stages. A fast stage scores every product with keyword search (BM25) and
with embeddings, and mixes the two. A small cross-encoder then re-reads the best
candidates next to the query and puts them in order.

There is no vector database here. 42,994 vectors of 384 numbers fit in 66 MB and
an exact search over all of them takes a few milliseconds.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import bm25s
import numpy as np
import onnxruntime as ort
import Stemmer
from tokenizers import Tokenizer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


class _Model:
    """A BERT-style ONNX model that takes one text, or a pair of texts."""

    def __init__(self, folder: Path, max_length: int, threads: int = 0) -> None:
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length)
        self.tokenizer.enable_padding()
        self.session = _session(folder / "model.onnx", threads)

    def run(self, texts: list[str] | list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
        # Batches of similar length waste less time on padding.
        order = np.argsort([len(t) if isinstance(t, str) else len(t[1]) for t in texts])
        outputs: list[np.ndarray | None] = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            encoded = self.tokenizer.encode_batch([texts[i] for i in batch])
            (hidden, *_) = self.session.run(
                None,
                {
                    "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                    "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
                },
            )
            # First token: the text's vector for the embedder, the score for the reranker.
            for i, row in zip(batch, hidden, strict=True):
                outputs[i] = row[0]
        return np.stack(outputs)


class Embedder:
    def __init__(self, folder: Path, max_length: int = 128, threads: int = 0) -> None:
        self.model = _Model(folder, max_length, threads)

    def passages(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.run(texts)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def query(self, text: str) -> np.ndarray:
        return self.passages([QUERY_PREFIX + text])[0]


class Reranker:
    def __init__(self, folder: Path, max_length: int = 128, threads: int = 0) -> None:
        self.model = _Model(folder, max_length, threads)

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return self.model.run([(query, text) for text in texts])


@dataclass(frozen=True)
class Settings:
    """Picked on the training and dev queries. The test queries were scored once, after."""

    keyword_weight: float = 0.3
    candidates: int = 20
    rerank_weight: float = 0.5


def keyword_text(row: tuple) -> str:
    # The name counts three times: a match there says more than one in the description.
    name, product_class, category, description, values = row
    return " ".join([name, name, name, product_class, category, description, values])


def passage_text(row: tuple) -> str:
    name, product_class, category, description, _ = row
    return f"{name}. {category.split(' / ')[-1] or product_class}. {description}"


def load_rows(db_path: Path) -> tuple[np.ndarray, list[tuple]]:
    """Text of every product. Specs contribute their words, not numbers or yes and no."""
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """
            select p.product_id, p.name, p.class, p.category, p.description,
                   coalesce(v.words, '')
            from products p
            left join (
                select s.product_id, group_concat(s.value, ' ') as words
                from specs s
                join attributes a using (attribute_id)
                where not a.internal and s.number is null and s.value not in ('yes', 'no')
                group by s.product_id
            ) v using (product_id)
            order by p.product_id
            """
        ).fetchall()
    return np.array([row[0] for row in rows]), [row[1:] for row in rows]


def _stretch(scores: np.ndarray) -> np.ndarray:
    """Put scores on a 0 to 1 scale, so keyword and embedding scores can be mixed."""
    spread = scores.max() - scores.min()
    return (scores - scores.min()) / spread if spread else np.zeros_like(scores)


class ProductSearch:
    def __init__(
        self,
        product_ids: np.ndarray,
        passages: list[str],
        vectors: np.ndarray,
        keywords: bm25s.BM25,
        embedder: Embedder,
        reranker: Reranker | None = None,
        settings: Settings = Settings(),
    ) -> None:
        self.product_ids = product_ids
        self.passages = passages
        self.vectors = vectors
        self.keywords = keywords
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings
        self.stemmer = Stemmer.Stemmer("english")

    @staticmethod
    def build(embedder: Embedder, db_path: Path, folder: Path) -> None:
        _, rows = load_rows(db_path)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", embedder.passages([passage_text(row) for row in rows]))
        tokens = bm25s.tokenize(
            [keyword_text(row) for row in rows],
            stopwords="en",
            stemmer=Stemmer.Stemmer("english"),
            show_progress=False,
        )
        keywords = bm25s.BM25(k1=1.2, b=0.75)
        keywords.index(tokens, show_progress=False)
        keywords.save(folder / "keywords")

    @classmethod
    def load(
        cls, embedder: Embedder, reranker: Reranker | None, db_path: Path, folder: Path
    ) -> ProductSearch:
        product_ids, rows = load_rows(db_path)
        return cls(
            product_ids,
            [passage_text(row) for row in rows],
            np.load(folder / "vectors.npy"),
            bm25s.BM25.load(folder / "keywords"),
            embedder,
            reranker,
        )

    def first_stage(self, query: str, keyword_weight: float) -> np.ndarray:
        tokens = bm25s.tokenize(
            query, stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False
        )[0]
        known = [token for token in tokens if token in self.keywords.vocab_dict]
        by_keyword = self.keywords.get_scores(known) if known else np.zeros(len(self.product_ids))
        by_meaning = self.vectors @ self.embedder.query(query)
        return keyword_weight * _stretch(by_keyword) + (1 - keyword_weight) * _stretch(by_meaning)

    def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        scores = self.first_stage(query, self.settings.keyword_weight)
        best = np.argsort(-scores)[: self.settings.candidates]
        final = scores[best]
        if self.reranker:
            reread = _sigmoid(self.reranker.score(query, [self.passages[i] for i in best]))
            weight = self.settings.rerank_weight
            final = weight * reread + (1 - weight) * final
        order = np.argsort(-final)[:limit]
        return [(int(self.product_ids[best[i]]), float(final[i])) for i in order]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))
