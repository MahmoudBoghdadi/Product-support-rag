"""Wayfair's search queries with human ratings, split into train, dev and test."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from support_rag import wands

GAIN = {"Exact": 1.0, "Partial": 0.5, "Irrelevant": 0.0}


@dataclass(frozen=True)
class Query:
    query_id: int
    text: str
    split: str
    gains: dict[int, float]  # product id -> how good a match the raters found it


def split_of(query_class: str) -> str:
    """Queries for the same kind of product stay together."""
    bucket = int(hashlib.sha1(query_class.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 50 else "dev" if bucket < 62 else "test"


def load_queries(raw_dir: Path) -> list[Query]:
    ratings: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in wands.read(raw_dir / "label.csv"):
        ratings[int(row["query_id"])][int(row["product_id"])].append(GAIN[row["label"]])
    return [
        Query(
            int(row["query_id"]),
            row["query"],
            split_of(row["query_class"].split("|")[0] or "none"),
            # 1,467 pairs were rated twice. The mean keeps both opinions.
            {p: sum(g) / len(g) for p, g in ratings[int(row["query_id"])].items()},
        )
        for row in wands.read(raw_dir / "query.csv")
    ]
