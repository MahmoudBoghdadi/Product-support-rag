"""Score the product search against Wayfair's human ratings.

NDCG@10 is 1.0 when the ten best-rated products come first, in the right order.
All 42,994 products are searched. The raters did not see all of them, so there
are two columns: one counts an unrated product as irrelevant, the other skips it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from ratings import Query, load_queries
from support_rag.search import Embedder, ProductSearch, Reranker, Settings

DISCOUNT = 1 / np.log2(np.arange(2, 12))


def ndcg(ranked: list[int], gains: dict[int, float]) -> float:
    got = np.array([gains.get(product_id, 0.0) for product_id in ranked[:10]])
    best = np.array(sorted(gains.values(), reverse=True)[:10])
    return float((got * DISCOUNT[: len(got)]).sum() / (best * DISCOUNT[: len(best)]).sum())


def score(search: ProductSearch, queries: list[Query]) -> dict:
    values, rated_only, rated, seconds = [], [], [], []
    for query in queries:
        start = time.perf_counter()
        ranked = [product_id for product_id, _ in search.search(query.text, limit=20)]
        seconds.append(time.perf_counter() - start)
        known = [product_id for product_id in ranked if product_id in query.gains]
        rated.append(np.mean([product_id in query.gains for product_id in ranked[:10]]))
        values.append(ndcg(ranked, query.gains))
        rated_only.append(ndcg(known, query.gains))
    return {
        "ndcg": values,
        "ndcg_rated_only": rated_only,
        "rated": float(np.mean(rated)),
        "ms": float(np.median(seconds) * 1000),
    }


def interval(values: np.ndarray, n_draws: int = 5000) -> tuple[float, float]:
    draws = np.random.default_rng(0).choice(values, size=(n_draws, len(values)))
    return tuple(np.percentile(draws.mean(axis=1), [2.5, 97.5]))


def gain(results: dict, better: str, worse: str, metric: str = "ndcg") -> str:
    difference = np.array(results[better][metric]) - np.array(results[worse][metric])
    low, high = interval(difference)
    return f"{difference.mean():+.3f} ({low:+.3f} to {high:+.3f})"


def report(results: dict, split: str) -> list[str]:
    lines = [
        f"{len(results['keywords only']['ndcg'])} {split} queries",
        "",
        "| Search | NDCG@10 | Gain over keywords (95% interval) | NDCG@10, rated only | Time |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        cells = [
            name,
            f"{np.mean(result['ndcg']):.3f}",
            "" if name == "keywords only" else gain(results, name, "keywords only"),
            f"{np.mean(result['ndcg_rated_only']):.3f}",
            f"{result['ms']:.0f} ms",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines.append("")
    pairs = [
        ("both + reranker", "both mixed"),
        ("both + reranker", "both + reranker before training"),
    ]
    for better, worse in pairs:
        if worse in results:
            all_products = gain(results, better, worse)
            rated_only = gain(results, better, worse, "ndcg_rated_only")
            lines.append(f"{better} vs {worse}: {all_products}, rated only {rated_only}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--reranker", type=Path, default=Path("models/reranker"))
    parser.add_argument("--compare", type=Path, help="another reranker, such as the original")
    parser.add_argument("--floor", type=float, help="exit with an error below this NDCG@10")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    # A query with no Exact or Partial match has no best order to compare with.
    queries = [
        q
        for q in load_queries(args.data / "raw")
        if q.split == args.split and any(q.gains.values())
    ]
    embedder = Embedder(args.data / "models" / "embedder")
    base = ProductSearch.load(embedder, None, args.data / "catalog.db", args.data / "index")
    mixed = base.settings

    def variant(settings: Settings, reranker: Path | None = None) -> ProductSearch:
        other = ProductSearch.__new__(ProductSearch)
        other.__dict__.update(base.__dict__, settings=settings)
        other.reranker = Reranker(reranker) if reranker else None
        return other

    variants = {
        "keywords only": variant(dataclasses.replace(mixed, keyword_weight=1.0)),
        "embeddings only": variant(dataclasses.replace(mixed, keyword_weight=0.0)),
        "both mixed": variant(mixed),
        "both + reranker": variant(mixed, args.reranker),
    }
    if args.compare:
        variants["both + reranker before training"] = variant(mixed, args.compare)
    results = {name: score(search, queries) for name, search in variants.items()}
    lines = report(results, args.split)
    print("\n".join(lines))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n")
        args.out.with_suffix(".json").write_text(json.dumps(results) + "\n")
    reached = float(np.mean(results["both + reranker"]["ndcg"]))
    if args.floor and reached < args.floor:
        raise SystemExit(f"NDCG@10 {reached:.3f} is below the floor of {args.floor}")


if __name__ == "__main__":
    main()
