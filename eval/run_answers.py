"""Ask every test question and save the replies.

Three systems answer the same questions with the same language model:

ours     the assistant in src/support_rag/answer.py
plain    the usual tutorial setup: cut the listing into chunks, embed them, give
         the closest four to the model and ask it to answer
careful  the same as plain, with a prompt that spells out the rules (use only the
         context, say when it is missing, mention conflicting values)
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from support_rag import wands
from support_rag.answer import Assistant
from support_rag.catalog import Catalog
from support_rag.evidence import EvidencePicker
from support_rag.llm import LanguageModel, ModelUnavailable
from support_rag.search import Embedder

HERE = Path(__file__).parent
CHUNK_WORDS = 80
TOP_CHUNKS = 4

PLAIN_PROMPT = (
    "You are a helpful customer support assistant. "
    "Use the context to answer the customer's question in one or two sentences."
)
CAREFUL_PROMPT = (
    "You are a customer support assistant. Answer the customer's question in one or two "
    "sentences, using only the context below. If the context does not contain the answer, say "
    "that the listing doesn't say, and do not guess. If the context gives conflicting values, "
    "mention all of them. Never use outside knowledge."
)


class RawListings:
    """The listing the way WANDS ships it: name, raw spec string, description."""

    def __init__(self, raw_dir: Path) -> None:
        self.texts = {
            int(row["product_id"]): (
                row["product_name"],
                " ; ".join(row["product_features"].split("|")),
                row["product_description"],
            )
            for row in wands.read(raw_dir / "product.csv")
        }

    def chunks(self, product_id: int) -> list[str]:
        _, specs, description = self.texts[product_id]
        chunks = []
        for text in (specs, description):
            words = text.split()
            chunks += [
                " ".join(words[i : i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)
            ]
        return chunks


def tutorial_rag(
    prompt: str, listings: RawListings, embedder: Embedder, model: LanguageModel
) -> Callable[[dict], dict]:
    def ask(case: dict) -> dict:
        chunks = listings.chunks(case["product_id"])
        vectors = embedder.passages([case["question"], *chunks])
        best = np.argsort(-(vectors[1:] @ vectors[0]))[:TOP_CHUNKS]
        context = "\n\n".join(chunks[i] for i in best)
        name = listings.texts[case["product_id"]][0]
        content = f"Product: {name}\n\nContext:\n{context}\n\nQuestion: {case['question']}"
        try:
            text = model.text(
                [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
            )
        except ModelUnavailable as error:
            return {"status": "unavailable", "text": str(error)}
        return {"status": "answered", "text": text}

    return ask


def our_assistant(assistant: Assistant) -> Callable[[dict], dict]:
    def ask(case: dict) -> dict:
        product = assistant.catalog.product(case["product_id"])
        reply = assistant.answer(product, case["question"])
        source = reply.source
        return {
            "status": reply.status,
            "text": reply.text,
            "source": source and source.text,
            "source_spec": source and source.spec and source.spec.attribute,
            "failed_checks": reply.failed_checks,
            "facts": [fact.text for fact in reply.facts],
        }

    return ask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("system", choices=("ours", "plain", "careful"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", type=Path, help="another file of questions")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    embedder = Embedder(args.data / "models" / "embedder", threads=1)
    model = LanguageModel(args.url, args.model, timeout=180)
    if args.system == "ours":
        catalog = Catalog(args.data / "catalog.db")
        picker = EvidencePicker.load(embedder, args.data / "spec_names.npz")
        ask = our_assistant(Assistant(catalog, picker, model))
    else:
        prompt = PLAIN_PROMPT if args.system == "plain" else CAREFUL_PROMPT
        ask = tutorial_rag(prompt, RawListings(args.data / "raw"), embedder, model)

    path = args.cases or HERE / f"cases_{args.split}.jsonl"
    cases = [json.loads(line) for line in path.open()][: args.limit]

    def timed(case: dict) -> dict:
        start = time.perf_counter()
        reply = ask(case)
        return {**case, **reply, "seconds": round(time.perf_counter() - start, 2)}

    start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        replies = list(pool.map(timed, cases))
    out = args.out or HERE.parent / "results" / f"answers_{args.split}_{args.system}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(reply) + "\n" for reply in replies))
    print(f"{len(replies)} replies in {time.perf_counter() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
