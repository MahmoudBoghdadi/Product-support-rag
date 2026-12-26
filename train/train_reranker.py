"""Fine-tune the reranker on Wayfair's human ratings and export it to ONNX.

Starts from a small cross-encoder trained on web search (22 million parameters)
and teaches it what Wayfair's raters meant by a good match: 1 for Exact, 0.5 for
Partial, 0 for Irrelevant. Only training queries are used. Queries of the same
product class always land in the same split, so the test queries ask for kinds of
products the model never trained on.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from ratings import load_queries
from support_rag.search import load_rows, passage_text

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def sample_pairs(queries, position, per_query: int, rng: random.Random) -> list[tuple]:
    """The same number of products for every query, spread over the three ratings."""
    pairs = []
    for query in queries:
        by_gain = {}
        for product_id, gain in query.gains.items():
            by_gain.setdefault(gain, []).append(product_id)
        for gain, product_ids in by_gain.items():
            count = min(len(product_ids), per_query // len(by_gain))
            pairs += [(query.text, position[p], gain) for p in rng.sample(product_ids, count)]
    rng.shuffle(pairs)
    return pairs


def batches(pairs: list[tuple], passages: list[str], size: int) -> list[list[tuple]]:
    """Group pairs of similar length, so little time goes into padding."""
    grouped = []
    for start in range(0, len(pairs), size * 50):
        block = sorted(pairs[start : start + size * 50], key=lambda p: len(passages[p[1]]))
        grouped += [block[i : i + size] for i in range(0, len(block), size)]
    random.shuffle(grouped)
    return grouped


def export(model, tokenizer, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    example = tokenizer([("a", "b")], return_tensors="pt")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(
        model,
        tuple(example[name] for name in names),
        str(folder / "model.onnx"),
        input_names=names,
        output_names=["scores"],
        dynamic_axes={name: {0: "batch", 1: "length"} for name in names} | {"scores": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    # 8-bit weights: a quarter of the size, and faster on a CPU.
    full = folder / "model.onnx"
    small = folder / "model.int8.onnx"
    quantize_dynamic(full, small, weight_type=QuantType.QInt8)
    small.replace(full)
    tokenizer.save_pretrained(folder / "tokenizer")
    shutil.copy(folder / "tokenizer" / "tokenizer.json", folder / "tokenizer.json")
    shutil.rmtree(folder / "tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("models/reranker"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--per-query", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    product_ids, rows = load_rows(args.data / "catalog.db")
    passages = [passage_text(row) for row in rows]
    position = {int(p): i for i, p in enumerate(product_ids)}
    queries = [q for q in load_queries(args.data / "raw") if q.split == "train"]

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REVISION)
    if args.epochs:
        fine_tune(model, tokenizer, queries, passages, position, args)
    export(model, tokenizer, args.out)
    print("saved", args.out)


def fine_tune(model, tokenizer, queries, passages, position, args) -> None:
    rng = random.Random(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    steps = args.epochs * math.ceil(
        len(sample_pairs(queries, position, args.per_query, random.Random(0))) / args.batch_size
    )
    warmup = steps // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / (steps - warmup)))
    )
    model.train()
    step, started, losses = 0, time.time(), []
    for epoch in range(args.epochs):
        pairs = sample_pairs(queries, position, args.per_query, rng)
        for batch in batches(pairs, passages, args.batch_size):
            encoded = tokenizer(
                [b[0] for b in batch],
                [passages[b[1]] for b in batch],
                truncation="only_second",
                max_length=args.max_length,
                padding=True,
                return_tensors="pt",
            )
            target = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            loss = loss_fn(model(**encoded).logits.squeeze(1), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                pace = (time.time() - started) / step
                print(
                    f"epoch {epoch + 1} step {step}/{steps} loss {np.mean(losses[-50:]):.4f} "
                    f"{pace:.2f} s/step",
                    flush=True,
                )


if __name__ == "__main__":
    main()
