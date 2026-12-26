"""Build the fixed set of test questions from the question bank and the catalog.

Because the right answer comes from the database, every case can be graded
without a person or a second model:

present   the listing has one value, the answer must match it
conflict  the listing disagrees with itself, the answer must say so
missing   listings of this kind usually have the spec but this one does not,
          the answer must say so instead of reaching for a similar spec
off_topic orders, returns, chit-chat: hand over to a person
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PER_SPEC = 4
CONFLICTS_PER_SPEC = 8
MIN_CLASS_SHARE = 0.3
MIN_CLASS_SIZE = 40


class Listings:
    def __init__(self, db_path: Path) -> None:
        db = sqlite3.connect(db_path)
        self.text = {
            pid: f"{name} . {description}"
            for pid, name, description in db.execute(
                "select product_id, name, description from products"
            )
        }
        self.product_class = dict(db.execute("select product_id, class from products"))
        self.specs: dict[int, dict[str, list[str]]] = defaultdict(dict)
        self.disagrees: set[tuple[int, str]] = set()
        for pid, name, values, disagrees in db.execute(
            """
            select s.product_id, a.name, group_concat(s.value, char(31)), g.disagrees
            from specs s
            join attributes a using (attribute_id)
            join spec_groups g using (product_id, attribute_id)
            group by s.product_id, s.attribute_id
            """
        ):
            self.specs[pid][name] = values.split("\x1f")
            if disagrees:
                self.disagrees.add((pid, name))
        self.by_class: dict[str, list[int]] = defaultdict(list)
        for pid, product_class in self.product_class.items():
            self.by_class[product_class].append(pid)

    def usual_classes(self, spec: str) -> list[str]:
        """Product classes where shoppers would expect this spec to be filled in."""
        usual = []
        for product_class, pids in self.by_class.items():
            if product_class and len(pids) >= MIN_CLASS_SIZE:
                share = sum(spec in self.specs[pid] for pid in pids) / len(pids)
                if share >= MIN_CLASS_SHARE:
                    usual.append(product_class)
        return usual


def spread(rng: random.Random, pids: list[int], listings: Listings, n: int) -> list[int]:
    """Pick n products from as many different product classes as possible."""
    groups = defaultdict(list)
    for pid in pids:
        groups[listings.product_class[pid]].append(pid)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    rng.shuffle(order)
    picked = []
    while len(picked) < n and any(groups.values()):
        for product_class in order:
            if groups[product_class] and len(picked) < n:
                picked.append(groups[product_class].pop())
    return picked


def cases_for(block: dict, listings: Listings, rng: random.Random, used: set[int]) -> list[dict]:
    spec = block["spec"]
    same = re.compile(block["same"])
    mentions = re.compile(block["mentions"], re.IGNORECASE)
    asks = [{"q": a} if isinstance(a, str) else a for a in block["ask"]]

    only = re.compile(block.get("only", ""), re.IGNORECASE)

    def asked_about(pid: int) -> bool:
        return pid not in used and bool(only.search(listings.product_class[pid]))

    present: dict[str, list[int]] = defaultdict(list)
    conflict = []
    for pid, specs in listings.specs.items():
        if spec not in specs or not asked_about(pid):
            continue
        if (pid, spec) in listings.disagrees:
            conflict.append(pid)
        elif len(specs[spec]) == 1:
            # Keep yes and no answers balanced, so "always no" does not score well.
            value = specs[spec][0]
            is_yes_no = value in ("yes", "no")
            if is_yes_no == block["answer"].startswith("yes"):
                present[value if is_yes_no else "other"].append(pid)

    missing = [
        pid
        for product_class in listings.usual_classes(spec)
        for pid in listings.by_class[product_class]
        if asked_about(pid)
        and listings.specs[pid]
        and not any(name == spec or same.search(name) for name in listings.specs[pid])
        and not mentions.search(listings.text[pid])
    ]

    cases = []

    def add(kind: str, pids: list[int]) -> None:
        for i, pid in enumerate(pids):
            ask = asks[i % len(asks)]
            used.add(pid)
            cases.append(
                {
                    "id": f"{spec}/{kind}/{i + 1}",
                    "kind": kind,
                    "spec": spec,
                    "product_id": pid,
                    "question": ask["q"],
                    "flip": ask.get("flip", False),
                    "expected": listings.specs[pid].get(spec, []),
                    "text_mentions": bool(mentions.search(listings.text[pid])),
                }
            )

    per_answer = max(1, PER_SPEC // len(present)) if present else 0
    picked = [spread(rng, pids, listings, per_answer) for _, pids in sorted(present.items())]
    # Alternate yes and no so both meet every phrasing.
    add("present", [pid for group in zip(*picked, strict=False) for pid in group][:PER_SPEC])
    if len(conflict) >= 10:
        add("conflict", spread(rng, conflict, listings, CONFLICTS_PER_SPEC))
    add("missing", spread(rng, missing, listings, PER_SPEC))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/catalog.db"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    listings = Listings(args.db)
    blocks = yaml.safe_load((HERE / "questions.yaml").read_text())
    off_topic = yaml.safe_load((HERE / "off_topic.yaml").read_text())
    for split in ("dev", "test"):
        rng = random.Random(f"{args.seed}-{split}")
        used: set[int] = set()
        cases = []
        for block in blocks:
            if block["split"] == split:
                cases += cases_for(block, listings, rng, used)
        pids = sorted(set(listings.specs) - used)
        cases += [
            {
                "id": f"off_topic/{i + 1}",
                "kind": "off_topic",
                "spec": None,
                "product_id": rng.choice(pids),
                "question": question,
                "flip": False,
                "expected": [],
                "text_mentions": False,
            }
            for i, question in enumerate(off_topic[split])
        ]
        path = HERE / f"cases_{split}.jsonl"
        path.write_text("".join(json.dumps(case) + "\n" for case in cases))
        counts = defaultdict(int)
        for case in cases:
            counts[case["kind"]] += 1
        print(split, len(cases), dict(counts))


if __name__ == "__main__":
    main()
