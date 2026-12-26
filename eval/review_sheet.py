"""Draw 100 test replies for a person to check, without showing the script's grade.

Writes a spreadsheet with the question, the reply, everything the listing says
about the topic, and an empty "right?" column. Once that column is filled in
(y or n), --compare shows how often the person and score_answers.py agree.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from score_answers import KINDS, grade
from support_rag.catalog import Catalog

COLUMNS = [
    "id",
    "product",
    "question",
    "reply",
    "facts the model was shown",
    "right? (y/n)",
    "note",
]


def write(cases: list[dict], catalog: Catalog, path: Path, n: int) -> None:
    rng = random.Random(7)
    picked = []
    for kind in KINDS:
        group = [case for case in cases if case["kind"] == kind]
        picked += rng.sample(group, round(n * len(group) / len(cases)))
    rng.shuffle(picked)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        sheet = csv.writer(f)
        sheet.writerow(COLUMNS)
        for case in picked:
            name = catalog.product(case["product_id"]).name
            facts = "\n".join(case["facts"])
            sheet.writerow([case["id"], name, case["question"], case["text"], facts, "", ""])
    print(f"{len(picked)} replies -> {path}")


def compare(cases: list[dict], path: Path) -> None:
    by_id = {case["id"]: case for case in cases}
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if row[COLUMNS[5]].strip()]
    differ = []
    for row in rows:
        person = row[COLUMNS[5]].strip().lower().startswith("y")
        if person != (grade(by_id[row["id"]]) == "right"):
            differ.append(row)
    print(f"{len(rows)} checked by a person, {len(rows) - len(differ)} graded the same way")
    for row in differ:
        print(f"- {row['id']}: {row['question']} -> {row['reply']} ({row['note']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--replies", type=Path, default=Path("results/answers_test_ours.jsonl"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("-n", type=int, default=100)
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.replies.open()]
    if args.compare:
        compare(cases, args.sheet)
    else:
        write(cases, Catalog(args.data / "catalog.db"), args.sheet, args.n)


if __name__ == "__main__":
    main()
