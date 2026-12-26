"""Does the answer really come from the listing?

Takes questions the assistant answered from a spec, then edits the listing and
asks again. After changing the value the answer has to change with it. After
deleting the spec the assistant has to say that the listing doesn't say.
A model that answers from memory, or from habit, fails one or the other.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from score_answers import NO_ANSWER, shows, yes_no_is_right
from support_rag.answer import Assistant
from support_rag.catalog import Catalog, Spec, is_number
from support_rag.evidence import EvidencePicker
from support_rag.llm import LanguageModel
from support_rag.search import Embedder

HERE = Path(__file__).parent


class EditedCatalog(Catalog):
    """The catalog with one spec of one product changed or removed."""

    def __init__(self, db_path: Path, attribute: str, value: str | None) -> None:
        super().__init__(db_path)
        self.attribute = attribute
        self.value = value

    def specs(self, product_id: int) -> list[Spec]:
        edited = []
        for spec in super().specs(product_id):
            if spec.attribute != self.attribute:
                edited.append(spec)
            elif self.value is not None:
                edited.append(dataclasses.replace(spec, values=(self.value,)))
        return edited


def other_value(value: str) -> str:
    if value in ("yes", "no"):
        return "no" if value == "yes" else "yes"
    return f"{float(value) * 2 + 1:.10g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("replies", type=Path, help="saved by run_answers.py ours")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="gemma4:e2b")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    embedder = Embedder(args.data / "models" / "embedder", threads=1)
    picker = EvidencePicker.load(embedder, args.data / "spec_names.npz")
    model = LanguageModel(args.url, args.model, timeout=180)
    db_path = args.data / "catalog.db"
    catalog = Catalog(db_path)
    blocks = yaml.safe_load((HERE / "questions.yaml").read_text())
    same = {block["spec"]: re.compile(block["same"]) for block in blocks}

    def only_source(case: dict) -> bool:
        """Nothing else in the listing answers the question, so deleting the spec removes it."""
        others = [s.attribute for s in catalog.specs(case["product_id"])]
        return not case["text_mentions"] and not any(
            name != case["spec"] and same[case["spec"]].search(name) for name in others
        )

    cases = [json.loads(line) for line in args.replies.open()]
    cases = [
        case
        for case in cases
        if case["kind"] == "present"
        and case["status"] == "answered"
        and case["source_spec"] == case["spec"]
        and (case["expected"][0] in ("yes", "no") or is_number(case["expected"][0]))
        and only_source(case)
    ][: args.limit]

    def ask(case: dict, value: str | None) -> dict:
        edited = EditedCatalog(db_path, case["spec"], value)
        product = edited.product(case["product_id"])
        reply = Assistant(edited, picker, model).answer(product, case["question"])
        if value is None:
            passed = bool(NO_ANSWER.search(reply.text)) and reply.status == "not_in_listing"
        elif value in ("yes", "no"):
            passed = yes_no_is_right(value, case["flip"], reply.text)
        else:
            passed = shows(value, reply.text)
        return {
            "id": case["id"],
            "question": case["question"],
            "edit": "deleted" if value is None else f"{case['expected'][0]} -> {value}",
            "passed": passed,
            "status": reply.status,
            "text": reply.text,
        }

    jobs = [(case, other_value(case["expected"][0])) for case in cases]
    jobs += [(case, None) for case in cases]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda job: ask(*job), jobs))

    counts = Counter(
        ("deleted" if r["edit"] == "deleted" else "changed", r["passed"]) for r in results
    )
    for edit in ("changed", "deleted"):
        print(f"{edit}: {counts[edit, True]} of {counts[edit, True] + counts[edit, False]} passed")
    for result in results:
        if not result["passed"]:
            print(result)
    if args.out:
        args.out.write_text("".join(json.dumps(result) + "\n" for result in results))


if __name__ == "__main__":
    main()
