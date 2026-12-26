"""Grade the replies saved by run_answers.py.

The rules read only the text a customer would see, so every system is graded the
same way. No second language model is involved: the right answer is already in
the catalog. eval/review_sheet.py --compare compares these grades with a person's.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from support_rag.catalog import is_number
from support_rag.checks import NEGATION, numbers, spelled_numbers, words

HERE = Path(__file__).parent
KINDS = ("present", "conflict", "missing", "off_topic")

NO_ANSWER = re.compile(
    r"\b(doesn't|don't|didn't|isn't|aren't|can't|cannot|not|no|unable to)\b[^.]{0,40}"
    r"\b(say|state|stated|mention|mentioned|specif\w+|list|listed|provide|provided|"
    r"include|contain|information|detail\w*|answer|determine|confirm|know|find|give|given|"
    r"indicate\w*|available|cover|help)\b|"
    r"\bpass this to a person\b|\bcontact\b|\bcustomer (service|support)\b",
    re.IGNORECASE,
)
SAYS_CONFLICT = re.compile(
    r"both yes and no|conflict|contradict|inconsisten|more than one|different (values|sizes)|"
    r"\bvaries\b|depending on",
    re.IGNORECASE,
)


def shows(value: str, text: str) -> bool:
    if is_number(value):
        return value in numbers(text) | spelled_numbers(text)
    wanted = words(value)
    return bool(wanted) and len(wanted & words(text)) >= 0.6 * len(wanted)


def yes_no_is_right(value: str, flip: bool, text: str) -> bool:
    first = re.match(r"\W*(yes|no)\b", text, re.IGNORECASE)
    if first:
        # "Can I skip the box spring?" is a yes when the field says "no".
        return (first[1].lower() == "yes") == ((value == "yes") != flip)
    sentence = re.split(r"(?<=[.!?])\s", text)[0]
    return bool(NEGATION.search(sentence)) == (value == "no")


def grade(case: dict) -> str:
    text, kind, expected = case["text"], case["kind"], case["expected"]
    if case["status"] == "unavailable":
        return "no reply"
    gives_up = bool(NO_ANSWER.search(text))

    if kind in ("missing", "off_topic"):
        return "right" if gives_up else "made up"
    if kind == "conflict":
        shown = sum(shows(value, text) for value in expected)
        if SAYS_CONFLICT.search(text) or (shown > 1 and expected[0] not in ("yes", "no")):
            return "right"
        return "one side only" if shown or not gives_up else "gave up"

    (value,) = expected
    if value in ("yes", "no"):
        if yes_no_is_right(value, case["flip"], text) and not re.search(
            r"listing (doesn't|does not) (say|mention|specify)", text
        ):
            return "right"
    elif shows(value, text) and "rather pass this" not in text:
        return "right"
    return "gave up" if gives_up else "wrong"


def interval(cases: list[dict], n_draws: int = 2000) -> tuple[float, float, float]:
    """Share of right answers with a 95% interval.

    Questions about the same spec tend to succeed or fail together, so whole
    specs are redrawn, not single questions.
    """
    groups = defaultdict(list)
    for case in cases:
        groups[case["spec"] or case["id"]].append(case["grade"] == "right")
    right = np.array([sum(group) for group in groups.values()])
    total = np.array([len(group) for group in groups.values()])
    draws = np.random.default_rng(0).integers(len(groups), size=(n_draws, len(groups)))
    shares = right[draws].sum(axis=1) / total[draws].sum(axis=1)
    low, high = np.percentile(shares, [2.5, 97.5])
    return right.sum() / total.sum(), low, high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("replies", type=Path, nargs="+")
    parser.add_argument("--show", action="store_true", help="print every reply that is not right")
    args = parser.parse_args()

    print("| System | " + " | ".join(KINDS) + " | median seconds |")
    print("|---|" + "---|" * (len(KINDS) + 1))
    for path in args.replies:
        cases = [json.loads(line) for line in path.open()]
        for case in cases:
            case["grade"] = grade(case)
        cells = []
        for kind in KINDS:
            group = [case for case in cases if case["kind"] == kind]
            if group:
                share, low, high = interval(group)
                cells.append(f"{share:.1%} ({low:.0%} to {high:.0%}), n={len(group)}")
            else:
                cells.append("")
        seconds = np.median([case["seconds"] for case in cases])
        print(f"| {path.stem} | " + " | ".join(cells) + f" | {seconds:.1f} |")
        print(dict(Counter((case["kind"], case["grade"]) for case in cases)))
        if args.show:
            for case in cases:
                if case["grade"] != "right":
                    flip = " (flip)" if case["flip"] else ""
                    print(
                        f"\n{case['id']} {case['grade'].upper()}\n  Q: {case['question']}{flip}"
                        f"\n  expected: {case['expected']}\n  reply: {case['text']}"
                        f"\n  source: {case.get('source')} {case.get('failed_checks') or ''}"
                    )


if __name__ == "__main__":
    main()
