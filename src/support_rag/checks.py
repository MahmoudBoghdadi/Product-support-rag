"""Check a sentence the model wrote against the one fact it points to.

Plain code, no model. If any check fails, the customer gets the listing's own
line instead of the sentence.
"""

from __future__ import annotations

import re

from .catalog import Spec, is_number

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}  # fmt: skip

UNIT_WORDS = {
    "inches": ("inches", "inch", '"', "''"),  # not "in", because of "3 in total"
    "feet": ("feet", "foot", "ft", "'"),
    "centimeters": ("centimeters", "centimeter", "cm"),
    "millimeters": ("millimeters", "millimeter", "mm"),
    "pounds": ("pounds", "pound", "lbs", "lb", "ibs"),
    "kilograms": ("kilograms", "kilogram", "kg", "kgs"),
    "watts": ("watts", "watt", "w"),
    "minutes": ("minutes", "minute", "min", "mins"),
    "hours": ("hours", "hour", "hrs", "hr"),
    "years": ("years", "year"),
}
UNIT_OF = {word: unit for unit, words in UNIT_WORDS.items() for word in words}

NUMBER = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+")
MEASUREMENT = re.compile(
    rf"({NUMBER.pattern})[\s-]*("
    + "|".join(sorted((re.escape(word) for word in UNIT_OF), key=len, reverse=True))
    + r")(?![a-z])",
    re.IGNORECASE,
)
NEGATION = re.compile(r"\b(not|no|never|none|without|cannot)\b|n't\b", re.IGNORECASE)
LEADING_YES_NO = re.compile(r"^(yes|no)\s*[,.!:;-]+\s*", re.IGNORECASE)


def numbers(text: str) -> set[str]:
    """{"1200", "2.5"} for "holds 1,200 lb on 2.50 inch legs"."""
    return {f"{float(n.replace(',', '')):.10g}" for n in NUMBER.findall(text)}


def spelled_numbers(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {NUMBER_WORDS[word] for word in words if word in NUMBER_WORDS}


def measurements(text: str) -> set[tuple[str, str]]:
    return {
        (f"{float(number.replace(',', '')):.10g}", UNIT_OF[unit.lower()])
        for number, unit in MEASUREMENT.findall(text)
    }


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def as_statement(sentence: str) -> str:
    """Drop a leading yes or no, so the sentence states the fact and nothing else.

    "Can I skip the box spring?" and "Do I need a box spring?" want opposite
    words, but "A box spring is not required." is right for both.
    """
    sentence = LEADING_YES_NO.sub("", sentence.strip())
    return sentence[:1].upper() + sentence[1:]


def failed_checks(sentence: str, fact_text: str, spec: Spec | None, allowed_text: str) -> list[str]:
    """Names of the checks the sentence fails. An empty list means it may be shown.

    allowed_text is the question and the product name: a number may be repeated
    from there, but only the fact can introduce one.
    """
    failed = []
    found = numbers(sentence)

    if not sentence:
        failed.append("empty")
    if found - numbers(fact_text) - numbers(allowed_text):
        failed.append("new number")

    stated = measurements(fact_text)
    if spec and spec.unit:
        stated |= {(value, spec.unit) for value in spec.values}
    if any(m not in stated for m in measurements(sentence) if m[0] in numbers(fact_text)):
        failed.append("new unit")

    if spec is None:
        if bool(NEGATION.search(sentence)) != bool(NEGATION.search(fact_text)):
            failed.append("yes or no")
    elif spec.values in (("yes",), ("no",)):
        if bool(NEGATION.search(sentence)) != (spec.values == ("no",)):
            failed.append("yes or no")
    else:
        for value in spec.values:
            if is_number(value):
                present = value in found | spelled_numbers(sentence)
            else:
                present = words(value) <= words(sentence)
            if not present:
                failed.append("value left out")
                break
    return failed
