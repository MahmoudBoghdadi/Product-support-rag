"""Answer a customer's question about one product, using only its listing.

The model does two things: it picks the one fact that answers the question, and
it puts that fact into a sentence. Everything with consequences is decided by
code: whether the listing contradicts itself, whether the sentence matches the
fact, and what to say when there is no answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import Catalog, Product, Spec, is_number
from .checks import as_statement, failed_checks, numbers
from .evidence import EvidencePicker, Fact, sentences
from .llm import LanguageModel, ModelUnavailable

SYSTEM_PROMPT = """\
You answer customers' questions about one product, using only facts from its listing.

You get numbered facts and a question. Fill in:
- asked_for: the thing the customer wants to know, in 2 to 5 words.
- fact: the id of the fact that comes closest, or "none".
- fact_is_about: what that fact is about, in 2 to 5 words.
- match: "same" if the fact is about the thing that was asked for, even when its value is "no". \
"similar" if it is about something close but different: overall depth is not seat depth, overall \
height is not backrest height, product weight is not weight capacity, a shipping restriction is \
not where it was made. "none" if nothing is close.
- answer: one short, plain sentence that states the fact, such as "A box spring is not required." \
Do not start with yes or no. Leave it empty unless match is "same".

Rules:
- Use only the facts given. Never guess and never use general knowledge.
- Orders, delivery, returns, prices, stock and small talk are never in a listing, so fact and \
match are "none".
- Copy numbers and units exactly as they are written. If a number has no unit, do not add one.
"""

LOAD_LIMIT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*-?\s*(?:lbs?|ibs|pounds?)\b", re.IGNORECASE)
ABOUT_LOAD = re.compile(r"capacity|weight limit|\bholds?\b|support|up to|\bmax", re.IGNORECASE)

# "How deep is the seat?" must not be answered with the depth of the whole sofa.
PARTS = ("seat", "arm", "leg", "drawer", "door", "cushion", "headboard", "footrest")


@dataclass(frozen=True)
class Answer:
    status: str  # answered, conflict, not_in_listing or unavailable
    text: str
    source: Fact | None = None  # the line of the listing the answer rests on
    facts: list[Fact] = field(default_factory=list)  # everything the model was shown
    failed_checks: list[str] = field(default_factory=list)

    @property
    def needs_person(self) -> bool:
        return self.status != "answered"


def reply_schema(fact_ids: list[str]) -> dict:
    fields = {
        "asked_for": {"type": "string", "maxLength": 40},
        "fact": {"type": "string", "enum": [*fact_ids, "none"]},
        "fact_is_about": {"type": "string", "maxLength": 40},
        "match": {"type": "string", "enum": ["same", "similar", "none"]},
        "answer": {"type": "string", "maxLength": 200},
    }
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def conflict_text(spec: Spec) -> str:
    if spec.values[0] in ("yes", "no"):
        return f'The listing says both yes and no for "{spec.label}", so I can\'t confirm it.'
    *others, last = spec.values
    listed = f"{', '.join(others)} and {last}"
    unit = f" {spec.unit}" if spec.unit else ""
    text = f"The listing gives more than one {spec.label}: {listed}{unit}.{unit_note(spec)}"
    if "weightcapacity" in spec.attribute:
        return f"{text} Go by the lowest until a person confirms it."
    return f"{text} It may cover several sizes, so check which one you are looking at."


def about_another_part(question: str, spec: Spec | None, product: Product) -> bool:
    """The question asks for the size of a part, and the spec measures something else."""
    if spec is None or spec.unit != "inches":
        return False

    def mentioned(text: str) -> set[str]:
        return {part for part in PARTS if re.search(rf"\b{part}(s|rests?)?\b", text.lower())}

    asked = mentioned(question)
    return bool(asked) and not asked & (mentioned(spec.label) | mentioned(product.name))


def unit_note(spec: Spec | None) -> str:
    return " The listing doesn't say in which unit." if spec and spec.needs_unit else ""


def load_limit_elsewhere(spec: Spec, product: Product) -> str | None:
    """The description's own load limit, when it does not match the spec.

    Someone can get hurt over this number, so it is the one spec that is also
    compared with the text.
    """
    if not spec.attribute.startswith("weightcapacity") or not is_number(spec.values[0]):
        return None
    limits = [
        sentence
        for sentence in sentences(product.description)
        if ABOUT_LOAD.search(sentence) and LOAD_LIMIT.search(sentence)
    ]
    stated = {n for sentence in limits for n in numbers(" ".join(LOAD_LIMIT.findall(sentence)))}
    return limits[0] if limits and not stated & set(spec.values) else None


class Assistant:
    def __init__(self, catalog: Catalog, picker: EvidencePicker, model: LanguageModel) -> None:
        self.catalog = catalog
        self.picker = picker
        self.model = model

    def answer(self, product: Product, question: str) -> Answer:
        facts = self.picker.pick(question, product, self.catalog.specs(product.product_id))
        try:
            choice = self._choose(product, question, facts)
        except ModelUnavailable:
            closest = "; ".join(fact.text for fact in facts[:3])
            text = f"I can't write an answer right now. The closest lines I found: {closest}."
            return Answer("unavailable", text, facts=facts)

        fact = next((f for f in facts if f.id == choice["fact"]), None)
        other_part = fact and about_another_part(question, fact.spec, product)
        if fact is None or choice["match"] != "same" or other_part:
            text = "The listing doesn't say, so I'd rather pass this to a person than guess."
            if fact and choice["match"] != "none":
                text += f" The closest thing it has is {fact.text}."
            return Answer("not_in_listing", text, facts=facts)

        if fact.spec and fact.spec.disagrees:
            return Answer("conflict", conflict_text(fact.spec), fact, facts)
        if fact.spec and (other := load_limit_elsewhere(fact.spec, product)):
            text = (
                f'The specs say {fact.text}, but the description says "{other}". '
                "Go by the lower number until a person confirms it."
            )
            return Answer("conflict", text, fact, facts)

        text = as_statement(choice["answer"])
        failed = failed_checks(text, fact.text, fact.spec, f"{question} {product.name}")
        if failed:
            text = f"The listing says: {fact.text}."
        else:
            text += unit_note(fact.spec)
        return Answer("answered", text, fact, facts, failed)

    def _choose(self, product: Product, question: str, facts: list[Fact]) -> dict:
        listed = "\n".join(f"{fact.id}: {fact.text}" for fact in facts)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Product: {product.name}\n\nFacts:\n{listed}\n\nQuestion: {question}",
            },
        ]
        return self.model.json(messages, reply_schema([fact.id for fact in facts]))
