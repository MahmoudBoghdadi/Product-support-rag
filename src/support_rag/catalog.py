"""Build the catalog database: products, their specs, and which specs disagree."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import wands
from .words import Splitter

SCHEMA = Path(__file__).with_name("schema.sql")

NUMBER = re.compile(r"-?\d+(\.\d+)?")
PLACEHOLDERS = {"", "-", ".", "n/a", "na", "tbd", "does not apply", "not applicable", "unknown"}

# Bookkeeping fields. Some are even labelled "internal only" by the supplier
# system, so they must not reach a customer.
INTERNAL = re.compile(
    r"internal(only)?-|internal$|qualityscore|sku|partnumber|keywords|eligiblefor|"
    r"^reasonfor|supplierintended|uniformpackaging|generalcertificate|wayfairexclusive|trending"
)

# WANDS gives numbers without units. A unit is listed here only if the listings'
# own text backs it up: eval/check_units.py compares each spec with the
# measurements written in the product name and description.
UNITS = [
    (
        "inches",
        re.compile(
            r"^(?!warranty|.*metric).*(width|height|depth|length|clearancefromfloor|diameter|"
            r"distancebetweenshelves|largestdimension|thickness)"
        ),
    ),
    ("pounds", re.compile(r"^(shelf|drawer)?weightcapacity")),
    ("minutes", re.compile(r"^estimatedtimetosetup$")),
    ("watts", re.compile(r"^(maximumwattageperbulb|wattage)$")),
]

# Names that promise a measurement.
NEEDS_UNIT = re.compile(r"weight|clearance|distance|projection|reach")


@dataclass(frozen=True)
class Spec:
    attribute: str
    label: str
    unit: str | None
    values: tuple[str, ...]
    disagrees: bool

    @property
    def needs_unit(self) -> bool:
        """A measurement whose unit is unknown. The customer is told so."""
        return (
            self.unit is None
            and is_number(self.values[0])
            and NEEDS_UNIT.search(self.attribute) is not None
        )

    def text(self) -> str:
        unit = f" {self.unit}" if self.unit and is_number(self.values[0]) else ""
        if self.needs_unit:
            unit = " (the listing gives no unit)"
        return f"{self.label}: {' / '.join(self.values)}{unit}"


@dataclass(frozen=True)
class Product:
    product_id: int
    name: str
    product_class: str
    category: str
    description: str


def is_number(value: str) -> bool:
    return NUMBER.fullmatch(value) is not None


def in_order(values: list[str]) -> tuple[str, ...]:
    return tuple(sorted(values, key=float) if all(map(is_number, values)) else values)


def unit_for(attribute: str) -> str | None:
    return next((unit for unit, pattern in UNITS if pattern.search(attribute)), None)


def parse_features(raw: str) -> list[tuple[str, str]]:
    """Split "a:1|a:1.0|b : red" into [("a", "1"), ("b", "red")]."""
    specs = {}
    for part in raw.split("|"):
        attribute, _, value = part.partition(":")
        attribute = attribute.strip().lower()
        value = " ".join(value.split()).lower()
        if not attribute or value in PLACEHOLDERS:
            continue
        if is_number(value):
            number = float(value)
            # 60 listings claim a weight capacity of 0. A size or a load of zero
            # is a field nobody filled in.
            if number == 0 and unit_for(attribute):
                continue
            value = f"{number:.10g}"
        specs[attribute, value] = None
    return list(specs)


def build(raw_dir: Path, db_path: Path) -> None:
    rows = list(wands.read(raw_dir / "product.csv"))
    splitter = Splitter(
        row[column]
        for row in rows
        for column in ("product_name", "product_class", "category hierarchy", "product_description")
    )
    specs = {int(row["product_id"]): parse_features(row["product_features"]) for row in rows}
    names = Counter(attribute for pairs in specs.values() for attribute, _ in pairs)
    ids = {name: i for i, (name, _) in enumerate(names.most_common(), start=1)}

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as db:
        db.executescript(SCHEMA.read_text())
        db.executemany(
            "insert into products values (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (
                    int(row["product_id"]),
                    " ".join(row["product_name"].split()),
                    row["product_class"].split("|")[0],
                    row["category hierarchy"],
                    " ".join(row["product_description"].split()),
                    row["rating_count"] or None,
                    row["average_rating"] or None,
                    row["review_count"] or None,
                )
                for row in rows
            ),
        )
        db.executemany(
            "insert into attributes values (?, ?, ?, ?, ?)",
            (
                (i, name, splitter.label(name), unit_for(name), bool(INTERNAL.search(name)))
                for name, i in ids.items()
            ),
        )
        db.executemany(
            "insert into specs values (?, ?, ?, ?)",
            (
                (product_id, ids[attribute], value, float(value) if is_number(value) else None)
                for product_id, pairs in specs.items()
                for attribute, value in pairs
            ),
        )
    db.close()


class Catalog:
    """Read-only access for the service."""

    def __init__(self, db_path: Path) -> None:
        self.uri = f"file:{db_path}?mode=ro"
        self.local = threading.local()

    @property
    def db(self) -> sqlite3.Connection:
        # One connection per thread. Sharing one fails when two requests meet.
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.uri, uri=True)
        return self.local.db

    def product(self, product_id: int) -> Product | None:
        row = self.db.execute(
            "select product_id, name, class, category, description from products "
            "where product_id = ?",
            (product_id,),
        ).fetchone()
        return Product(*row) if row else None

    def specs(self, product_id: int) -> list[Spec]:
        rows = self.db.execute(
            """
            select a.name, a.label, a.unit, group_concat(s.value, char(31)), g.disagrees
            from specs s
            join attributes a using (attribute_id)
            join spec_groups g using (product_id, attribute_id)
            where s.product_id = ? and not a.internal
            group by a.attribute_id
            order by a.attribute_id
            """,
            (product_id,),
        )
        return [
            Spec(name, label, unit, in_order(values.split("\x1f")), bool(disagrees))
            for name, label, unit, values, disagrees in rows
        ]
