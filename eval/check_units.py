"""Check the units in catalog.UNITS against the listings' own text.

WANDS says "overallwidth-sidetoside : 35" and leaves the unit out. If the same
listing's name or description says 35 inches (35'', 35 in), that counts as one
confirmation. The report shows, for each spec with a unit, how often the number
turned up in the text and which unit stood next to it.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

MEASUREMENT = re.compile(
    r"(\d+(?:\.\d+)?)\s*-?\s*"
    r"(?:(?P<inches>''|\"|inch(?:es)?\b|in\b)|(?P<feet>'|feet\b|foot\b|ft\b)|"
    r"(?P<centimeters>cm\b|centimet)|(?P<millimeters>mm\b)|"
    r"(?P<pounds>lbs?\b|ibs\b|pounds?\b)|(?P<kilograms>kgs?\b|kilogram)|"
    r"(?P<watts>w\b|watts?\b)|(?P<minutes>min\b|mins\b|minutes?\b)|(?P<hours>hours?\b|hrs?\b))"
)


def confirmations(db: sqlite3.Connection) -> dict[tuple[str, str], Counter]:
    measured: dict[int, dict[float, set[str]]] = {}
    for product_id, text in db.execute(
        "select product_id, lower(name || ' ' || description) from products"
    ):
        found = defaultdict(set)
        for match in MEASUREMENT.finditer(text):
            found[float(match[1])].add(match.lastgroup)
        measured[product_id] = found

    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for product_id, name, unit, number in db.execute(
        "select s.product_id, a.name, a.unit, s.number from specs s "
        "join attributes a using (attribute_id) where a.unit is not null and s.number is not null"
    ):
        count = counts[unit, name]
        count["values"] += 1
        count.update(measured[product_id].get(number, ()))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/catalog.db"))
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()

    counts = confirmations(sqlite3.connect(args.db))
    totals: dict[str, Counter] = defaultdict(Counter)
    for (unit, _), count in counts.items():
        totals[unit].update(count)
    for unit, count in totals.items():
        in_text = sum(n for name, n in count.items() if name != "values")
        print(f"{unit}: {count['values']} values, {in_text} in the text, {count[unit]} as {unit}")

    print("\nspec | values | found with this unit | found with another unit")
    by_size = sorted(counts.items(), key=lambda item: -item[1]["values"])
    for (unit, name), count in by_size[: args.top]:
        other = {k: n for k, n in count.items() if k not in ("values", unit)}
        print(f"{name} | {count['values']} | {count[unit]} {unit} | {other or ''}")


if __name__ == "__main__":
    main()
