"""Where the raw WANDS files come from, and how to read them.

The commit is pinned and every file has a known hash, so the numbers in the
README always come from the same data.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

COMMIT = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
BASE_URL = f"https://raw.githubusercontent.com/wayfair/WANDS/{COMMIT}/dataset"
SHA256 = {
    "product.csv": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "query.csv": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "label.csv": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
}


def read(path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(10**9)
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")
