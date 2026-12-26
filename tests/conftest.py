"""A three-product catalog in the WANDS format, and stand-ins for both models."""

from __future__ import annotations

import csv
import re
import zlib

import numpy as np
import pytest

from support_rag import catalog
from support_rag.answer import Assistant
from support_rag.catalog import Catalog
from support_rag.evidence import EvidencePicker
from support_rag.llm import ModelUnavailable

BED, STOOL, SHELF = 1, 2, 3

PRODUCTS = [
    {
        "product_id": BED,
        "product_name": "oak platform bed",
        "product_class": "Beds",
        "category hierarchy": "Furniture / Bedroom Furniture / Beds",
        "product_description": "a solid oak bed for a calm bedroom . ships in two boxes .",
        "product_features": "boxspringrequired:no|overallwidth-sidetoside:63.0|"
        "overallwidth-sidetoside:79|weightcapacity:500|headboardincluded:yes|"
        "supplierintendedandapproveduse:residential use|overallproductweight:120",
    },
    {
        "product_id": STOOL,
        "product_name": "metal counter stool",
        "product_class": "Bar Stools",
        "category hierarchy": "Furniture / Kitchen Furniture / Bar Stools",
        "product_description": "swivel seat for the counter . it holds up to 250 lbs .",
        "product_features": "swivel:yes|swivel:no|seatheight-floortoseat:26|weightcapacity:300|"
        "framematerial:metal|weightcapacity:300.0",
    },
    {
        "product_id": SHELF,
        "product_name": "pine wall shelf",
        "product_class": "Wall Shelves",
        "category hierarchy": "Storage / Wall Shelves",
        "product_description": "a small pine shelf .",
        "product_features": "weightcapacity:0|color:natural|numberofshelves:2|warrantylength:2",
    },
]

VOCABULARY = (
    "box spring required overall width weight capacity headboard included product supplier "
    "intended and approved use swivel seat height floor to seat frame material color number of "
    "shelves warranty length side to side"
)


class WordEmbedder:
    """Texts that share words get similar vectors. Good enough for three products."""

    def passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.full((len(texts), 256), 1e-6)
        for row, text in zip(vectors, texts, strict=True):
            for word in re.findall(r"[a-z]+", text.lower()):
                row[zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def query(self, text: str) -> np.ndarray:
        return self.passages([text])[0]


class ScriptedModel:
    """Replies with what the test tells it to, about the fact that contains `about`."""

    def __init__(self) -> None:
        self.about = ""
        self.match = "same"
        self.sentence = ""
        self.down = False
        self.calls = 0

    def json(self, messages: list[dict], schema: dict, max_tokens: int = 200) -> dict:
        self.calls += 1
        if self.down:
            raise ModelUnavailable("down")
        lines = messages[-1]["content"].splitlines()
        fact = next(
            (line.split(":")[0] for line in lines if self.about and self.about in line), "none"
        )
        return {"fact": fact, "match": self.match, "answer": self.sentence}

    def ready(self) -> bool:
        return not self.down


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    # The label splitter learns words from the listings, so repeat the ones it needs.
    filler = {**PRODUCTS[2], "product_id": 4, "product_features": "", "product_name": "rug"}
    filler["product_description"] = " . ".join([VOCABULARY] * 5)
    with (folder / "product.csv").open("w", newline="") as f:
        columns = [*PRODUCTS[0], "rating_count", "average_rating", "review_count"]
        writer = csv.DictWriter(f, columns, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows([*PRODUCTS, filler])
    catalog.build(folder, folder / "catalog.db")
    EvidencePicker.build(WordEmbedder(), folder / "catalog.db", folder / "spec_names.npz")
    return folder


@pytest.fixture
def store(data) -> Catalog:
    return Catalog(data / "catalog.db")


@pytest.fixture
def model() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def assistant(data, store, model) -> Assistant:
    picker = EvidencePicker.load(WordEmbedder(), data / "spec_names.npz")
    return Assistant(store, picker, model)
