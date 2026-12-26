from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import BED, SHELF, STOOL

from support_rag.catalog import parse_features, unit_for
from support_rag.words import Splitter


def by_name(specs):
    return {spec.attribute: spec for spec in specs}


def test_same_number_written_twice_is_one_value():
    assert parse_features("width:35|width:35.0| Width : 35.00") == [("width", "35")]


def test_placeholders_and_zero_sizes_are_dropped():
    raw = "color:n/a|weightcapacity:0|overallwidth:0|numberofdrawers:0"
    assert parse_features(raw) == [("numberofdrawers", "0")]


def test_two_numbers_disagree(store):
    width = by_name(store.specs(BED))["overallwidth-sidetoside"]
    assert width.disagrees
    assert width.text() == "overall width (side to side): 63 / 79 inches"


def test_yes_and_no_disagree(store):
    assert by_name(store.specs(STOOL))["swivel"].disagrees


def test_one_value_does_not_disagree(store):
    assert not by_name(store.specs(STOOL))["weightcapacity"].disagrees


def test_supplier_bookkeeping_is_never_shown(store):
    assert "supplierintendedandapproveduse" not in by_name(store.specs(BED))


def test_missing_unit_is_said_out_loud(store):
    text = by_name(store.specs(BED))["overallproductweight"].text()
    assert text.endswith("120 (the listing gives no unit)")


@pytest.mark.parametrize(
    ("attribute", "unit"),
    [
        ("overallwidth-sidetoside", "inches"),
        ("weightcapacity", "pounds"),
        ("warrantylength", None),  # "length" in the name, but not a size
        ("overallwidth-sidetosidemetric", None),
        ("overallproductweight", None),
    ],
)
def test_units(attribute, unit):
    assert unit_for(attribute) == unit


def test_unknown_product(store):
    assert store.product(999) is None


def test_many_threads_can_read_at_once(store):
    with ThreadPoolExecutor(8) as pool:
        names = list(pool.map(lambda i: store.product([BED, STOOL, SHELF][i % 3]).name, range(300)))
    assert len(set(names)) == 3


def test_labels_are_readable():
    splitter = Splitter(["seat height floor to seat non toxic"] * 3)
    assert splitter.label("seatheight-floortoseat") == "seat height (floor to seat)"
    assert splitter.label("non-toxic") == "non-toxic"
    assert splitter.label("dswoodtone") == "wood tone"
