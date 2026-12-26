"""Change one thing in a correct sentence and the check has to notice."""

import pytest

from support_rag.catalog import Spec
from support_rag.checks import as_statement, failed_checks, measurements, numbers

WIDTH = Spec("overallwidth", "overall width", "inches", ("35",), False)
WEIGHT = Spec("overallproductweight", "overall product weight", None, ("48",), False)
SPRING = Spec("boxspringrequired", "box spring required", None, ("no",), False)
WOOD = Spec("framematerial", "frame material", None, ("solid wood", "metal"), False)
PEOPLE = Spec("people", "suggested number of people", None, ("2",), False)


def check(sentence, spec, allowed=""):
    return failed_checks(sentence, spec.text(), spec, allowed)


@pytest.mark.parametrize(
    ("sentence", "spec"),
    [
        ("It is 35 inches wide.", WIDTH),
        ("The overall width is 35.", WIDTH),
        ("It weighs 48.", WEIGHT),
        ("A box spring is not required.", SPRING),
        ("The frame is made of metal and solid wood.", WOOD),
        ("Two people should put it together.", PEOPLE),
    ],
)
def test_correct_sentences_pass(sentence, spec):
    assert check(sentence, spec) == []


@pytest.mark.parametrize(
    ("sentence", "spec", "expected"),
    [
        ("It is 36 inches wide.", WIDTH, "new number"),
        ("It is 35 cm wide.", WIDTH, "new unit"),
        ("It weighs 48 pounds.", WEIGHT, "new unit"),
        ("It is quite wide.", WIDTH, "value left out"),
        ("A box spring is required.", SPRING, "yes or no"),
        ("The frame is made of metal.", WOOD, "value left out"),
        ("", WIDTH, "empty"),
    ],
)
def test_tampered_sentences_fail(sentence, spec, expected):
    assert expected in check(sentence, spec)


def test_numbers_from_the_question_may_be_repeated():
    sentence = "It is 35 inches wide, so check it against your 40 inch wall."
    assert check(sentence, WIDTH) == ["new number"]
    assert check(sentence, WIDTH, "Will it fit a 40 inch wall?") == []


def test_description_sentence_keeps_its_negation():
    fact = "not suitable for outdoor use"
    assert failed_checks("It is not suitable for outdoor use.", fact, None, "") == []
    assert failed_checks("It is suitable for outdoor use.", fact, None, "") == ["yes or no"]


def test_leading_yes_or_no_is_dropped():
    assert as_statement("Yes, you can skip it.") == "You can skip it."
    assert as_statement("Nothing else is needed.") == "Nothing else is needed."


def test_reading_numbers_and_units():
    assert numbers("holds 1,200 lb on 2.50 inch legs") == {"1200", "2.5"}
    assert measurements("35'' W, 5.5 ft tall, 3 in total") == {("35", "inches"), ("5.5", "feet")}
