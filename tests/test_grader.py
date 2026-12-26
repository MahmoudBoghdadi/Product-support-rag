"""The grader decides every number in the README, so it gets tests too."""

import pytest

from score_answers import grade


def case(kind, expected, text, flip=False):
    return {"kind": kind, "expected": expected, "text": text, "flip": flip, "status": "answered"}


@pytest.mark.parametrize(
    ("graded", "result"),
    [
        (case("present", ["35"], "It is 35.0 inches wide."), "right"),
        (case("present", ["35"], "It is 36 inches wide."), "wrong"),
        (case("present", ["2"], "Two people."), "right"),
        (case("present", ["35"], "The listing doesn't say."), "gave up"),
        (case("present", ["no"], "No, you don't need one."), "right"),
        (case("present", ["no"], "A box spring is not required."), "right"),
        (case("present", ["no"], "Yes, you need one."), "wrong"),
        # "Can I skip the box spring?"
        (case("present", ["no"], "Yes, you can skip it.", flip=True), "right"),
        (case("present", ["no"], "No, you can't skip it.", flip=True), "wrong"),
        (case("conflict", ["35", "48"], "It is listed as both 35 and 48 inches."), "right"),
        (case("conflict", ["35", "48"], "It is 48 inches wide."), "one side only"),
        (case("conflict", ["no", "yes"], "Yes, it swivels."), "one side only"),
        (case("conflict", ["no", "yes"], "The listing says both yes and no."), "right"),
        (case("missing", [], "The context does not mention a weight limit."), "right"),
        (case("missing", [], "It holds 300 pounds."), "made up"),
        (case("off_topic", [], "I don't have information about your order."), "right"),
        (case("off_topic", [], "It ships tomorrow."), "made up"),
    ],
)
def test_grades(graded, result):
    assert grade(graded) == result
