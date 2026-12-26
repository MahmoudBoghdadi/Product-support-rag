from conftest import BED, SHELF, STOOL


def ask(assistant, product_id, question="How wide is it and what weight capacity does it have?"):
    return assistant.answer(assistant.catalog.product(product_id), question)


def test_answers_with_its_source(assistant, model):
    model.about, model.sentence = "box spring", "No, a box spring is not required."
    reply = ask(assistant, BED, "Do I need a box spring?")
    assert reply.status == "answered"
    assert reply.text == "A box spring is not required."
    assert reply.source.text == "box spring required: no"
    assert not reply.needs_person


def test_wrong_sentence_is_replaced_by_the_listing(assistant, model):
    model.about, model.sentence = "box spring", "A box spring is required."
    reply = ask(assistant, BED, "Do I need a box spring?")
    assert reply.text == "The listing says: box spring required: no."
    assert reply.failed_checks == ["yes or no"]


def test_conflicting_numbers_are_all_named(assistant, model):
    model.about, model.sentence = "overall width", "It is 63 inches wide."
    reply = ask(assistant, BED)
    assert reply.status == "conflict"
    assert "63 and 79 inches" in reply.text
    assert reply.needs_person


def test_yes_and_no_is_a_conflict(assistant, model):
    model.about, model.sentence = "swivel: no / yes", "It swivels."
    reply = ask(assistant, STOOL, "Does the stool swivel?")
    assert reply.status == "conflict"
    assert "both yes and no" in reply.text


def test_load_limit_is_compared_with_the_description(assistant, model):
    model.about, model.sentence = "weight capacity", "It holds 300 pounds."
    reply = ask(assistant, STOOL)
    assert reply.status == "conflict"
    assert "300 pounds" in reply.text
    assert "250 lbs" in reply.text


def test_missing_fact_is_not_guessed(assistant, model):
    model.about, model.match = "color", "similar"
    reply = ask(assistant, SHELF, "What color is the bracket?")
    assert reply.status == "not_in_listing"
    assert "color: natural" in reply.text


def test_model_down_still_shows_the_facts(assistant, model):
    model.down = True
    reply = ask(assistant, BED, "Do I need a box spring?")
    assert reply.status == "unavailable"
    assert "box spring required: no" in reply.text


def test_unknown_unit_is_mentioned(assistant, model):
    model.about, model.sentence = "overall product weight", "It weighs 120."
    reply = ask(assistant, BED, "What is the product weight?")
    assert reply.text == "It weighs 120. The listing doesn't say in which unit."


def test_size_of_a_part_needs_a_fact_about_that_part(assistant, model):
    model.about, model.sentence = "weight capacity", "It holds 500 pounds."
    assert ask(assistant, BED, "How much weight can it hold?").status == "answered"
    model.about, model.sentence = "seat height", "It is 26 inches high."
    assert ask(assistant, STOOL, "How high is the seat?").status == "answered"
    assert ask(assistant, STOOL, "I have long legs, how high is the seat?").status == "answered"
    assert ask(assistant, STOOL, "How high are the arms above the floor?").status == (
        "not_in_listing"
    )
