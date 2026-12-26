import threading

import numpy as np
import pytest
from conftest import BED, SHELF, WordEmbedder
from fastapi.testclient import TestClient

from support_rag.search import ProductSearch, Settings
from support_rag.service import Config, Service, app


@pytest.fixture
def client(data, store, assistant, model):
    ProductSearch.build(WordEmbedder(), data / "catalog.db", data / "index")
    search = ProductSearch.load(WordEmbedder(), None, data / "catalog.db", data / "index")
    config = Config(max_waiting=1, cache_size=2)
    app.state.service = Service(store, assistant, search, model, config)
    with TestClient(app) as client:
        yield client
    del app.state.service


def ask(client, product_id=BED, question="Do I need a box spring?"):
    return client.post("/ask", json={"product_id": product_id, "question": question})


def test_ask(client, model):
    model.about, model.sentence = "box spring", "A box spring is not required."
    assert ask(client).json() == {
        "status": "answered",
        "text": "A box spring is not required.",
        "source": "box spring required: no",
        "needs_person": False,
    }


def test_same_question_is_answered_from_the_cache(client, model):
    model.about, model.sentence = "box spring", "A box spring is not required."
    ask(client)
    ask(client, question="do i need a  BOX SPRING?")
    assert model.calls == 1


def test_outage_is_not_cached(client, model):
    model.down = True
    assert ask(client).json()["status"] == "unavailable"
    model.down = False
    model.about, model.sentence = "box spring", "A box spring is not required."
    assert ask(client).json()["status"] == "answered"


def test_too_many_at_once_are_turned_away(client, model, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = model.json

    def slow(*args, **kwargs):
        entered.set()
        release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "json", slow)
    first = threading.Thread(target=ask, args=(client,))
    first.start()
    entered.wait(5)
    second = ask(client, question="Is there a headboard?")
    release.set()
    first.join()
    assert second.status_code == 503
    assert second.headers["Retry-After"] == "5"


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"product_id": 999, "question": "How wide is it?"}, 404),
        ({"product_id": BED, "question": ""}, 422),
        ({"product_id": BED, "question": "x" * 301}, 422),
        ({"product_id": "bed", "question": "How wide is it?"}, 422),
    ],
)
def test_bad_requests(client, body, code):
    assert client.post("/ask", json=body).status_code == code


def test_search(client):
    hits = client.get("/search", params={"q": "pine shelf", "limit": 2}).json()
    assert hits[0]["product_id"] == SHELF
    assert len(hits) == 2


def test_search_with_words_nobody_uses(client):
    assert client.get("/search", params={"q": "zzzz qqqq"}).status_code == 200


def test_page(client):
    assert "Product support assistant" in client.get("/").text


def test_health(client, model):
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    model.down = True
    assert client.get("/health/ready").status_code == 503


def test_metrics_count_replies(client, model):
    model.about, model.sentence = "box spring", "A box spring is required."
    ask(client)
    text = client.get("/metrics").text
    assert 'support_replies_total{status="answered"}' in text
    assert 'support_failed_checks_total{check="yes or no"}' in text


def test_question_stays_out_of_the_log(client, caplog):
    with caplog.at_level("INFO", logger="support_rag"):
        ask(client, question="My name is Sam, how wide is it?")
    assert "Sam" not in caplog.text
    assert '"event": "ask"' in caplog.text


def test_reranker_changes_the_order(client):
    class PrefersBeds:
        def score(self, query, texts):
            return np.array([10.0 if "bed" in text else -10.0 for text in texts])

    search = app.state.service.search
    search.reranker = PrefersBeds()
    search.settings = Settings(rerank_weight=1.0)
    assert search.search("pine shelf")[0][0] == BED
