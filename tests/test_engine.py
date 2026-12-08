import pytest
from app import create_app

CTX = "Python is a high-level programming language created by Guido van Rossum. It supports object-oriented programming."
LONG = (CTX + " ") * 120      # well over 384 tokens -> several windows


def test_answers_are_ranked_and_valid(engine):
    out = engine.answer("Who created Python?", [CTX], top_k=5)
    answers = out["answers"]
    assert 1 <= len(answers) <= 5
    assert [a["rank"] for a in answers] == list(range(1, len(answers) + 1))
    scores = [a["score"] for a in answers]
    assert scores == sorted(scores, reverse=True)
    for a in answers:
        assert a["text"] == CTX[a["start"]:a["end"]]      # offsets map back to the passage
        assert 0 <= a["confidence"] <= 1


def test_top_k_is_respected(engine):
    for k in (1, 2, 4):
        assert len(engine.answer("Who created Python?", [CTX], top_k=k)["answers"]) <= k


def test_no_overlapping_answers(engine):
    spans = [(a["context_index"], a["start"], a["end"])
             for a in engine.answer("Who created Python?", [CTX], top_k=10)["answers"]]
    for i, (c1, s1, e1) in enumerate(spans):
        for c2, s2, e2 in spans[i + 1:]:
            assert c1 != c2 or e1 <= s2 or e2 <= s1


def test_long_passage_uses_sliding_windows(engine):
    out = engine.answer("Who created Python?", [LONG], top_k=3)
    assert out["windows"] > 1
    for a in out["answers"]:
        assert a["text"] == LONG[a["start"]:a["end"]]


def test_multiple_passages_keep_their_index(engine):
    out = engine.answer("Who created Python?", [CTX, "Python is fun to learn.", CTX], top_k=6)
    assert {a["context_index"] for a in out["answers"]} <= {0, 1, 2}


def test_messy_text_does_not_crash(engine):
    out = engine.answer("who created python", ["  \n\n PYTHON   was   made by   Guido!!!  \t\n"], top_k=2)
    assert isinstance(out["answers"], list)


@pytest.fixture()
def client(engine):
    return create_app(engine).test_client()


def test_api_happy_path(client):
    r = client.post("/api/answer", json={"question": "Who created Python?", "contexts": [CTX], "top_k": 2})
    assert r.status_code == 200
    body = r.get_json()
    assert len(body["answers"]) <= 2 and "latency_ms" in body


@pytest.mark.parametrize("payload", [
    {"question": "", "contexts": [CTX]},
    {"question": "Who?", "contexts": []},
    {"question": "Who?", "contexts": [CTX], "top_k": 0},
    {"question": "Who?", "contexts": [CTX], "top_k": 99},
    {"question": "Who?", "contexts": [CTX], "top_k": "abc"},
    {"question": "Who?", "contexts": ["x"] * 11},
])
def test_api_validation(client, payload):
    r = client.post("/api/answer", json=payload)
    assert r.status_code == 400 and "error" in r.get_json()


def test_health(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok" and "device" in body
