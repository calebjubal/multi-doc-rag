import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import rag  # noqa: E402


@pytest.fixture(scope="module")
def index():
    return rag.Index([p for f in sorted((ROOT / "samples").glob("*.pdf"))
                      for p in rag.read_file(f.name, io.BytesIO(f.read_bytes()))])


@pytest.mark.parametrize("question,source", [
    ("How many days can I work from home?", "remote_work_policy.pdf, page 1"),
    ("What is the desk or chair allowance?", "remote_work_policy.pdf, page 2"),
    ("Can I work from another country?", "remote_work_policy.pdf, page 3"),
    ("Do I fly economy class?", "travel_policy.pdf, page 1"),
    ("What is the hotel limit per night?", "travel_policy.pdf, page 2"),
    ("When are expense claims paid?", "travel_policy.pdf, page 3"),
])
def test_finds_the_right_page(index, question, source):
    assert index.search(question)[0].source == source


@pytest.mark.parametrize("question", ["Can I bring my dog?", "Who won the cricket match?", ""])
def test_off_topic_finds_nothing(index, question):
    assert index.search(question) == []


def test_split_keeps_all_text_and_respects_the_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200)) + " " + "x" * 2000
    chunks = rag.split_text(text)
    assert max(map(len, chunks)) <= 900 + 151
    assert all(any(f"number {i} is" in c for c in chunks) for i in range(200))


def test_empty_file_is_reported():
    with pytest.raises(ValueError, match="OCR"):
        rag.read_file("a.txt", io.BytesIO(b"  "))


def test_meaning_search_adds_matches_that_share_no_words():
    passages = [rag.Passage("Dogs welcome on Fridays.", "a.txt"), rag.Passage("Invoices due monthly.", "b.txt")]
    vectors = {"Dogs": [1, 0], "Invoices": [0, 1]}
    embed = lambda texts: np.array([vectors.get(t.split()[0], [1, 0]) for t in texts])  # noqa: E731
    assert rag.Index(passages).search("pets") == []
    assert [p.file for p in rag.Index(passages, embed).search("pets")] == ["a.txt"]


def fake_client(reply, calls):
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_answer_returns_only_cited_passages():
    passages, calls = [rag.Passage("A", "a.txt"), rag.Passage("B", "b.pdf", 2)], []
    text, cited = rag.answer("q", passages, client=fake_client("<think>hm</think>It is B [2].", calls))
    assert text == "It is B [2]." and [(n, p.source) for n, p in cited] == [(2, "b.pdf, page 2")]
    assert "[2] (b.pdf, page 2)" in calls[0]["messages"][-1]["content"]


def test_no_passages_means_no_model_call():
    calls = []
    assert rag.answer("q", [], client=fake_client("made up", calls)) == (rag.NOT_FOUND, []) and not calls


def test_app_answers_and_refuses_without_a_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.chat_input[0].set_value("What is the hotel limit per night?").run()
    assert not app.exception
    assert "6,500" in app.chat_message[1].markdown[0].value
    app.chat_input[0].set_value("Can I bring my dog to the office?").run()
    assert app.chat_message[-1].markdown[0].value == rag.NOT_FOUND
