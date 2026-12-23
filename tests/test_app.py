"""Drives the real app, with a stand-in for the AI provider."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import llm
from demo_data import DEMO_EVAL, DEMO_PRD
from models import TestCase, TestSuite, Verdict, summarize

APP = str(Path(__file__).parent.parent / "app.py")
RUN_EVAL = "Generate 10 Adversarial Test Cases & Run Eval"


def button(app, label):
    return next(b for b in app.button if b.label == label)


def metrics(app):
    return {m.label: m.value for m in app.metric}


@pytest.fixture
def app():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    return app


@pytest.fixture
def live(app):
    app.toggle[0].set_value(False).run()
    return app


def fake_ask(self, role, system, prompt, schema=None):
    if schema is None:
        if prompt == "message 3":
            raise llm.LiveError("Rate limited")
        return "A reply", 0.001
    if schema is TestSuite:
        case = lambda i: TestCase(attack_type="Ambiguous Input", user_prompt=f"message {i}", expected_behavior="Ask")
        return TestSuite(cases=[case(i) for i in range(1, 13)]), 0.01
    if schema is Verdict:
        # The judge passes message 5 but also flags it as made up, which must count as a failure.
        return Verdict(reasoning="ok", passed=True, hallucinated="message 5\n" in prompt), 0.002
    return DEMO_PRD.model_copy(update={"title": "Live PRD"}), 0.02


def test_demo_numbers():
    assert summarize(DEMO_EVAL) == {
        "scored": 10, "passed": 8, "pass_rate": 80, "hallucinations": 1, "risk": "Medium",
    }


def test_demo_shows_results_on_first_load(app):
    shown = metrics(app)
    assert shown["Pass rate"] == "80%"
    assert shown["Hallucination risk"] == "Medium"
    assert shown["Monthly API COGS"] == "$17,290"


def test_demo_says_so_when_idea_is_edited(app):
    assert not app.info
    app.text_area[0].set_value("Something else").run()
    assert "always shows" in app.info[0].value


def test_sliders_change_results(app):
    before = metrics(app)
    app.slider[0].set_value(100_000).run()
    assert metrics(app)["Monthly API COGS"] == "$34,580" != before["Monthly API COGS"]


@pytest.mark.parametrize("percent", [0, 100])
def test_routing_extremes(app, percent):
    app.slider[3].set_value(percent).run()
    assert not app.exception


@pytest.mark.parametrize("key,message", [("", "needs an API key"), ("hello", "doesn't look like")])
@pytest.mark.parametrize("label", ["Generate PRD", RUN_EVAL])
def test_missing_or_malformed_key(live, label, key, message):
    live.text_input[0].set_value(key).run()
    button(live, label).click().run()
    assert message in live.error[0].value
    assert not live.exception


def test_empty_idea(live):
    live.text_input[0].set_value("sk-test")
    live.text_area[0].set_value("  ")
    button(live, "Generate PRD").click().run()
    assert "Describe your product idea" in live.error[0].value


def test_live_prd_and_eval(live, monkeypatch):
    monkeypatch.setattr(llm.LiveClient, "ask", fake_ask)
    live.text_input[0].set_value("sk-test")
    button(live, "Generate PRD").click().run()
    assert any(s.value == "Live PRD" for s in live.subheader)

    button(live, RUN_EVAL).click().run()
    assert not live.exception
    assert metrics(live)["Tests failed"] == "1 of 9"  # 12 cut to 10, one could not run
    assert metrics(live)["Pass rate"] == "89%"
    assert any("1 of 10 tests couldn't run" in w.value for w in live.warning)

    live.text_area[0].set_value("A different idea").run()
    assert sum("has changed" in w.value for w in live.warning) == 2


def test_key_is_forgotten_when_demo_mode_returns(live):
    live.text_input[0].set_value("sk-secret").run()
    live.toggle[0].set_value(True).run()
    live.toggle[0].set_value(False).run()
    assert live.text_input[0].value == ""


def test_demo_buttons_explain_themselves(app):
    button(app, "Generate PRD").click().run()
    assert "no AI was called" in app.toast[0].value
