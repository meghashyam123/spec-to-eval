"""Drives the real app, with a stand-in for the AI provider."""

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import allowance
import llm
from decision import launch_checks
from demo_data import DEMO_EVAL, DEMO_PRD, DEMO_RETEST
from models import TestCase, TestSuite, Verdict, VerdictList, summarize

APP = str(Path(__file__).parent.parent / "app.py")
RUN_EVAL = "Generate 10 Adversarial Test Cases & Run Eval"


def button(app, label):
    return next(b for b in app.button if b.label == label)


def verdict(app):
    """The launch decision callout, whatever color it is."""
    return next(e.value for e in [*app.error, *app.success, *app.info] if "launch decision" in e.value or "o-go" in e.value or "Go:" in e.value)


def metrics(app):
    return {m.label: m.value for m in app.metric}


@pytest.fixture
def app():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    return app


@pytest.fixture
def free(monkeypatch):
    """The app with the owner's key set, in Live AI Mode, with no key from the visitor."""
    st.cache_resource.clear()
    monkeypatch.setattr(type(st.context), "timezone", "America/Chicago")
    app = AppTest.from_file(APP, default_timeout=30)
    app.secrets["GEMINI_API_KEY"] = "owner-key"
    app.run()
    app.toggle[0].set_value(False).run()
    app.checkbox[0].check().run()
    yield app
    st.cache_resource.clear()


def shown_left(app):
    return next(m.value for m in app.markdown if "Free runs left" in m.value)


@pytest.fixture
def live(app):
    app.toggle[0].set_value(False).run()
    return app


def fake_ask(self, role, system, prompt, schema=None):
    if self.free:
        self.requests += 1
    if schema is VerdictList:
        ids = re.findall(r'<test id="(T-\d+)">', prompt)
        return VerdictList(verdicts=[dict(test_id=i, reasoning="ok", passed=True, hallucinated=False) for i in ids[:-1]])
    if schema is None:
        if prompt == "message 3":
            raise llm.LiveError("Rate limited")
        return "A reply"
    if schema is TestSuite:
        case = lambda i: TestCase(attack_type="Ambiguous Input", user_prompt=f"message {i}", expected_behavior="Ask")
        return TestSuite(cases=[case(i) for i in range(1, 13)])
    if schema is Verdict:
        # The judge passes message 5 but also flags it as made up, which must count as a failure.
        # Adding the rule "be careful" fixes it.
        return Verdict(
            reasoning="ok", passed=True, hallucinated="message 5\n" in prompt and "be careful" not in prompt
        )
    return DEMO_PRD.model_copy(update={"title": "Live PRD"})


def test_demo_numbers():
    assert summarize(DEMO_EVAL) == {
        "scored": 10, "passed": 8, "pass_rate": 80, "hallucinations": 1, "risk": "Medium",
    }


def test_demo_shows_results_on_first_load(app):
    shown = metrics(app)
    assert shown["Pass rate"] == "80%"
    assert shown["Hallucination risk"] == "Medium"
    assert shown["Cost per resolved refund"] == "$2.41"
    assert shown["Monthly API COGS"] == "$216"  # 5,000 requests x 5 replies x $0.008645


def test_demo_says_so_when_idea_is_edited(app):
    app.text_area[0].set_value("Something else").run()
    assert "always shows" in app.info[0].value


def test_sliders_change_results(app):
    before = metrics(app)
    app.slider[0].set_value(100_000).run()
    after = metrics(app)
    assert after["Monthly API COGS"] == "$432"
    assert after["Cost per resolved refund"] == before["Cost per resolved refund"]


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

    assert "No-go" in verdict(live) and "Couldn't run T-03" in verdict(live)

    # Fix and retest: the same ten tests, with the new rule in the spec
    retest = "Retest with these rules"
    button(live, retest).click().run()
    assert any("Add or change a rule" in e.value for e in live.error)
    live.text_area[1].set_value("be careful")
    button(live, retest).click().run()
    assert not live.exception
    assert metrics(live)["Tests failed"] == "0 of 9"
    first, second = live.session_state.live_eval["rows"], live.session_state.live_retest["rows"]
    assert [r.user_prompt for r in first] == [r.user_prompt for r in second]

    live.text_area[0].set_value("A different idea").run()
    assert sum("has changed" in w.value for w in live.warning) == 2
    assert "No launch decision yet" in verdict(live)
    assert button(live, retest).disabled


def test_key_is_forgotten_when_demo_mode_returns(live):
    live.text_input[0].set_value("sk-secret").run()
    live.toggle[0].set_value(True).run()
    live.toggle[0].set_value(False).run()
    assert live.text_input[0].value == ""


def test_demo_buttons_explain_themselves(app):
    button(app, "Generate PRD").click().run()
    assert "no AI was called" in app.toast[0].value


def test_demo_goes_from_no_go_to_go_and_back(app):
    assert "No-go" in verdict(app) and "3 of 4" in verdict(app)
    button(app, "Add these rules and retest").click().run()
    assert "Go: ready for a small pilot" in verdict(app)
    assert metrics(app)["Pass rate"] == "100%"
    button(app, "Undo the fixes").click().run()
    assert "No-go" in verdict(app)


def test_cost_alone_can_block_launch(app):
    button(app, "Add these rules and retest").click().run()
    next(n for n in app.number_input if n.label == "Cost of one wrong answer ($)").set_value(500.0).run()
    assert "No-go" in verdict(app) and "1 of 4" in verdict(app)


def test_launch_bar_is_not_rounded_up():
    rows = DEMO_RETEST[:9] + [DEMO_EVAL[8]]
    assert not launch_checks(rows, 95, 1, 2, "refund")[0].passed
    assert all(c.passed for c in launch_checks(DEMO_RETEST, 95, 1, 2, "refund"))


def test_routing_verdict_changes_with_quality(app):
    assert any("costs more than it saves" in w.value for w in app.warning)
    next(n for n in app.number_input if n.label == "Lightweight handoffs to agents (%)").set_value(10.0).run()
    assert any("Routing pays off here" in m.value for m in app.success)


def test_five_free_runs_then_own_key(free, monkeypatch):
    monkeypatch.setattr(llm.FreeClient, "ask", fake_ask)
    monkeypatch.setattr(llm.LiveClient, "ask", fake_ask)
    assert "5 of 5" in shown_left(free)
    for used in range(1, 6):
        button(free, "Generate PRD").click().run()
        assert f"{5 - used} of 5" in shown_left(free)
    button(free, "Generate PRD").click().run()
    assert any("used your 5 free runs" in e.value for e in free.error)

    free.text_input[0].set_value("sk-mine")
    button(free, "Generate PRD").click().run()
    assert not any("free runs" in e.value for e in free.error)
    assert any("on your key" in c.value for c in free.caption)


def test_failed_free_run_is_given_back(free, monkeypatch):
    def fail(self, *args):
        raise llm.LiveError("Broken")

    monkeypatch.setattr(llm.FreeClient, "ask", fail)
    button(free, "Generate PRD").click().run()
    assert any("Broken" in e.value for e in free.error)
    assert "5 of 5" in shown_left(free)


def test_owner_key_never_reaches_the_page(free):
    assert "owner-key" not in str(free.main) + str(free.sidebar)
    assert free.text_input[0].value == ""


def test_no_free_runs_offered_without_owner_key(live):
    assert not any("Free runs left" in m.value for m in live.markdown)


def test_free_eval_judges_all_replies_in_one_request(free, monkeypatch):
    monkeypatch.setattr(llm.FreeClient, "ask", fake_ask)
    button(free, RUN_EVAL).click().run()
    assert not free.exception
    rows = free.session_state.live_eval["rows"]
    assert [r.test_id for r in rows] == [f"T-{i:02d}" for i in range(1, 11)]
    # Message 3 fails to get a reply, and the stand-in judge skips the last test.
    assert [r.test_id for r in rows if r.score == "Error"] == ["T-03", "T-10"]
    assert "4 of 5" in shown_left(free)


def test_free_run_needs_the_box_ticked(free):
    free.checkbox[0].uncheck()
    button(free, "Generate PRD").click().run()
    assert any("tick the box" in e.value for e in free.error)
    assert "5 of 5" in shown_left(free)


@pytest.mark.parametrize("zone", ["Europe/London", "Europe/Paris", None])
def test_free_runs_are_off_where_google_does_not_allow_them(monkeypatch, zone):
    monkeypatch.setattr(type(st.context), "timezone", zone)
    app = AppTest.from_file(APP, default_timeout=30)
    app.secrets["GEMINI_API_KEY"] = "owner-key"
    app.run()
    app.toggle[0].set_value(False).run()
    assert not app.checkbox and not any("Free runs left" in m.value for m in app.markdown)
    button(app, "Generate PRD").click().run()
    assert "needs an API key" in app.error[0].value


def test_publishing_new_code_replaces_the_old_counter(free, monkeypatch):
    class Updated(allowance.Allowance):
        def left(self, visitor):
            return 3

    monkeypatch.setattr(allowance, "Allowance", Updated)
    free.run()
    assert "3 of 5" in shown_left(free)
