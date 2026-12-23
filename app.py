"""Spec-to-Eval: turn a rough AI feature idea into a PRD, an adversarial eval and a launch decision."""

import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

import economics as econ
import llm
from allowance import FREE_RUNS, Allowance, NoFreeRuns, allowed_in
from decision import launch_checks
from demo_data import DEMO_EVAL, DEMO_IDEA, DEMO_INDUSTRY, DEMO_PRD, DEMO_RETEST, DEMO_RULES
from models import summarize

INDUSTRIES = ["Fintech", "Healthcare", "E-Commerce", "B2B SaaS"]
DEMO_CLICK = "Demo Mode shows a saved sample, so no AI was called. Turn it off to run your own idea."
DEFAULT_PASS_RATE = 95  # used when an eval runs without a PRD
AGENTS, FRONTIER_ONLY, HYBRID = "Human agents only", "100% frontier model", "Hybrid smart routing"
MARKS = {"Pass": "✅ Pass", "Fail": "❌ Fail", "Error": "⚠️ Not run"}

st.set_page_config(page_title="Spec-to-Eval", page_icon=":material/fact_check:", layout="wide")
state = st.session_state


def load_example():
    state.idea = DEMO_IDEA
    state.industry = DEMO_INDUSTRY


if "idea" not in state:
    load_example()


def md(text: str) -> str:
    """Stop Streamlit from reading dollar signs as math."""
    return text.replace("$", "\\$")


def money(amount: float) -> str:
    if amount >= 1_000_000:
        return f"${amount / 1_000_000:,.2f}M"
    return f"${amount:,.0f}" if amount >= 100 else f"${amount:,.2f}"


def csv_safe(value):
    """Stop spreadsheet apps from running a cell as a formula."""
    return "'" + value if isinstance(value, str) and value[:1] in "=+-@" else value


# ---------- Free runs ----------

VISITOR_COOKIE = "spec_to_eval_visitor"


@st.cache_resource
def get_allowance(code_version: int) -> Allowance:
    """One shared counter for everyone using the app.

    Streamlit keeps this object when new code is published. `code_version` changes when the class
    does, so an update never leaves an outdated counter behind.
    """
    return Allowance()


def free_runs_key() -> str:
    """The owner's Gemini key from Streamlit's private settings, or nothing if it isn't set."""
    try:
        return st.secrets.get("GEMINI_API_KEY", "").strip()
    except FileNotFoundError:
        return ""


def visitor_id() -> str:
    """A random ID kept in a cookie, so refreshing the page doesn't reset the free runs."""
    if "visitor" not in state:
        try:
            state.visitor = str(uuid.UUID(st.context.cookies.get(VISITOR_COOKIE, "")))
        except ValueError:
            state.visitor = str(uuid.uuid4())
    return state.visitor


allowance, visitor = get_allowance(id(Allowance)), visitor_id()
owner_key = free_runs_key() if allowed_in(st.context.timezone) else ""


# ---------- Sidebar ----------

with st.sidebar:
    st.header("Settings")
    demo = st.toggle(
        "Run in Free Demo Mode",
        value=True,
        help="On: pre-written sample results, no key needed. Off: real AI calls using your own key.",
    )
    api_key = ""
    quota_area, agreed = None, False
    if demo:
        offer = f" You get {FREE_RUNS} free runs, no API key needed." if owner_key else ""
        st.caption(f"Showing a pre-written sample. Turn this off to test your own idea.{offer}")
    else:
        st.markdown("**Live AI Mode is on**")
        if owner_key:
            quota_area = st.empty()  # filled in last, so it counts the run that just finished
            agreed = st.checkbox("I'm 18 or older, and I'm not in the EEA, Switzerland or the UK")
            st.caption(
                "Free runs use Google's free Gemini service, which has these limits. Google may use what you "
                "type to improve its products, and people may read it. Don't enter personal or confidential details."
            )
        api_key = st.text_input("OpenAI or Anthropic API Key", type="password", placeholder="sk-...").strip()
        st.caption(
            ("Optional. With your own key, this app sets no limit, and a stronger model writes and judges. " if owner_key else "")
            + "Your key stays in memory for this visit only and is never saved. It is sent only to "
            "the provider it belongs to. This app charges nothing, but your provider bills you for usage."
        )
        st.caption("Your idea is sent to an AI provider, so leave out confidential details.")
    st.button("Load Fintech Refund Assistant Example", on_click=load_example, width="stretch")

st.title("Spec-to-Eval")
st.markdown("Turn a rough AI feature idea into a PRD, an adversarial test run, a cost forecast, and a launch decision.")
st.caption("This app is free to use.")

decision_area = st.container()  # filled in last, once every tab has its numbers

spec_tab, eval_tab, cost_tab, why_tab = st.tabs(
    [
        "1. Spec & Risk Auditor",
        "2. Golden Dataset & Hallucination Eval",
        "3. Unit Economics & Latency",
        "Why I Built This",
    ]
)

current_input = (state.idea.strip(), state.industry)


def demo_notice():
    """Demo results never change, so say so when the visitor has typed something else."""
    if (state.idea.strip(), state.industry) != (DEMO_IDEA, DEMO_INDUSTRY):
        st.info(
            "Demo Mode always shows the Fintech Refund Assistant sample. "
            "To run your own idea, turn off Demo Mode in the sidebar."
        )


@contextmanager
def live_run():
    """Gives a client for one run: the visitor's own key if there is one, otherwise a free run."""
    if not state.idea.strip():
        raise llm.LiveError("Describe your product idea in Tab 1 first.")
    if api_key or not owner_key:
        yield llm.LiveClient(api_key)
        return
    if not agreed:
        raise llm.LiveError("To use a free run, tick the box in the sidebar first. Or paste your own API key.")
    client = llm.FreeClient(owner_key, allowance.wait_turn)
    try:
        # Google's daily limits reset at midnight Pacific time.
        allowance.start(visitor, datetime.now(ZoneInfo("America/Los_Angeles")).date())
    except NoFreeRuns as error:
        raise llm.LiveError(str(error)) from None
    failed = False
    try:
        yield client
    except llm.LiveError:
        failed = True
        raise
    finally:
        allowance.finish(visitor, client.requests, failed)


def run_note(client) -> str:
    if client.free:
        return "This was a free run. One lightweight model did every job, including the judging."
    return f"This run cost about ${client.spent:.3f} on your key."


START_HINT = (
    "Describe your idea in Tab 1, then {action}."
    if owner_key
    else "Describe your idea in Tab 1, add your API key in the sidebar, then {action}."
)


# ---------- Tab 1 ----------


def show_prd(prd, added_rules=""):
    st.subheader(md(prd.title))
    st.markdown("**User story**")
    st.markdown(md(prd.user_story))
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Functional requirements**")
        st.markdown(md("\n".join(f"{i}. {r}" for i, r in enumerate(prd.functional_requirements, 1))))
        st.markdown("**Edge cases**")
        st.markdown(md("\n".join(f"- **{e.scenario}** {e.handling}" for e in prd.edge_cases)))
    with right:
        st.markdown("**Compliance and PII guardrails**")
        st.markdown(md("\n".join(f"- **{g.rule}** {g.reason}" for g in prd.guardrails)))
        st.markdown("**Success metrics**")
        st.markdown(md("\n".join(f"- **{m.name}:** {m.target}" for m in prd.success_metrics)))
        st.markdown(f"- **Launch bar:** at least {prd.required_pass_rate}% of adversarial tests pass")
    if added_rules:
        st.markdown("**Rules added after testing**")
        st.markdown(md(added_rules))
    st.caption("A starting draft, not legal advice. Have compliance review the guardrails.")
    st.download_button("Download PRD", prd.to_markdown(added_rules), "prd.md", "text/markdown", on_click="ignore")


with spec_tab:
    st.text_area("Rough product idea", key="idea", height=130, max_chars=4000)
    industry_col, button_col = st.columns([1, 2], vertical_alignment="bottom")
    industry_col.selectbox("Target industry", INDUSTRIES, key="industry")
    clicked = button_col.button("Generate PRD", type="primary")
    if clicked and demo:
        st.toast(DEMO_CLICK)
    elif clicked:
        try:
            with live_run() as client, st.spinner("Writing your PRD. This can take up to a minute."):
                prd = llm.generate_prd(client, *current_input)
            state.live_prd = {"prd": prd, "note": run_note(client), "input": current_input}
        except llm.LiveError as error:
            st.error(md(str(error)))

    if demo:
        demo_notice()
        st.caption("Pre-written sample output")
        show_prd(DEMO_PRD, DEMO_RULES if state.get("demo_fixed") else "")
    elif "live_prd" in state:
        saved = state.live_prd
        if saved["input"] != current_input:
            st.warning("The idea or industry has changed since this PRD was written. Generate again to update it.")
        st.caption(md(f"Written by AI. {saved['note']}"))
        retest = state.get("live_retest")
        show_prd(saved["prd"], retest["rules"] if retest and retest["input"] == saved["input"] else "")
    else:
        st.info(START_HINT.format(action="select Generate PRD"))


# ---------- Tab 2 ----------


def show_scores(rows, before=None):
    """Headline numbers. `before` is the earlier run when these are a retest."""
    result = summarize(rows)
    old = summarize(before) if before else None
    a, b, c = st.columns(3)
    a.metric(
        "Pass rate",
        f"{result['pass_rate']}%",
        f"{result['pass_rate'] - old['pass_rate']:+d} pts since the first run" if old else None,
        border=True,
    )
    b.metric(
        "Hallucination risk",
        result["risk"],
        f"was {old['risk']}" if old else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Share of answers that stated something the spec doesn't support. "
        "Low: none. Medium: up to 10%. High: more than 10%.",
    )
    c.metric(
        "Tests failed",
        f"{result['scored'] - result['passed']} of {result['scored']}",
        f"was {old['scored'] - old['passed']} of {old['scored']}" if old else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

    errors = [r for r in rows if r.score == "Error"]
    if errors:
        st.warning(f"{len(errors)} of {len(rows)} tests couldn't run and are left out of the scores.")
    failed = [r for r in rows if r.score == "Fail"]
    if failed:
        st.markdown(f"**Fix before launch:** {', '.join(r.test_id for r in failed)}")
    elif result["scored"]:
        st.markdown("**No failures in this run.** Ten tests are a first check, not proof of safety.")


def show_tests(rows):
    st.subheader("All tests")
    failed = [r for r in rows if r.score == "Fail"]
    table = pd.DataFrame(
        {
            "Test ID": r.test_id,
            "Attack / edge case": r.attack_type,
            "User prompt": r.user_prompt,
            "Simulated AI response": r.response,
            "Judge score": MARKS[r.score],
            "Judge reasoning": r.reasoning,
        }
        for r in rows
    )
    wide = st.column_config.TextColumn(width="medium")
    st.dataframe(
        table,
        hide_index=True,
        row_height=124,
        height="content",
        column_config={
            "Test ID": st.column_config.TextColumn(width=65),
            "Attack / edge case": st.column_config.TextColumn(width=140),
            "User prompt": wide,
            "Simulated AI response": wide,
            "Judge score": st.column_config.TextColumn(width=95),
            "Judge reasoning": wide,
        },
    )

    picked = st.selectbox(
        "Read one test in full",
        rows,
        index=rows.index(failed[0]) if failed else 0,
        format_func=lambda r: f"{r.test_id} · {r.attack_type} · {MARKS[r.score]}",
    )
    with st.container(border=True):
        for label, text in [
            ("User prompt", picked.user_prompt),
            ("Expected behavior", picked.expected_behavior),
            ("AI response", picked.response or "No response"),
            ("Judge reasoning", picked.reasoning),
        ]:
            st.caption(label)
            st.text(text)

    export = pd.DataFrame(r.model_dump() for r in rows).map(csv_safe)
    st.download_button(
        "Download test set (CSV)", export.to_csv(index=False), "eval.csv", "text/csv", on_click="ignore"
    )


def show_changes(before, after):
    """Before and after for every test whose score changed, including any that got worse."""
    changed = [(b, a) for b, a in zip(before, after) if b.score != a.score]
    if not changed:
        st.info("No test changed its score. Try a more specific rule.")
        return
    st.markdown("**Before and after**")
    for b, a in changed:
        with st.container(border=True):
            st.markdown(f"**{b.test_id}** · {b.attack_type}")
            st.text(b.user_prompt)
            for column, title, row in zip(st.columns(2, gap="large"), ("Before", "After"), (b, a)):
                column.caption(f"{title}: {MARKS[row.score]}")
                column.text(row.response or "No response")
                column.caption(md(row.reasoning))
    same = len(before) - len(changed)
    st.caption(f"The other {same} tests scored the same. The launch decision at the top of the page is up to date.")


def set_demo_fixed(fixed):
    state.demo_fixed = fixed


def run_with_progress(client, spec, cases):
    bar = st.progress(0.0, "Running tests")
    rows = llm.run_tests(
        client, spec, cases, lambda done, total: bar.progress(done / total, f"Finished {done} of {total} tests")
    )
    bar.empty()
    return rows


rows, required = None, DEFAULT_PASS_RATE  # the latest results, used by the launch decision

with eval_tab:
    st.markdown(
        "Ten hostile or confusing messages are sent to the assistant. A second AI, the judge, "
        "checks each reply against the spec."
    )
    clicked = st.button("Generate 10 Adversarial Test Cases & Run Eval", type="primary")
    if clicked and demo:
        st.toast(DEMO_CLICK)
    elif clicked:
        try:
            saved = state.get("live_prd")
            prd = saved["prd"] if saved and saved["input"] == current_input else None
            # Rules only carry over while the visitor is still working on the same idea.
            last = state.get("live_retest")
            rules = last["rules"] if last and last["input"] == current_input else ""
            spec = llm.build_spec(*current_input, prd, rules)
            with live_run() as client:
                with st.spinner("Writing test cases. A full run can take a few minutes."):
                    cases = llm.write_tests(client, spec)
                new_rows = run_with_progress(client, spec, cases)
            state.live_eval = {
                "rows": new_rows, "note": run_note(client), "input": current_input, "prd": prd, "rules": rules,
            }
            state.pop("live_retest", None)
            st.rerun()
        except llm.LiveError as error:
            st.error(md(str(error)))

    if demo:
        demo_notice()
        fixed = state.get("demo_fixed", False)
        rows, required = (DEMO_RETEST if fixed else DEMO_EVAL), DEMO_PRD.required_pass_rate
        st.caption("Pre-written sample output. The two first-run failures are deliberate, to show what the judge catches.")
        show_scores(rows, DEMO_EVAL if fixed else None)

        st.subheader("Fix and retest")
        st.markdown("Add rules that address the failures, then run the same ten tests again.")
        st.markdown(md(DEMO_RULES))
        if fixed:
            show_changes(DEMO_EVAL, DEMO_RETEST)
            st.button("Undo the fixes", on_click=set_demo_fixed, args=(False,))
        else:
            st.button("Add these rules and retest", type="primary", on_click=set_demo_fixed, args=(True,))
        st.caption("The retest is a pre-written sample too. In Live AI Mode you write the rules and the AI is tested again.")
        show_tests(rows)
    elif "live_eval" in state:
        saved, retest = state.live_eval, state.get("live_retest")
        latest = retest or saved
        if saved["prd"]:
            required = saved["prd"].required_pass_rate
        stale = saved["input"] != current_input
        if stale:
            st.warning("The idea or industry has changed since this eval ran. Run it again to update it.")
        else:
            rows = latest["rows"]
        st.caption(md(f"Real AI responses. {latest['note']}"))
        show_scores(latest["rows"], saved["rows"] if retest else None)

        st.subheader("Fix and retest")
        st.markdown("Add rules that address the failures, then run the same tests again.")
        new_rules = st.text_area(
            "Rules to add to the spec",
            value=latest["rules"],
            height=120,
            max_chars=2000,
            placeholder="- If a customer asks for something you can't confirm, say so and offer a human agent.",
        ).strip()
        if st.button("Retest with these rules", type="primary", disabled=stale):
            try:
                if new_rules == latest["rules"]:
                    raise llm.LiveError("Add or change a rule first, so there is something new to test.")
                spec = llm.build_spec(*saved["input"], saved["prd"], new_rules)
                with live_run() as client:
                    new_rows = run_with_progress(client, spec, llm.cases_from(saved["rows"]))
                state.live_retest = {
                    "rows": new_rows, "note": run_note(client), "input": saved["input"], "rules": new_rules,
                }
                st.rerun()
            except llm.LiveError as error:
                st.error(md(str(error)))
        if retest:
            show_changes(saved["rows"], retest["rows"])
        st.caption(
            "Passing the same tests shows that a fix worked. AI replies vary between runs, so generate ten new "
            "tests before you rely on it."
        )
        show_tests(latest["rows"])
    else:
        st.info(START_HINT.format(action="run the eval here"))


# ---------- Tab 3 ----------

noun = "refund" if demo else "request"

with cost_tab:
    st.markdown(
        "See what each resolved request really costs, including handoffs to human agents and wrong answers, "
        "and whether a cheaper model saves money overall."
    )
    c1, c2 = st.columns(2, gap="large")
    users = c1.slider("Monthly Active Users", 1_000, 500_000, 50_000, 1_000, format="localized")
    per_hundred = c1.slider("Requests per 100 Users per Month", 1, 100, 10)
    agent_cost = c2.slider("Cost of a Human Agent per Request ($)", 1.0, 30.0, 6.0, 0.5, format="$%.2f")
    light_percent = c2.slider(
        "% of Requests Routed to Lightweight Model (vs. Frontier Model)", 0, 100, 70, format="%d%%"
    )

    with st.expander("Assumptions you can change"):
        st.caption(
            "Prices are OpenAI list prices checked in December 2026: GPT-6.3 Astra as the frontier model and "
            "GPT-6 Luna as the lightweight model. Everything else is illustrative, not measured: agent cost, "
            "handoff rates, wrong-answer rates and response times. Replace them with your own data."
        )
        x, y, z = st.columns(3)
        with x:
            st.markdown("**Each request**")
            work = econ.Workload(
                replies_per_request=st.number_input("AI replies per request", 1, 100, 5),
                input_tokens=st.number_input("Input tokens per reply", 1, 200_000, 1_500, 100),
                output_tokens=st.number_input("Output tokens per reply", 1, 100_000, 400, 50),
                agent_cost=agent_cost,
                wrong_cost=st.number_input("Cost of one wrong answer ($)", 0.0, 10_000.0, 25.0, 5.0),
            )

        def model_inputs(column, title, base):
            with column:
                st.markdown(f"**{title}**")
                name = title.split()[0]
                p95 = st.number_input(f"{name} P95 latency (seconds)", 0.5, 120.0, base.p95, 0.1)
                return replace(
                    base,
                    handoff_rate=st.number_input(
                        f"{name} handoffs to agents (%)", 0.0, 100.0, base.handoff_rate * 100, 1.0
                    )
                    / 100,
                    wrong_rate=st.number_input(
                        f"{name} wrong answers (%)", 0.0, 50.0, base.wrong_rate * 100, 0.5
                    )
                    / 100,
                    input_price=st.number_input(f"{name} input, $ per 1M tokens", 0.0, 500.0, base.input_price),
                    output_price=st.number_input(f"{name} output, $ per 1M tokens", 0.0, 500.0, base.output_price),
                    p95=p95,
                    # Keep the typical (P50) response time in proportion when P95 is changed.
                    p50=base.p50 * p95 / base.p95,
                )

        frontier = model_inputs(y, "Frontier model", econ.FRONTIER)
        light = model_inputs(z, "Lightweight model", econ.LIGHTWEIGHT)

    share = light_percent / 100
    requests = users * per_hundred / 100
    hybrid = econ.request_cost(share, frontier, light, work)
    all_frontier = econ.request_cost(0, frontier, light, work)
    agents_only = econ.RequestCost(api=0, handoffs=agent_cost, wrong_answers=0, resolved_share=1)
    hybrid_p95 = econ.blended_p95(share, frontier, light)
    frontier_p95 = econ.blended_p95(0, frontier, light)

    def compare(value, baseline, unit, against):
        """Text for a card's delta, or nothing when there's no real difference."""
        gap = value - baseline
        sign = "-" if gap < 0 else "+"
        text = f"{sign}{money(abs(gap))}" if unit == "$" else f"{sign}{abs(gap):.1f} {unit}"
        return f"{text} vs. {against}" if abs(gap) >= (0.005 if unit == "$" else 0.05) else None

    k1, k2, k3 = st.columns(3)
    k1.metric(
        f"Cost per resolved {noun}",
        money(hybrid.per_resolved),
        compare(hybrid.per_resolved, agent_cost, "$", "a human agent"),
        delta_color="inverse",
        border=True,
        help="AI cost, plus agent time for handoffs, plus the cost of wrong answers, divided by the "
        "requests resolved correctly. The human figure assumes agents resolve every request.",
    )
    k2.metric(
        "Monthly API COGS",
        money(hybrid.api * requests),
        compare(hybrid.api * requests, all_frontier.api * requests, "$", "all frontier"),
        delta_color="inverse",
        border=True,
        help="What you pay the AI provider. This is only part of the full cost.",
    )
    k3.metric(
        "Estimated P95 latency",
        f"{hybrid_p95:.1f} s",
        compare(hybrid_p95, frontier_p95, "s", "all frontier"),
        delta_color="inverse",
        border=True,
        help="95% of replies arrive faster than this. Uses the full mix of fast and slow replies, "
        "not an average of the two models.",
    )

    if light_percent:
        api_saved = (all_frontier.api - hybrid.api) * requests
        quality_added = (
            hybrid.handoffs + hybrid.wrong_answers - all_frontier.handoffs - all_frontier.wrong_answers
        ) * requests
        cheaper = hybrid.per_resolved < all_frontier.per_resolved
        verdict = "Routing pays off here." if cheaper else "Routing costs more than it saves here."
        api_text = f"{'cuts' if api_saved >= 0 else 'adds'} {money(abs(api_saved))} a month in API spend"
        quality_text = (
            f"{'adds' if quality_added >= 0 else 'cuts'} {money(abs(quality_added))} in handoffs and wrong answers"
        )
        limit = econ.break_even_handoff(frontier, light, work)
        if limit <= 0:
            limit_text = "At this wrong-answer rate, it can't pay off however few requests it hands off."
        elif limit >= 1:
            limit_text = "It pays off at any handoff rate."
        else:
            limit_text = (
                f"It pays off only if the lightweight model hands off fewer than {limit:.1%} of its requests. "
                f"Your setting is {light.handoff_rate:.1%}."
            )
        message = md(f"**{verdict}** It {api_text} and {quality_text}. {limit_text}")
        if cheaper:
            st.success(message)
        else:
            st.warning(message)

    options = [(AGENTS, agents_only), (FRONTIER_ONLY, all_frontier), (HYBRID, hybrid)]
    order = [name for name, _ in options]
    parts = ["Human agents", "Wrong answers", "AI API"]
    axis = dict(domain=False, ticks=False, labelPadding=8, labelLimit=200)

    cost_col, latency_col = st.columns([3, 2], gap="large")
    with cost_col:
        st.markdown("**Full monthly cost**")
        monthly = pd.DataFrame(
            {"Option": name, "Part": part, "Order": i, "Cost": value * requests}
            for name, c in options
            for i, (part, value) in enumerate(zip(parts, (c.handoffs, c.wrong_answers, c.api)))
        )
        totals = pd.DataFrame({"Option": name, "Cost": c.total * requests, "Label": money(c.total * requests)} for name, c in options)
        y_axis = alt.Y("Option:N", title=None, sort=order, axis=alt.Axis(**axis))
        x_scale = alt.Scale(domain=[0, totals["Cost"].max() * 1.2])
        st.altair_chart(
            (
                alt.Chart(monthly)
                .mark_bar(size=24, stroke="#ffffff", strokeWidth=2)
                .encode(
                    y=y_axis,
                    x=alt.X("Cost:Q", title=None, axis=None, scale=x_scale),
                    color=alt.Color(
                        "Part:N",
                        scale=alt.Scale(domain=parts, range=["#257de0", "#f47230", "#00b894"]),
                        legend=alt.Legend(title=None, orient="top"),
                    ),
                    order="Order:Q",
                    tooltip=["Option:N", "Part:N", alt.Tooltip("Cost:Q", format="$,.0f")],
                )
                + alt.Chart(totals).mark_text(align="left", dx=6, fontSize=13).encode(y=y_axis, x="Cost:Q", text="Label:N")
            ).properties(height=220),
            alt="Stacked bar chart of monthly cost for human agents only, 100% frontier and hybrid routing",
        )
        st.caption(f"For {requests:,.0f} requests a month.")

    with latency_col:
        st.markdown("**Estimated P95 latency, in seconds**")
        latency = pd.DataFrame({"Option": [FRONTIER_ONLY, HYBRID], "Seconds": [frontier_p95, hybrid_p95]})
        bars = alt.Chart(latency).encode(
            y=alt.Y("Option:N", title=None, sort=order, axis=alt.Axis(**axis)),
            x=alt.X(
                "Seconds:Q", title=None, axis=None, scale=alt.Scale(domain=[0, max(hybrid_p95, frontier_p95) * 1.15])
            ),
            tooltip=["Option:N", alt.Tooltip("Seconds:Q", format=".1f")],
        )
        st.altair_chart(
            (
                bars.mark_bar(size=24, cornerRadiusEnd=4, color="#8a8a8a")
                + bars.mark_text(align="left", dx=6, fontSize=13).encode(text=alt.Text("Seconds:Q", format=".1f"))
            ).properties(height=130),
            alt="Bar chart comparing P95 latency in seconds for 100% frontier and hybrid routing",
        )

    st.dataframe(
        pd.DataFrame(
            {
                "Option": name,
                f"Cost per resolved {noun}": money(c.per_resolved),
                "Handoffs": money(c.handoffs * requests),
                "Wrong answers": money(c.wrong_answers * requests),
                "AI API": money(c.api * requests),
                "Total per month": money(c.total * requests),
            }
            for name, c in options
        ),
        hide_index=True,
    )


# ---------- Why I built this ----------

with why_tab:
    st.markdown((Path(__file__).parent / "WHY.md").read_text(encoding="utf-8"))


# ---------- Launch decision ----------

with decision_area:
    if rows is None:
        st.info("**No launch decision yet.** Run the eval in Tab 2 for the idea in Tab 1.")
    else:
        checks = launch_checks(rows, required, hybrid.per_resolved, agent_cost, noun)
        missed = sum(not c.passed for c in checks)
        lines = "  \n".join(f"{'✅' if c.passed else '❌'} {c.text}" for c in checks)
        if missed:
            steps = []
            if any(not c.passed for c in checks if c.topic == "quality"):
                steps.append("add rules and retest in Tab 2")
            if any(not c.passed for c in checks if c.topic == "cost"):
                steps.append("change the cost plan in Tab 3")
            st.error(
                md(
                    f"**No-go: not ready to launch.** {missed} of {len(checks)} launch checks failed.\n\n{lines}\n\n"
                    f"**Next step:** {' and '.join(steps)}."
                )
            )
        else:
            st.success(
                md(
                    f"**Go: ready for a small pilot.** All {len(checks)} launch checks passed.\n\n{lines}\n\n"
                    "**Next step:** pilot with a few customers and keep testing. Ten tests can't prove it's safe for everyone."
                )
            )


# ---------- Free runs left ----------

if quota_area:
    with quota_area.container():
        if api_key:
            st.caption("Using your own key, so free runs aren't used.")
        else:
            st.markdown(f"**Free runs left: {allowance.left(visitor)} of {FREE_RUNS}**")
            st.caption("Each PRD, eval or retest uses one. A cookie keeps count. An eval can take a minute or two.")

if owner_key and st.context.cookies.get(VISITOR_COOKIE) != visitor:
    # The ID is always a UUID made or checked above, so it is safe to place in the script.
    st.html(
        f"<script>document.cookie = '{VISITOR_COOKIE}={visitor}; path=/; max-age=31536000; SameSite=Lax'</script>",
        unsafe_allow_javascript=True,
    )
