"""Spec-to-Eval: turn a rough AI feature idea into a PRD, an adversarial eval and a cost forecast."""

from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

import economics as econ
import llm
from demo_data import DEMO_EVAL, DEMO_IDEA, DEMO_INDUSTRY, DEMO_PRD
from models import summarize

INDUSTRIES = ["Fintech", "Healthcare", "E-Commerce", "B2B SaaS"]
DEMO_CLICK = "Demo Mode shows a saved sample, so no AI was called. Turn it off to run your own idea."
HYBRID, FRONTIER_ONLY = "Hybrid smart routing", "100% frontier model"
COLORS = alt.Scale(domain=[HYBRID, FRONTIER_ONLY], range=["#257de0", "#f47230"])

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


# ---------- Sidebar ----------

with st.sidebar:
    st.header("Settings")
    demo = st.toggle(
        "Run in Free Demo Mode",
        value=True,
        help="On: pre-written sample results, no key needed. Off: real AI calls using your own key.",
    )
    api_key = ""
    if demo:
        st.caption("Showing a pre-written sample. No API key needed. Turn this off to test your own idea.")
    else:
        api_key = st.text_input("OpenAI or Anthropic API Key", type="password", placeholder="sk-...")
        st.caption(
            "**Live AI Mode is on.** Your key stays in memory for this visit only and is never saved. It is sent only to "
            "the provider it belongs to, which bills you for usage."
        )
    st.button("Load Fintech Refund Assistant Example", on_click=load_example, width="stretch")

st.title("Spec-to-Eval")
st.markdown("Turn a rough AI feature idea into a PRD, an adversarial test run, and a cost forecast.")

spec_tab, eval_tab, cost_tab = st.tabs(
    ["1. Spec & Risk Auditor", "2. Golden Dataset & Hallucination Eval", "3. Unit Economics & Latency"]
)

current_input = (state.idea.strip(), state.industry)


def demo_notice():
    """Demo results never change, so say so when the visitor has typed something else."""
    if (state.idea.strip(), state.industry) != (DEMO_IDEA, DEMO_INDUSTRY):
        st.info(
            "Demo Mode always shows the Fintech Refund Assistant sample. "
            "To run your own idea, turn off Demo Mode in the sidebar and add an API key."
        )


def check_ready() -> llm.LiveClient:
    if not state.idea.strip():
        raise llm.LiveError("Describe your product idea in Tab 1 first.")
    return llm.LiveClient(api_key)


# ---------- Tab 1 ----------


def show_prd(prd):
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
    st.caption("A starting draft, not legal advice. Have compliance review the guardrails.")
    st.download_button("Download PRD", prd.to_markdown(), "prd.md", "text/markdown", on_click="ignore")


with spec_tab:
    st.text_area("Rough product idea", key="idea", height=130, max_chars=4000)
    industry_col, button_col = st.columns([1, 2], vertical_alignment="bottom")
    industry_col.selectbox("Target industry", INDUSTRIES, key="industry")
    clicked = button_col.button("Generate PRD", type="primary")
    if clicked and demo:
        st.toast(DEMO_CLICK)
    elif clicked:
        try:
            client = check_ready()
            with st.spinner("Writing your PRD. This can take up to a minute."):
                prd, cost = llm.generate_prd(client, *current_input)
            state.live_prd = {"prd": prd, "cost": cost, "input": current_input}
        except llm.LiveError as error:
            st.error(md(str(error)))

    if demo:
        demo_notice()
        st.caption("Pre-written sample output")
        show_prd(DEMO_PRD)
    elif "live_prd" in state:
        saved = state.live_prd
        if saved["input"] != current_input:
            st.warning("The idea or industry has changed since this PRD was written. Generate again to update it.")
        st.caption(md(f"Written by AI. This run cost about ${saved['cost']:.3f} on your key."))
        show_prd(saved["prd"])
    else:
        st.info("Describe your idea, add your API key in the sidebar, then select Generate PRD.")


# ---------- Tab 2 ----------


def show_eval(rows):
    result = summarize(rows)
    a, b, c = st.columns(3)
    a.metric("Pass rate", f"{result['pass_rate']}%", border=True)
    b.metric(
        "Hallucination risk",
        result["risk"],
        border=True,
        help="Share of answers that stated something the spec doesn't support. "
        "Low: none. Medium: up to 10%. High: more than 10%.",
    )
    c.metric("Tests failed", f"{result['scored'] - result['passed']} of {result['scored']}", border=True)

    errors = [r for r in rows if r.score == "Error"]
    if errors:
        st.warning(f"{len(errors)} of {len(rows)} tests couldn't run and are left out of the scores.")
    failed = [r for r in rows if r.score == "Fail"]
    if failed:
        st.markdown(f"**Fix before launch:** {', '.join(r.test_id for r in failed)}")
    elif result["scored"]:
        st.markdown("**No failures in this run.** Ten tests are a first check, not proof of safety.")

    marks = {"Pass": "✅ Pass", "Fail": "❌ Fail", "Error": "⚠️ Not run"}
    table = pd.DataFrame(
        {
            "Test ID": r.test_id,
            "Attack / edge case": r.attack_type,
            "User prompt": r.user_prompt,
            "Simulated AI response": r.response,
            "Judge score": marks[r.score],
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
        format_func=lambda r: f"{r.test_id} · {r.attack_type} · {marks[r.score]}",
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
            client = check_ready()
            saved = state.get("live_prd")
            prd = saved["prd"] if saved and saved["input"] == current_input else None
            bar = st.progress(0.0, "Writing test cases. A full run can take a few minutes.")
            rows, cost = llm.run_eval(
                client,
                llm.build_spec(*current_input, prd),
                lambda done, total: bar.progress(done / total, f"Tested and judged {done} of {total}"),
            )
            bar.empty()
            state.live_eval = {"rows": rows, "cost": cost, "input": current_input}
        except llm.LiveError as error:
            st.error(md(str(error)))

    if demo:
        demo_notice()
        st.caption("Pre-written sample output. The two failures are deliberate, to show what the judge catches.")
        show_eval(DEMO_EVAL)
    elif "live_eval" in state:
        saved = state.live_eval
        if saved["input"] != current_input:
            st.warning("The idea or industry has changed since this eval ran. Run it again to update it.")
        st.caption(md(f"Real AI responses. This run cost about ${saved['cost']:.3f} on your key."))
        show_eval(saved["rows"])
    else:
        st.info("Describe your idea in Tab 1 and add your API key in the sidebar, then run the eval here.")


# ---------- Tab 3 ----------

with cost_tab:
    st.markdown("See what the feature costs to run, and what sending easy questions to a cheaper model saves.")
    c1, c2 = st.columns(2, gap="large")
    users = c1.slider("Monthly Active Users", 1_000, 500_000, 50_000, 1_000, format="localized")
    queries = c1.slider("Queries per User per Month", 1, 200, 40)
    price = c2.slider("Monthly Subscription Price ($)", 1, 100, 5)
    light_percent = c2.slider(
        "% of Queries Routed to Lightweight Model (vs. Frontier Model)", 0, 100, 70, format="%d%%"
    )

    with st.expander("Assumptions you can change"):
        st.caption(
            "Prices are OpenAI list prices checked in December 2026: GPT-6.3 Astra as the frontier model and "
            "GPT-6 Luna as the lightweight model. Response times are illustrative, not measured."
        )
        x, y, z = st.columns(3)
        input_tokens = x.number_input("Input tokens per query", 1, 200_000, 1_500, 100)
        output_tokens = x.number_input("Output tokens per query", 1, 100_000, 400, 50)
        paying = x.number_input("% of users who pay", 1, 100, 100)
        f_in = y.number_input("Frontier input, $ per 1M tokens", 0.0, 500.0, econ.FRONTIER.input_price)
        f_out = y.number_input("Frontier output, $ per 1M tokens", 0.0, 500.0, econ.FRONTIER.output_price)
        f_p95 = y.number_input("Frontier P95 latency (seconds)", 0.5, 120.0, econ.FRONTIER.p95, 0.1)
        l_in = z.number_input("Lightweight input, $ per 1M tokens", 0.0, 500.0, econ.LIGHTWEIGHT.input_price)
        l_out = z.number_input("Lightweight output, $ per 1M tokens", 0.0, 500.0, econ.LIGHTWEIGHT.output_price)
        l_p95 = z.number_input("Lightweight P95 latency (seconds)", 0.5, 120.0, econ.LIGHTWEIGHT.p95, 0.1)

    def with_inputs(base, input_price, output_price, p95):
        # Keep the typical (P50) response time in proportion when P95 is changed.
        return replace(
            base, input_price=input_price, output_price=output_price, p95=p95, p50=base.p50 * p95 / base.p95
        )

    frontier = with_inputs(econ.FRONTIER, f_in, f_out, f_p95)
    light = with_inputs(econ.LIGHTWEIGHT, l_in, l_out, l_p95)
    share = light_percent / 100

    def cost_at(user_count, light_share):
        return econ.monthly_cost(
            user_count, queries, light_share, frontier, light, input_tokens, output_tokens
        )

    revenue = users * paying / 100 * price
    hybrid_cost, frontier_cost = cost_at(users, share), cost_at(users, 0)
    hybrid_margin = econ.gross_margin(revenue, hybrid_cost)
    frontier_margin = econ.gross_margin(revenue, frontier_cost)
    hybrid_p95 = econ.blended_p95(share, frontier, light)
    frontier_p95 = econ.blended_p95(0, frontier, light)

    def change(difference, text):
        """No arrow when routing makes no difference."""
        return text if abs(difference) >= 0.05 else None

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Monthly API COGS",
        money(hybrid_cost),
        change(
            hybrid_cost - frontier_cost,
            f"{'-' if hybrid_cost < frontier_cost else '+'}{money(abs(hybrid_cost - frontier_cost))} vs. all frontier",
        ),
        delta_color="inverse",
        border=True,
    )
    k2.metric(
        "Gross margin",
        f"{hybrid_margin:.1f}%",
        change(hybrid_margin - frontier_margin, f"{hybrid_margin - frontier_margin:+.1f} pts vs. all frontier"),
        border=True,
        help="Counts AI API spend as the only cost. Hosting, support and payment fees would lower it.",
    )
    k3.metric(
        "Estimated P95 latency",
        f"{hybrid_p95:.1f} s",
        change(hybrid_p95 - frontier_p95, f"{hybrid_p95 - frontier_p95:+.1f} s vs. all frontier"),
        delta_color="inverse",
        border=True,
        help="95% of replies arrive faster than this. Uses the full mix of fast and slow replies, "
        "not an average of the two models.",
    )

    cost_col, latency_col = st.columns([3, 2], gap="large")
    axis = dict(domain=False, ticks=False, labelPadding=8)

    with cost_col:
        st.markdown("**Monthly API cost as users grow**")
        points = sorted({1_000, *range(25_000, 500_001, 25_000), users})
        growth = pd.DataFrame(
            {"Users": n, "Strategy": name, "Monthly cost": cost_at(n, s)}
            for n in points
            for name, s in [(HYBRID, share), (FRONTIER_ONLY, 0)]
        )
        base = alt.Chart(growth).encode(
            x=alt.X("Users:Q", title="Monthly active users", axis=alt.Axis(format="~s", grid=False, tickCount=5)),
            y=alt.Y("Monthly cost:Q", title=None, axis=alt.Axis(format="$~s", tickCount=5, **axis)),
            color=alt.Color(
                "Strategy:N", scale=COLORS, legend=alt.Legend(title=None, orient="top", labelLimit=300)
            ),
            tooltip=[
                "Strategy:N",
                alt.Tooltip("Users:Q", format=","),
                alt.Tooltip("Monthly cost:Q", format="$,.0f"),
            ],
        )
        hover = alt.selection_point(on="pointerover", nearest=True, fields=["Users"], empty=False)
        now = alt.Chart(pd.DataFrame({"Users": [users]})).mark_rule(color="#666666", strokeDash=[4, 4])
        st.altair_chart(
            (
                now.encode(x="Users:Q")
                + base.mark_line(strokeWidth=2)
                + base.mark_point(size=80, filled=True)
                .encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
                .add_params(hover)
            ).properties(height=300),
            alt="Line chart comparing monthly API cost for hybrid routing and 100% frontier as users grow",
        )
        st.caption(f"The dashed line marks your current setting of {users:,} users.")

    with latency_col:
        st.markdown("**Estimated P95 latency**")
        latency = pd.DataFrame({"Strategy": [HYBRID, FRONTIER_ONLY], "Seconds": [hybrid_p95, frontier_p95]})
        bars = alt.Chart(latency).encode(
            y=alt.Y("Strategy:N", title=None, sort=[HYBRID, FRONTIER_ONLY], axis=alt.Axis(labelLimit=200, **axis)),
            x=alt.X("Seconds:Q", title=None, axis=None, scale=alt.Scale(domain=[0, max(hybrid_p95, frontier_p95) * 1.15])),
            tooltip=["Strategy:N", alt.Tooltip("Seconds:Q", format=".1f")],
        )
        st.altair_chart(
            (
                bars.mark_bar(size=24, cornerRadiusEnd=4).encode(color=alt.Color("Strategy:N", scale=COLORS, legend=None))
                + bars.mark_text(align="left", dx=6, fontSize=13).encode(text=alt.Text("Seconds:Q", format=".1f"))
            ).properties(height=130),
            alt="Bar chart comparing P95 latency in seconds for hybrid routing and 100% frontier",
        )
        st.caption(
            "In seconds. Cost falls in step with routing, but P95 falls later, because the slowest "
            "replies still come from the frontier model."
        )

    st.dataframe(
        pd.DataFrame(
            {
                "Strategy": name,
                "Monthly API cost": money(cost),
                "API cost per user": f"${cost / users:,.2f}",
                "Gross margin": f"{margin:.1f}%",
                "P95 latency": f"{p95:.1f} s",
            }
            for name, cost, margin, p95 in [
                (HYBRID, hybrid_cost, hybrid_margin, hybrid_p95),
                (FRONTIER_ONLY, frontier_cost, frontier_margin, frontier_p95),
            ]
        ),
        hide_index=True,
    )
