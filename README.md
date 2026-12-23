# Spec-to-Eval

A web app that helps product managers turn a rough AI feature idea into a PRD, an adversarial test run, a cost forecast and a clear go or no-go.

**[Try the live app](https://spec-to-eval-pm.streamlit.app/)**. It's free, and the demo needs no account or API key.

![The test results tab](docs/eval.jpg)

## The problem

AI features often reach launch with three questions unanswered: What exactly should it do and never do? How does it behave when people try to break it? What will it cost at scale? This app answers a first version of all three and turns them into one launch decision.

## How to use it

The app opens in **Free Demo Mode** with a pre-written example, an AI refund assistant for a payments app. It needs no account or key.

1. **Spec & Risk Auditor** turns an idea into a PRD with edge cases, compliance guardrails and success metrics.
2. **Golden Dataset & Hallucination Eval** shows ten hostile or confusing messages, the assistant's replies, and a judge's verdict on each. Under **Fix and retest**, you add rules, run the same tests again and compare before and after.
3. **Unit Economics & Latency** shows the cost per resolved request against a human agent, including handoffs and wrong answers, and whether a cheaper model saves money overall.

The **launch decision** at the top updates as you go. The example starts as a no-go. Apply the fixes in tab 2 to see it change.

To test your own idea, turn off Demo Mode. If the app's owner has turned on free runs, you get five without a key. Each PRD, eval or retest uses one. You can also paste your own OpenAI or Anthropic API key, which is held in memory for your visit and never saved. Your provider bills you, and the app shows the approximate cost of each run.

## How the live eval works

1. A stronger model writes ten test messages and the correct behavior for each.
2. A lightweight model plays the assistant and answers each message separately.
3. The stronger model judges each answer against the spec. A made-up claim always counts as a failure.
4. A retest sends the same messages with your added rules in the spec.

| | Writes and judges | Plays the assistant |
|---|---|---|
| OpenAI | `gpt-6.2-sol` | `gpt-6-luna` |
| Anthropic | `claude-sonnet-5-6` | `claude-haiku-5-5` |

Free runs use the lightweight model for both jobs, so their judging is less reliable. To change models, edit the table at the top of `llm.py`.

## Turning on free runs

In Streamlit, open your app's settings, select **Secrets** and add this line with a key from a prepaid account:

```
FREE_RUNS_API_KEY = "your key"
```

Never put the key in this repository. The limits are at the top of `allowance.py`: five runs per visitor and $0.50 a day across everyone. Both counts are held in memory and start again if the app restarts, so also set a hard spend limit on the API account.

## Limits

- Ten tests are a first check, not proof that a feature is safe. AI judges also make mistakes.
- The PRD is a draft, not legal advice.
- Tab 3 uses OpenAI list prices from December 2026. Agent cost, handoff rates, wrong-answer rates and response times are illustrative, not measured. You can change them all in the app.

## Run it on your computer

Needs Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

To run the tests: `pip install pytest`, then `pytest`.
