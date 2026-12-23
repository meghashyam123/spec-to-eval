# Spec-to-Eval

A web app that helps product managers turn a rough AI feature idea into a PRD, an adversarial test run and a cost forecast.

**[Try the live app](https://spec-to-eval-pm.streamlit.app/)**. No account or API key needed.

![The test results tab](docs/eval.jpg)

## The problem

AI features often reach launch with three questions unanswered: What exactly should it do and never do? How does it behave when people try to break it? What will it cost at scale? This app answers a first version of all three in one place.

## How to use it

The app opens in **Free Demo Mode** with a pre-written example, an AI refund assistant for a payments app. It needs no account or key.

1. **Spec & Risk Auditor** turns an idea into a PRD with edge cases, compliance guardrails and success metrics.
2. **Golden Dataset & Hallucination Eval** shows ten hostile or confusing messages, the assistant's replies, and a judge's verdict on each.
3. **Unit Economics & Latency** shows API cost, gross margin and P95 latency as you move the sliders.

To test your own idea, turn off Demo Mode and paste an OpenAI or Anthropic API key. The key is held in memory for your visit and never saved. Your provider bills you, and the app shows the approximate cost of each run.

## How the live eval works

1. A stronger model writes ten test messages and the correct behavior for each.
2. A lightweight model plays the assistant and answers each message separately.
3. The stronger model judges each answer against the spec. A made-up claim always counts as a failure.

| | Writes and judges | Plays the assistant |
|---|---|---|
| OpenAI | `gpt-6.2-sol` | `gpt-6-luna` |
| Anthropic | `claude-sonnet-5-6` | `claude-haiku-5-5` |

To change models, edit the table at the top of `llm.py`.

## Limits

- Ten tests are a first check, not proof that a feature is safe. AI judges also make mistakes.
- The PRD is a draft, not legal advice.
- Tab 3 uses list prices from December 2026 and illustrative response times. You can change both in the app. Gross margin counts AI API spend as the only cost.

## Run it on your computer

Needs Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

To run the tests: `pip install pytest`, then `pytest`.
