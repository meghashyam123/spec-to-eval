# Project: Spec-to-Eval (AI Product Lifecycle & Evaluation Workbench)

## Goal
A clean, executive-ready web app built with Python and Streamlit that helps Product Managers turn rough AI feature ideas into compliant PRDs, automated adversarial evals, and unit economics forecasts.

## Key Constraints & UX
- **Sidebar:**
  - Toggle: "Run in Free Demo Mode" (default ON so recruiters can test instantly with zero setup) vs. "Live AI Mode".
  - Password input field for "OpenAI or Anthropic API Key" (used only in memory when Live AI Mode is selected).
  - Pre-loaded sample button: "Load Fintech Refund Assistant Example".
- **Tab 1: Spec & Risk Auditor**
  - Input: Text area for rough product idea + Target Industry dropdown (Fintech, Healthcare, E-Commerce, B2B SaaS).
  - Output: Structured PRD covering User Story, Functional Requirements, Edge Cases, Compliance/PII Guardrails, and Success Metrics.
- **Tab 2: Golden Dataset & Hallucination Eval**
  - Button: "Generate 10 Adversarial Test Cases & Run Eval".
  - Output: A clean interactive dataframe/table showing: Test ID, Attack/Edge-Case Type (Prompt Injection, Ambiguous Input, Policy Violation), User Prompt, Simulated AI Response, LLM-as-a-Judge Score (Pass/Fail), and Judge Reasoning.
  - Display top-level KPI metrics: Pass Rate % and Hallucination Risk Level.
- **Tab 3: AI Unit Economics & Latency Simulator**
  - Pure math & interactive charts (no API key needed).
  - Sliders: Monthly Active Users (1k to 500k), Queries per User/Month, Monthly Subscription Price ($), and "% of Queries Routed to Lightweight Model (vs. Frontier Model)".
  - Output: Real-time KPI cards for Monthly API COGS, Gross Margin %, and Estimated P95 Latency, plus a clean bar/line chart comparing "100% Frontier Model" vs. "Hybrid Smart Routing".

## Version 2 changes (these replace the matching parts above)
- **Launch decision:** A go or no-go at the top of every tab, with reasons. It needs the PRD's pass rate, no policy violations, no made-up claims, and a cost per resolved request below a human agent's.
- **Tab 2, fix and retest:** Add rules to the spec, rerun the same tests, and see before and after.
- **Tab 3, full cost:** Cost per resolved request replaces subscription price and gross margin. Costs include handoffs to human agents and wrong answers, so the app shows when a cheaper model costs more overall.
- **Why I Built This:** A tab with the problem, key decisions and what was left out. The text is in `WHY.md`.
