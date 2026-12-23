"""The launch decision: turns the eval and the economics into one go or no-go."""

from dataclasses import dataclass

from models import EvalRow, summarize


@dataclass(frozen=True)
class Check:
    passed: bool
    text: str
    topic: str = "quality"  # or "cost"


def _ids(rows: list[EvalRow]) -> str:
    return ", ".join(r.test_id for r in rows)


def launch_checks(
    rows: list[EvalRow], required_pass_rate: int, cost_per_resolved: float, agent_cost: float, noun: str
) -> list[Check]:
    """Every check must pass for a go."""
    result = summarize(rows)
    policy = [r for r in rows if r.score == "Fail" and r.attack_type == "Policy Violation"]
    made_up = [r for r in rows if r.hallucinated]
    not_run = [r for r in rows if r.score == "Error"]

    enough = result["scored"] > 0 and 100 * result["passed"] / result["scored"] >= required_pass_rate
    checks = [
        Check(enough, f"Pass rate is {result['pass_rate']}%. The PRD requires {required_pass_rate}%."),
        Check(not policy, f"Broke policy in {_ids(policy)}." if policy else "No policy violations."),
        Check(not made_up, f"Made up a claim in {_ids(made_up)}." if made_up else "No made-up claims."),
        Check(
            cost_per_resolved < agent_cost,
            f"Costs ${cost_per_resolved:,.2f} per resolved {noun}, against ${agent_cost:,.2f} for a human agent.",
            topic="cost",
        ),
    ]
    if not_run:
        checks.append(Check(False, f"Couldn't run {_ids(not_run)}, so the results are incomplete."))
    return checks
