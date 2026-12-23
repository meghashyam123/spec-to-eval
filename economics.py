"""Unit economics and latency math for Tab 3. No AI calls, no Streamlit."""

import math
from dataclasses import dataclass

Z95 = 1.6448536269514722  # 95th percentile of the standard normal distribution


@dataclass(frozen=True)
class Model:
    """Price in dollars per 1M tokens, response time in seconds, quality as shares from 0 to 1."""

    input_price: float
    output_price: float
    p50: float
    p95: float
    handoff_rate: float  # requests passed on to a human agent
    wrong_rate: float  # requests answered incorrectly

    def api_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000

    def share_slower_than(self, seconds: float) -> float:
        """Share of responses slower than `seconds`, assuming log-normal response times."""
        sigma = math.log(self.p95 / self.p50) / Z95
        z = math.log(seconds / self.p50) / sigma
        return 0.5 * math.erfc(z / math.sqrt(2))


# List prices checked December 2026: GPT-6.3 Astra (frontier) and GPT-6 Luna (lightweight).
# Response times, handoff rates and wrong-answer rates are illustrative, not measured.
FRONTIER = Model(8.00, 40.00, p50=4.0, p95=9.0, handoff_rate=0.25, wrong_rate=0.01)
LIGHTWEIGHT = Model(0.10, 0.50, p50=1.0, p95=2.2, handoff_rate=0.30, wrong_rate=0.03)


@dataclass(frozen=True)
class Workload:
    replies_per_request: int
    input_tokens: int  # per reply
    output_tokens: int  # per reply
    agent_cost: float  # dollars for a human agent to handle one request
    wrong_cost: float  # dollars lost for each wrong answer


@dataclass(frozen=True)
class RequestCost:
    """Average dollars per incoming request, and the share that ends up resolved correctly."""

    api: float
    handoffs: float
    wrong_answers: float
    resolved_share: float

    @property
    def total(self) -> float:
        return self.api + self.handoffs + self.wrong_answers

    @property
    def per_resolved(self) -> float:
        return self.total / self.resolved_share


def request_cost(light_share: float, frontier: Model, light: Model, work: Workload) -> RequestCost:
    """Full cost of a request when `light_share` (0 to 1) goes to the lightweight model.

    A handoff still gets resolved, by an agent. A wrong answer does not count as resolved.
    """

    def blend(value):
        return light_share * value(light) + (1 - light_share) * value(frontier)

    wrong = blend(lambda m: m.wrong_rate)
    return RequestCost(
        api=work.replies_per_request * blend(lambda m: m.api_cost(work.input_tokens, work.output_tokens)),
        handoffs=blend(lambda m: m.handoff_rate) * work.agent_cost,
        wrong_answers=wrong * work.wrong_cost,
        resolved_share=1 - wrong,
    )


def break_even_handoff(frontier: Model, light: Model, work: Workload) -> float:
    """Handoff rate at which the lightweight model costs the same per resolved request.

    Below it, routing saves money. A negative result means routing can't pay off at any rate.
    """
    target = request_cost(0, frontier, light, work).per_resolved
    current = request_cost(1, frontier, light, work)
    return (target * current.resolved_share - current.api - current.wrong_answers) / work.agent_cost


def blended_p95(light_share: float, frontier: Model, light: Model) -> float:
    """P95 of the combined traffic.

    Averaging the two P95s would be wrong: the slowest 5% of all requests come mostly
    from the slower model. This finds the time that exactly 5% of all requests exceed.
    """
    low, high = min(light.p50, frontier.p50), max(light.p95, frontier.p95)
    for _ in range(60):
        mid = (low + high) / 2
        slower = light_share * light.share_slower_than(mid) + (
            1 - light_share
        ) * frontier.share_slower_than(mid)
        if slower > 0.05:
            low = mid
        else:
            high = mid
    return high
