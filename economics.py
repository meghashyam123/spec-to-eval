"""Unit economics and latency math for Tab 3. No AI calls, no Streamlit."""

import math
from dataclasses import dataclass

Z95 = 1.6448536269514722  # 95th percentile of the standard normal distribution


@dataclass(frozen=True)
class Model:
    """Price in dollars per 1M tokens, and response time in seconds."""

    input_price: float
    output_price: float
    p50: float
    p95: float

    def cost_per_query(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000

    def share_slower_than(self, seconds: float) -> float:
        """Share of responses slower than `seconds`, assuming log-normal response times."""
        sigma = math.log(self.p95 / self.p50) / Z95
        z = math.log(seconds / self.p50) / sigma
        return 0.5 * math.erfc(z / math.sqrt(2))


# List prices checked December 2026: GPT-6.3 Astra (frontier) and GPT-6 Luna (lightweight).
# Response times are illustrative planning assumptions, not benchmarks.
FRONTIER = Model(input_price=8.00, output_price=40.00, p50=4.0, p95=9.0)
LIGHTWEIGHT = Model(input_price=0.10, output_price=0.50, p50=1.0, p95=2.2)


def monthly_cost(users, queries_per_user, light_share, frontier, light, input_tokens, output_tokens):
    """Monthly API cost in dollars when `light_share` (0 to 1) goes to the lightweight model."""
    blended = light_share * light.cost_per_query(input_tokens, output_tokens) + (
        1 - light_share
    ) * frontier.cost_per_query(input_tokens, output_tokens)
    return users * queries_per_user * blended


def gross_margin(revenue: float, cost: float) -> float:
    """Gross margin in percent, counting AI API spend as the only cost."""
    return (revenue - cost) / revenue * 100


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
