import pytest

from economics import FRONTIER, LIGHTWEIGHT, Workload, blended_p95, break_even_handoff, request_cost

WORK = Workload(replies_per_request=5, input_tokens=1500, output_tokens=400, agent_cost=6, wrong_cost=25)


def test_cost_matches_hand_calculation():
    # Frontier: 5 replies x $0.028 = $0.14 API, 25% x $6 = $1.50 handoffs, 1% x $25 = $0.25 mistakes
    cost = request_cost(0, FRONTIER, LIGHTWEIGHT, WORK)
    assert (cost.api, cost.handoffs, cost.wrong_answers) == pytest.approx((0.14, 1.50, 0.25))
    assert cost.per_resolved == pytest.approx(1.89 / 0.99)


def test_hybrid_is_between_the_two_models():
    frontier, half, light = (request_cost(s, FRONTIER, LIGHTWEIGHT, WORK) for s in (0, 0.5, 1))
    assert half.total == pytest.approx((frontier.total + light.total) / 2)
    assert light.api < half.api < frontier.api
    assert frontier.per_resolved < half.per_resolved < light.per_resolved


def test_break_even_is_the_exact_tipping_point():
    from dataclasses import replace

    limit = break_even_handoff(FRONTIER, LIGHTWEIGHT, WORK)
    base = request_cost(0, FRONTIER, LIGHTWEIGHT, WORK).per_resolved
    at = lambda rate: request_cost(0.7, FRONTIER, replace(LIGHTWEIGHT, handoff_rate=rate), WORK).per_resolved
    assert at(limit) == pytest.approx(base)
    assert at(limit - 0.01) < base < at(limit + 0.01)


def test_p95_equals_single_model_at_the_ends():
    assert blended_p95(0, FRONTIER, LIGHTWEIGHT) == pytest.approx(9.0, abs=0.01)
    assert blended_p95(1, FRONTIER, LIGHTWEIGHT) == pytest.approx(2.2, abs=0.01)


def test_p95_falls_steadily_with_routing():
    values = [blended_p95(s / 10, FRONTIER, LIGHTWEIGHT) for s in range(11)]
    assert values == sorted(values, reverse=True)


def test_p95_matches_simulation():
    import math
    import random

    rng = random.Random(1)

    def draw(m):
        return m.p50 * math.exp(rng.gauss(0, 1) * math.log(m.p95 / m.p50) / 1.644854)

    samples = sorted(draw(LIGHTWEIGHT if rng.random() < 0.7 else FRONTIER) for _ in range(200_000))
    assert blended_p95(0.7, FRONTIER, LIGHTWEIGHT) == pytest.approx(samples[190_000], rel=0.02)
