import pytest

from economics import FRONTIER, LIGHTWEIGHT, blended_p95, gross_margin, monthly_cost


def test_cost_matches_hand_calculation():
    # 1,500 in at $8/M + 400 out at $40/M = $0.028 per query; 1,000 users x 10 queries
    assert monthly_cost(1000, 10, 0, FRONTIER, LIGHTWEIGHT, 1500, 400) == pytest.approx(280)
    assert monthly_cost(1000, 10, 1, FRONTIER, LIGHTWEIGHT, 1500, 400) == pytest.approx(3.5)
    assert monthly_cost(1000, 10, 0.5, FRONTIER, LIGHTWEIGHT, 1500, 400) == pytest.approx(141.75)


def test_margin():
    assert gross_margin(1000, 250) == 75
    assert gross_margin(100, 150) == -50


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
