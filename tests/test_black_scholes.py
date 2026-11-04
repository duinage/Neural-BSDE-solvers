import math

import pytest

from dnn.black_scholes import black_scholes_call


@pytest.mark.parametrize("r, q, expected", [
    (0.01, 0.03, 6.866891205286137),
    (0.05, 0.0, 10.450583572185565),
])
def test_call_matches_reference_values(r, q, expected):
    price = black_scholes_call(
        x0=100.0, strike=100.0, r=r, q=q, sigma=0.2, maturity=1.0
    )

    assert price == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("spot, expected", [
    (90.0, 0.0), (100.0, 0.0), (110.0, 10.0),
])
def test_call_at_maturity_equals_intrinsic_value(spot, expected):
    price = black_scholes_call(
        x0=spot, strike=100.0, r=0.05, q=0.02, sigma=0.2, maturity=0.0
    )

    assert price == expected


@pytest.mark.parametrize("spot", [80.0, 120.0])
def test_zero_volatility_call_matches_discounted_deterministic_payoff(spot):
    price = black_scholes_call(
        x0=spot, strike=100.0, r=0.05, q=0.02, sigma=0.0, maturity=2.0
    )

    terminal_price = spot * math.exp((0.05 - 0.02) * 2.0)
    expected = math.exp(-0.05 * 2.0) * max(terminal_price - 100.0, 0.0)
    assert price == pytest.approx(expected)


@pytest.mark.parametrize("field, value", [
    ("x0", 0.0), ("x0", -1.0),
    ("strike", 0.0), ("strike", -1.0),
    ("sigma", -0.2), ("maturity", -1.0),
])
def test_call_rejects_invalid_inputs(field, value):
    parameters = dict(
        x0=100.0, strike=100.0, r=0.01, q=0.03, sigma=0.2, maturity=1.0
    )
    parameters[field] = value

    with pytest.raises(ValueError):
        black_scholes_call(**parameters)
