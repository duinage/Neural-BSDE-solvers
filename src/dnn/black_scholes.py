import math


def black_scholes_call(
    x0: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
) -> float:
    if x0 <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive.")
    if maturity < 0 or sigma < 0:
        raise ValueError("Maturity and volatility must be nonnegative.")

    if maturity == 0:
        return max(x0 - strike, 0.0)

    spot_pv = x0 * math.exp(-q * maturity)
    strike_pv = strike * math.exp(-r * maturity)

    if sigma == 0:
        return max(spot_pv - strike_pv, 0.0)

    def normal_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    vol_sqrt_t = sigma * math.sqrt(maturity)
    d1 = (
        math.log(x0 / strike)
        + (r - q + 0.5 * sigma**2) * maturity
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    return spot_pv * normal_cdf(d1) - strike_pv * normal_cdf(d2)