"""Asset parameters and Brownian shocks for a constant-correlation market."""

import numpy as np

AssetParameter = float | tuple[float, ...] | list[float]


def asset_parameter(value: AssetParameter, d: int, name: str) -> float | tuple[float, ...]:
    array = np.asarray(value, dtype=float)
    if array.shape not in ((), (d,)) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and either scalar or length {d}.")
    if name == "sigma" and (array < 0).any():
        raise ValueError("Volatilities must be nonnegative.")
    return float(array) if array.ndim == 0 else tuple(array.tolist())


def validate_correlation(d: int, rho: float) -> None:
    if type(d) is not int or d < 1:
        raise ValueError("d must be a positive integer.")
    lower = -1 / (d - 1) if d > 1 else -1
    if not lower <= rho <= 1:
        raise ValueError(f"Pairwise correlation must be between {lower} and 1.")


def correlated_normals(rng: np.random.Generator, shape: tuple[int, ...], rho: float):
    """Apply the symmetric square root of the equicorrelation matrix."""
    d = shape[-1]
    validate_correlation(d, rho)
    normals = rng.standard_normal(shape)
    if rho and d > 1:
        # The asset mean and the deviations from it are the two eigenspaces.
        mean = normals.mean(axis=-1, keepdims=True)
        normals *= np.sqrt(1 - rho)
        normals += (np.sqrt(max(0., 1 + (d - 1) * rho)) - np.sqrt(1 - rho)) * mean
    return normals
