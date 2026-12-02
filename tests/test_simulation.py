import torch

from dnn.simulation import sample_paths


def test_sample_paths_shapes_and_initial_values():
    paths, increments = sample_paths(
        x0=100.0, r=0.03, q=0.02, sigma=0.2,
        t2maturity=1.0, n_tsteps=100, batch_size=10,
    )

    assert paths.shape == (10, 101, 1)
    assert increments.shape == (10, 100, 1)
    torch.testing.assert_close(paths[:, 0, :], torch.full((10, 1), 100.0))
    assert torch.isfinite(paths).all()
    assert torch.isfinite(increments).all()


def test_sample_paths_one_step_without_volatility():
    paths, _ = sample_paths(
        x0=100.0, r=0.12, q=0.02, sigma=0.0,
        t2maturity=1.0, n_tsteps=1, batch_size=3,
    )

    # One Euler step gives 100 * (1 + (0.12 - 0.02) * 1) = 110.
    expected = torch.tensor([[[100.0], [110.0]]]).repeat(3, 1, 1)
    torch.testing.assert_close(paths, expected)


def test_sample_paths_match_returned_brownian_increments():
    paths, increments = sample_paths(
        x0=100.0, r=0.0, q=0.0, sigma=0.2,
        t2maturity=0.5, n_tsteps=8, batch_size=5, random_seed=42,
    )

    # With zero drift, the Euler solution is a product of random growth factors.
    expected = 100.0 * torch.cumprod(1.0 + 0.2 * increments, dim=1)
    torch.testing.assert_close(paths[:, 1:, :], expected)


def test_brownian_increments_scale_with_square_root_of_time():
    def increments_at(maturity: float) -> torch.Tensor:
        _, increments = sample_paths(
            x0=100.0, r=0.03, q=0.02, sigma=0.2, t2maturity=maturity,
            n_tsteps=8, batch_size=5, random_seed=42,
        )
        return increments

    short_increments = increments_at(0.25)
    long_increments = increments_at(1.0)

    # Identical Gaussian draws and four times the dt imply twice the increments.
    torch.testing.assert_close(long_increments, 2.0 * short_increments)
