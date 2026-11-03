import torch

from bdnn.payoffs import euro_call_payoff


def test_euro_call_payoff_below_strike_is_zero():
    prices = torch.tensor([80.0, 90.0, 99.0])

    actual = euro_call_payoff(prices, K=100.0)

    torch.testing.assert_close(actual, torch.tensor([0.0, 0.0, 0.0]))


def test_euro_call_payoff_at_strike_is_zero():
    prices = torch.tensor([100.0])

    actual = euro_call_payoff(prices, K=100.0)

    torch.testing.assert_close(actual, torch.tensor([0.0]))


def test_euro_call_payoff_mixed_batch_preserves_shape():
    prices = torch.tensor([[90.0], [100.0], [110.0], [125.0]])

    actual = euro_call_payoff(prices, K=100.0)

    assert actual.shape == prices.shape
    torch.testing.assert_close(actual, torch.tensor([[0.0], [0.0], [10.0], [25.0]]))
