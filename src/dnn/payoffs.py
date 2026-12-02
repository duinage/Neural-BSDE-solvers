import torch


def euro_call_payoff(
        X: torch.Tensor,
        K: float
    ) -> torch.Tensor:
    """
    The function calculates elementwise European call option payoff

    Y_n = g(X_n) = max(X_n - K, 0)
    """
    return torch.clamp(X - K, min=0.)


def basket_call_payoff(X: torch.Tensor, K: float) -> torch.Tensor:
    """European call on the equally weighted arithmetic mean of the assets."""
    return torch.clamp(X.mean(dim=-1, keepdim=True) - K, min=0.)


if __name__ == "__main__":
    c = euro_call_payoff(
        torch.tensor([1,2,3]),
        2
    )
    print(c)