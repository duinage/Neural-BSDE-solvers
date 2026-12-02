import torch
import numpy as np

from dnn.market import AssetParameter, asset_parameter, correlated_normals

 
def sample_paths(
        x0: AssetParameter, r: float, q: AssetParameter, sigma: AssetParameter, t2maturity: float,
        n_tsteps: int, batch_size: int, random_seed: int = 2026, *, d: int = 1, correlation: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate d Euler GBMs with constant pairwise Brownian correlation.

    States have shape (batch_size, n_tsteps + 1, d) and Brownian
    increments have shape (batch_size, n_tsteps, d).
    """
    if type(d) is not int or d < 1:
        raise ValueError("d must be a positive integer.")
    rng = np.random.default_rng(seed=random_seed)
    
    dW = correlated_normals(rng, (batch_size, n_tsteps, d), correlation)
    dt = t2maturity/n_tsteps # or 'h' in literature/references
    sqrt_dt = dt ** 0.5
    dW = sqrt_dt * dW

    X = np.empty(shape=(batch_size, n_tsteps+1, d))
    X[:,0,:] = asset_parameter(x0, d, "x0")
    yields = np.asarray(asset_parameter(q, d, "q"))
    volatility = np.asarray(asset_parameter(sigma, d, "sigma"))

    for i in range(n_tsteps):
        X[:,i+1,:] = X[:,i,:] + (r-yields) * X[:,i,:] * dt + volatility * X[:,i,:] * dW[:,i,:]

    X = torch.tensor(X, dtype=torch.float32)
    dW = torch.tensor(dW, dtype=torch.float32)
    return X, dW


if __name__ == "__main__":
    x0 = 100

    X, dW = sample_paths(x0=100., r=0.03, q=0.02, sigma=0.2, t2maturity=1., n_tsteps=100, batch_size=2)

    print(f"{X.shape=}")

    import matplotlib.pyplot as plt

    for j in range(2):
        plt.plot(np.linspace(0,1,X.shape[1]), X[j, :, 0])
    plt.grid()
    plt.show()
