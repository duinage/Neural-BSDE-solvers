import torch
import numpy as np

 
def sample_paths(
        x0: float, r: float, q: float, sigma: float, t2maturity: float, 
        n_tsteps: int, batch_size: int, random_seed: int = 2026, *, d: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate d independent Euler GBMs with common x0, q and sigma.

    States have shape (batch_size, n_tsteps + 1, d) and Brownian
    increments have shape (batch_size, n_tsteps, d).
    """
    if type(d) is not int or d < 1:
        raise ValueError("d must be a positive integer.")
    rng = np.random.default_rng(seed=random_seed)
    
    dW = rng.standard_normal(size=(batch_size, n_tsteps, d))
    dt = t2maturity/n_tsteps # or 'h' in literature/references
    sqrt_dt = dt ** 0.5
    dW = sqrt_dt * dW

    X = np.empty(shape=(batch_size, n_tsteps+1, d))
    X[:,0,:] = x0

    for i in range(n_tsteps):
        X[:,i+1,:] = X[:,i,:] + (r-q) * X[:,i,:] * dt + sigma * X[:,i,:] * dW[:,i,:]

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
