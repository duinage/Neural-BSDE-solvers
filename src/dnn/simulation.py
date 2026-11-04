import torch
import numpy as np

 
def sample_paths(
        x0: float, r: float, q: float, sigma: float, t2maturity: float, 
        n_tsteps: int, batch_size: int, random_seed: int = 2026
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The function generates forward paths.
    
    X - underlying asset with dynamics dX_t = (r-q) X_t dt + sigma X_t dW_t.
    The following code utilize Euler discretization scheme.

    X.shape   == (batch_size, n_tsteps + 1, 1)
    dW.shape  == (batch_size, n_tsteps, 1)

    Parameters:
        x0: initial asset's price
        r: interesr rate
        q: dividend rate
        sigma: volatility
        t2maturity: time to maturity
        n_tsteps: number of time steps
        batch_size: number of Monte Carlo simulation pathes

    Return:
        X (PyTorch tensor):
        dW (PyTorch tensor):
    """
    rng = np.random.default_rng(seed=random_seed)
    
    dW = rng.standard_normal(size=(batch_size, n_tsteps, 1))
    dt = t2maturity/n_tsteps # or 'h' in literature/references
    sqrt_dt = dt ** 0.5
    dW = sqrt_dt * dW

    X = np.empty(shape=(batch_size, n_tsteps+1, 1))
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
