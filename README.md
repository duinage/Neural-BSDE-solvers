# Neural BSDE solvers for European option pricing

This project compares two PyTorch pricing methods, Deep BSDE (forward DNN) and backward DNN.
Five single-stock studies measure pricing accuracy, training stability, and computational cost using Black–Scholes and Monte Carlo benchmarks.
A separate study compares both solvers with exact-terminal Monte Carlo for baskets of 5, 10, 20, and 50 correlated stocks.

## Quick start

With Python 3.12+ and Poetry installed, run:

```bash
poetry install --with dev
poetry run python src/main.py demo --smoke
```

| To run | Command |
| --- | --- |
| Five single-stock studies | `poetry run python src/main.py all` |
| European basket comparison | `poetry run python src/main.py basket-comparison` |
| List individual studies | `poetry run python src/main.py --help` |

Results are saved under `results/`. See the [solver code](src/dnn/solver.py) and [experiments](src/dnn/experiments/) for implementation details.

[Apache License 2.0](LICENSE)
