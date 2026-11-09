# Neural BSDE solvers

PyTorch implementations of Deep BSDE (forward DNN) and backward DNN solvers for
one-dimensional European call pricing. Experiments compare both solvers
against the analytical Black–Scholes price, including variation across random seeds.

## Setup

Requires Python 3.12+ and Poetry. Run from the project directory:

```bash
poetry install --with dev
```

## Main modules

Under `src/dnn/`:

- `config.py`: model and training settings.
- `simulation.py`, `payoffs.py`: asset paths and terminal payoffs.
- `nn.py`, `solver.py`: neural networks, training and price estimation.
- `black_scholes.py`: analytical reference price.
- `result.py`: results, validation history and JSON output.

## Usage

```bash
# Compare both solvers for one configuration.
poetry run python experiments/european_comparison.py

# Compare prices across 20 random seeds.
poetry run python experiments/rndm_seeds_comparison.py

# Run tests.
poetry run pytest
```

Edit `Config(...)` in the experiment scripts to change settings.
Outputs are saved in timestamped folders under `results/`.

## License

Copyright 2026 Vadym Tunik.
Licensed under the [Apache License 2.0](LICENSE).
