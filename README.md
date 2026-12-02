# Neural BSDE solvers

PyTorch implementations of Deep BSDE (forward DNN) and backward DNN for
European option pricing with one or more underlying assets. The five single-asset experiments compare accuracy,
training stability and computational cost against Black–Scholes and Monte Carlo.

## Setup

Requires Python 3.12+ and Poetry. From this project directory:

```bash
poetry install --with dev
poetry run python src/main.py --help
```

Keep `poetry.lock` to use the recorded dependency versions.

## Start here

```bash
# Check the installation with a small two-solver example.
poetry run python src/main.py demo --smoke

# Check all five experiment pipelines with small workloads.
poetry run python src/main.py all --smoke

# Run all five studies with the thesis settings (can take hours).
poetry run python src/main.py all --output-dir results/thesis_run
```

`--smoke` checks execution only; its results are not comparable to the thesis.
With no arguments, the launcher displays help. It never starts training implicitly.
Each study runs in a separate process to isolate random and Torch runtime settings.
The `all` command excludes the introductory demo and stops if a study fails.
It saves a `manifest.json` recording commands, output directories and completion status.
Use a new output directory for each run; existing results are never overwritten.

## Price a multi-asset option

Set `d` to the number of assets. Each asset has an independent Brownian
motion and shares the same initial price, dividend yield and volatility.
This example prices one call on the equally weighted arithmetic basket.

```python
from dnn.config import Config
from dnn.payoffs import basket_call_payoff
from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver

cfg = Config(d=10, x0=100., strike=100., time_to_maturity=1.,
             r=0.01, q=0.03, sigma=0.2, n_time_steps=20, batch_size=128,
             payoff_function=basket_call_payoff)
for solver in (BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver):
    print(solver(cfg).solve().price)
```

A custom payoff takes terminal prices of shape `(batch_size, d)` and returns
one value per path of shape `(batch_size, 1)`. Both solvers use the existing
linear pricing driver. For a basket benchmark, use `dnn.monte_carlo.evaluate_plain_mc`.

## Run one experiment

| Command | Thesis section | Default experiment |
| --- | --- | --- |
| `seeds` | 4.2.1 | 20 paired seeds, 5,000 updates, learning rate 0.1; average ten selected checkpoints |
| `frozen` | 4.2.2 | Train once; 20 fresh evaluations at 5,000, 50,000 and 200,000 paths |
| `stability` | 4.2.3 | Five seeds at each of four learning rates; final validation prices |
| `efficiency` | 4.2.4 | Five seeds at 500, 1,000, 2,500 and 5,000 updates; independent final pricing |
| `short-budget` | 4.2.5 | Four methods, six time caps and 20 replicates; separate variance diagnostics |

```bash
poetry run python src/main.py seeds
poetry run python src/main.py frozen
poetry run python src/main.py stability
poetry run python src/main.py efficiency
poetry run python src/main.py short-budget

# Inspect or override a study's settings.
poetry run python src/main.py efficiency --help
poetry run python src/main.py efficiency --seeds 2 --budgets 500 1000
```

Overrides change the experimental protocol. The defaults retain the original
market parameters, architectures, seeds, training order and pricing rules.
The existing commands also work, for example:
`poetry run python experiments/training_stability.py --smoke`.

To repeat fixed-model evaluations without retraining, supply matching files
from an earlier frozen experiment:

```bash
poetry run python src/main.py frozen \
  --result results/previous_run/training_result.json \
  --weights results/previous_run/backward_final.pt
```

## Results and reproducibility

By default, each study writes to a new timestamped folder under `results/`.
The suite places the studies in named subfolders of its output directory.

- **Seeds/demo:** per-solver result JSON; the seed study also saves a comparison plot.
- **Frozen:** individual estimates in `evaluations.csv`, `summary.json`, protocol,
  final weights and plots.
- **Stability:** `runs.csv`, `checkpoints.csv`, summaries, protocol, per-run weights and plots.
- **Efficiency:** `runs.csv`, `pricing.csv`, `target_budgets.csv`, summaries,
  protocol, per-run weights and plots. Use the independent pricing outputs for
  the thesis comparison, not the selected-checkpoint price in `training_result.json`.
- **Short budget:** calibration, workloads, requests, diagnostics, summaries and plots.

Fixed seeds reproduce the numerical procedure. Exact floating-point results can
still depend on library versions, hardware and thread settings. Measured times
are not reproducible constants. The short-budget experiment recalibrates work
from local timings, so update counts, MC path counts, prices and deadline outcomes
can differ on a rerun. Its reported time caps are not hard process timeouts.
For the original thesis numbers, retain the original saved outputs and protocols.
`results/` is Git-ignored; archive those files separately.

## Code organisation

- `src/main.py`: command-line launcher.
- `src/dnn/experiments/`: one workflow per study. Read `run()` for the procedure,
  `parse_args()` for settings, then the named helpers for individual steps.
- `src/dnn/experiments/common.py`: shared output handling and demo/seed configuration.
- `src/dnn/experiments/reports/`: summary statistics and table exports.
- `src/dnn/experiments/plots/`: plot generation, separate from numerical work.
- `experiments/`: small entry points retaining the original script commands.
- `src/dnn/`: solvers, networks, simulation, payoffs, evaluation and MC baselines.

## Verification

```bash
poetry run pytest
```

Regression tests compare small numerical runs against outputs captured before
the refactor. Short-budget tests use fixed workloads to separate numerical changes
from timing calibration. Timings are excluded from numerical comparisons.

## License

Copyright 2026 Vadym Tunik.
Licensed under the [Apache License 2.0](LICENSE).
