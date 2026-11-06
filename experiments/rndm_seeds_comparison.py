if __name__ == "__main__":
    from datetime import datetime, timezone
    from pathlib import Path

    import matplotlib.pyplot as plt

    from dnn import euro_call_payoff
    from dnn.config import Config
    from dnn.black_scholes import black_scholes_call
    from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiment_dir = Path(__file__).resolve().parents[1] / "results" / f"random_seeds_comparison_{run_id}"

    n_iterations = 5_000
    # Section 5.1: European call on stock 1 from Table 1.
    x0 = 100.; strike = 100.; r = 0.01; q = 0.03; sigma = 0.2; time_to_maturity = 1.
    ref_value = black_scholes_call(x0=x0, strike=strike, r=r, q=q, sigma=sigma, maturity=time_to_maturity)
    backward_results = []
    forward_results = []
    for run in range(20):
        seed = 2026 + run * (n_iterations + 2)
        output_dir = experiment_dir / f"seed_{seed}"

        
        cfg = Config(
            d=1,
            x0=x0,
            strike=strike,
            time_to_maturity=time_to_maturity,
            r=r,
            q=q,
            sigma=sigma,
            payoff_function=euro_call_payoff,

            # Numerical settings specified in Section 5.
            n_time_steps=100,
            batch_size=5_000,
            n_iterations=n_iterations,
            validation_interval=100,
            n_best_checkpoints=10,

            # Implementation choices—not specified numerically in the paper.
            learning_rate=0.1,
            random_seed=seed,
            y0_init_range=(0.0, 10.0),
            z0_init_range=(0.0, 1.0),
            display_log=False,
        )


        bdnn_solver = BackwardDeepNeuralNetworkSolver(cfg)
        bdnn_result = bdnn_solver.solve(reference_price=ref_value)
        bdnn_result.save(output_dir / "backward.json")
        backward_results.append(bdnn_result)

        fdnn_solver = ForwardDeepNeuralNetworkSolver(cfg)
        fdnn_result = fdnn_solver.solve(reference_price=ref_value)
        fdnn_result.save(output_dir / "forward.json")
        forward_results.append(fdnn_result)

        print(f"reference: {ref_value:.4f}")
        for label, result in [("backward", bdnn_result), ("forward", fdnn_result)]:
            relative_error = result.relative_error
            error_text = "undefined" if relative_error is None else f"{relative_error:.2%}"
            print(f"{label} DNN value: {result.price:.4f}, rel.error: {error_text}, "
                f"elapsed: {result.elapsed_seconds:.2f}s")
        print(f"price difference: {abs(bdnn_result.price - fdnn_result.price):.4f}")
        print(f"Results saved to {output_dir}")
    

    runs = list(range(1, len(backward_results) + 1))
    fig, (price_ax, error_ax) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, layout="constrained"
    )
    for label, results, marker, color in [
        ("Backward DNN", backward_results, "o", "#000000"),
        ("Forward DNN", forward_results, "s", "#FF4800"),
    ]:
        price_ax.plot(
            runs, [result.price for result in results],
            marker=marker, label=label, color=color,
        )

        errors = [
            100 * result.relative_error
            if result.relative_error is not None else float("nan")
            for result in results
        ]
        error_ax.plot(runs, errors, marker=marker, label=label, color=color)

    price_ax.axhline(
        ref_value, color='red', linestyle="--",
        label=f"Black-Scholes ({ref_value:.4f})",
    )
    price_ax.set_ylabel("Reported option price")
    price_ax.legend()
    error_ax.set_ylabel("Absolute relative error (%)")
    error_ax.set_xlabel("Run (same seed for both solvers within each run)")
    error_ax.set_xticks(runs)
    error_ax.legend()
    for ax in (price_ax, error_ax):
        ax.grid(True)
    fig.suptitle("European call: comparison across random seeds")

    fig.savefig(experiment_dir / f"seed_comparison.png", dpi=300)
    plt.close(fig)
    print(f"Comparison plot saved to {experiment_dir}")
