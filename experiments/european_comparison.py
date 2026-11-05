if __name__ == "__main__":
    from datetime import datetime, timezone
    from pathlib import Path

    from dnn import euro_call_payoff
    from dnn.config import Config
    from dnn.black_scholes import black_scholes_call
    from dnn.solver import BackwardDeepNeuralNetworkSolver, ForwardDeepNeuralNetworkSolver
    
    
    cfg = Config(
        d = 1, x0 = 100., strike = 100., r = 0.01, q = 0.03, sigma = 0.2, 
        time_to_maturity = 1., n_time_steps = 100, batch_size = 5_000, 
        payoff_function = euro_call_payoff, n_iterations=5_000, validation_interval=100,
        n_best_checkpoints=10, learning_rate = 0.1,
        random_seed=2026, display_log=True
    )

    ref_value = black_scholes_call(x0=cfg.x0, strike=cfg.strike, r=cfg.r, q=cfg.q, sigma=cfg.sigma, maturity=cfg.time_to_maturity)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(__file__).resolve().parents[1] / "results" / run_id

    bdnn_solver = BackwardDeepNeuralNetworkSolver(cfg)
    bdnn_result = bdnn_solver.solve(reference_price=ref_value)
    bdnn_result.save(output_dir / "backward.json")

    fdnn_solver = ForwardDeepNeuralNetworkSolver(cfg)
    fdnn_result = fdnn_solver.solve(reference_price=ref_value)
    fdnn_result.save(output_dir / "forward.json")

    print(f"reference: {ref_value:.4f}")
    for label, result in [("backward", bdnn_result), ("forward", fdnn_result)]:
        relative_error = result.relative_error
        error_text = "undefined" if relative_error is None else f"{relative_error:.2%}"
        print(f"{label} DNN value: {result.price:.4f}, rel.error: {error_text}, "
              f"elapsed: {result.elapsed_seconds:.2f}s")
    print(f"price difference: {abs(bdnn_result.price - fdnn_result.price):.4f}")
    print(f"Results saved to {output_dir}")
