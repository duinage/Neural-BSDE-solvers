if __name__ == "__main__":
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

    bdnn_solver = BackwardDeepNeuralNetworkSolver(cfg)
    bdnn_result = bdnn_solver.solve()

    fdnn_solver = ForwardDeepNeuralNetworkSolver(cfg)
    fdnn_result = fdnn_solver.solve()

    ref_value = black_scholes_call(x0=cfg.x0, strike=cfg.strike, r=cfg.r, q=cfg.q, sigma=cfg.sigma, maturity=cfg.time_to_maturity)
    print(f"reference: {ref_value:.4f}")
    print(f"backward DNN value: {bdnn_result:.4f}, rel.error: {abs(bdnn_result - ref_value) / abs(ref_value):.2%}")
    print(f"forward DNN value: {fdnn_result:.4f}, rel.error: {abs(fdnn_result - ref_value) / abs(ref_value):.2%}")
    print(f"{abs(bdnn_result - fdnn_result)=:.4f}")