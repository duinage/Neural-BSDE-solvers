# Experiment regression baseline

experiment_baseline.json was captured before the experiment refactor, using
branch commit c66015d and the staged frozen_model_evaluation.py (blob prefix
a29efdc). It records the original stability, efficiency and frozen smoke
summaries, all frozen evaluation records, and four fixed short-budget requests.

The short-budget requests use the original smoke configuration, three DNN
updates, 128 pricing paths (zero for forward scalar extraction), replicate zero
and a 60-second cap. Calibration is excluded from this test because it depends
on measured speed. Each DNN also receives 128 diagnostic paths.

Captured with CPU Torch 2.15.0, one thread and deterministic algorithms enabled.
Timing fields are omitted. Tests allow a small floating-point tolerance.
