"""
lab_starter.py
--------------
1-Hour Master's Laboratory Challenge: Out-of-Core Linear Regression with Dask
==============================================================================

Problem Specification
---------------------
We want to recover an unknown parameter vector `w_true` in R^20 from a synthetic
linear regression model:

    y = X @ w_true + noise

where:
  - `X` has shape `(10_000_000, 20)` in `float64` -> **1.60 GB** raw matrix size!
  - `noise ~ N(0, 0.05^2)` has shape `(10_000_000,)` -> **80.0 MB**.
  - Normal Equations:
        G = X.T @ X      (shape: 20 x 20 -> only 3.2 KB!)
        c = X.T @ y      (shape: 20      -> only 160 bytes!)
        Solve G @ w_hat = c

Your Engineering Constraints
----------------------------
1. **Peak RAM Budget**: Total process-tree Peak RSS (measured every 10 ms by
   `PeakMemoryMonitor`) MUST stay strictly `<= 350.0 MB`.
2. **Numerical Accuracy**: Largest absolute weight error `max(|w_hat - w_true|)`
   MUST be `< 1.0e-4`.
3. **Single-Pass Efficiency**: Evaluate `G` and `c` together in a single pass
   over `X` using `dask.compute(...)`.

How to Run
----------
- Test your Dask implementation:
      python lab_starter.py
- (Optional) Watch naive NumPy blow past the 350 MB memory cap:
      python lab_starter.py --run-naive
"""

import os

# One BLAS/OpenMP thread each, set BEFORE importing numpy, so only Dask runs in parallel
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


import argparse
import numpy as np
import dask
import dask.array as da

from mem_guard import PeakMemoryMonitor

# Fixed challenge problem constants (DO NOT MODIFY)
N_SAMPLES: int = 10_000_000
N_FEATURES: int = 20
NOISE_STD: float = 0.05
SEED_X: int = 42
SEED_NOISE: int = 99
MEM_LIMIT_MB: float = 350.0


def make_ground_truth_weights(n_features: int = N_FEATURES) -> np.ndarray:
    """Ground-truth weight vector w_true in R^P, as in the lecture (tiny: 160 bytes)."""
    return np.linspace(-2.0, 2.0, n_features)


def solve_naive_numpy(w_true: np.ndarray) -> np.ndarray:
    """
    Baseline eager NumPy solver.
    Allocates the entire 1.60 GB matrix X in RAM at once -> FAILS the 350 MB cap!
    """
    rng_x = np.random.default_rng(SEED_X)
    rng_n = np.random.default_rng(SEED_NOISE)

    X = rng_x.standard_normal(size=(N_SAMPLES, N_FEATURES))  # 1,600 MB right here!
    noise = NOISE_STD * rng_n.standard_normal(size=(N_SAMPLES,))
    y = X @ w_true + noise

    G = X.T @ X
    c = X.T @ y
    return np.linalg.solve(G, c)


def solve_out_of_core_dask(
    w_true: np.ndarray, row_chunk: int = 100_000, num_workers: int = 2
) -> np.ndarray:
    """
    Solve the 1.60 GB regression out of core, under 350 MB Peak RSS.
    """
    # 100,000 rows x 20 columns x 8 bytes is about 15 MiB per chunk
    ROW_CHUNK = row_chunk
    NUM_WORKERS = num_workers

    # Lazy X and noise, with the same row chunks
    X = da.random.default_rng(SEED_X).standard_normal(
        size=(N_SAMPLES, N_FEATURES), chunks=(ROW_CHUNK, N_FEATURES)
    )
    noise = NOISE_STD * da.random.default_rng(SEED_NOISE).standard_normal(
        size=(N_SAMPLES,), chunks=(ROW_CHUNK,)
    )

    # Lazy target vector
    y = X @ w_true + noise

    # Lazy normal equations
    G_lazy = X.T @ X
    c_lazy = X.T @ y

    # G and c are computed together, in one pass over the data
    with dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):
        G, c = dask.compute(G_lazy, c_lazy)
        w_hat = np.linalg.solve(G, c)

        # Second pass over the data: only the final scalar is kept in RAM
        residual = X @ w_hat - y
        mse = (residual ** 2).mean().compute()

    print(f"MSE: {mse:.6f} (expected: about {NOISE_STD ** 2:.4f})")
    return w_hat


def main() -> None:
    parser = argparse.ArgumentParser(description="1-Hour Dask Memory-Bounded Regression Lab")
    parser.add_argument(
        "--run-naive",
        action="store_true",
        help="Run the eager 1.6 GB NumPy baseline to observe it exceed the 350 MB cap.",
    )
    parser.add_argument(
        "--limit-mb",
        type=float,
        default=MEM_LIMIT_MB,
        help=f"Peak RSS limit in MiB (default: {MEM_LIMIT_MB:.1f} MB).",
    )
    args = parser.parse_args()

    w_true = make_ground_truth_weights()
    raw_x_mb = (N_SAMPLES * N_FEATURES * 8) / (1024.0 * 1024.0)

    print("=" * 76)
    print("OUT-OF-CORE LINEAR REGRESSION CHALLENGE")
    print(f"Dataset shape : ({N_SAMPLES:,} x {N_FEATURES}) float64 -> {raw_x_mb:,.1f} MiB (1.60 GB)")
    print(f"Memory budget : Peak RSS <= {args.limit_mb:.1f} MiB")
    print("=" * 76)

    solver_fn = solve_naive_numpy if args.run_naive else solve_out_of_core_dask
    mode_label = "NAIVE EAGER NUMPY" if args.run_naive else "OUT-OF-CORE DASK"
    print(f"Running solver mode: {mode_label} ...")

    with PeakMemoryMonitor(limit_mb=args.limit_mb, poll_interval_s=0.01) as monitor:
        w_hat = solver_fn(w_true)

    max_err = float(np.max(np.abs(w_hat - w_true)))
    acc_passed = max_err < 1.0e-4

    print("-" * 76)
    print(monitor.summary())
    print(
        f"[{'PASS' if acc_passed else 'FAIL'}] Max absolute weight error: "
        f"{max_err:.6e} (threshold: < 1.0e-4)"
    )
    print("-" * 76)

    if monitor.passed and acc_passed:
        print("CONGRATULATIONS! Both memory budget and numerical accuracy checks PASSED!")
    else:
        print("Challenge not yet passed — inspect the diagnostics above and tune your solution.")


if __name__ == "__main__":
    main()