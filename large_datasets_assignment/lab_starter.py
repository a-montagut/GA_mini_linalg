"""
lab_starter.py
--------------
1-Hour Master's Laboratory Challenge: Out-of-Core Linear Regression with Dask
==============================================================================

Problem Specification
---------------------
We want to recover an unknown parameter vector `w_true` in R^80 from a synthetic
linear regression model:

    y = X @ w_true + noise

where:
  - `X` has shape `(2_500_000, 80)` in `float64` -> **1.60 GB** raw matrix size!
  - `noise ~ N(0, 0.25^2)` has shape `(2_500_000,)` -> **20.0 MB**.
  - Normal Equations:
        G = X.T @ X      (shape: 80 x 80 -> only 51.2 KB!)
        c = X.T @ y      (shape: 80      -> only 640 bytes!)
        Solve G @ w_hat = c

Your Engineering Constraints
----------------------------
1. **Peak RAM Budget**: Total process-tree Peak RSS (measured every 10 ms by
   `PeakMemoryMonitor`) MUST stay strictly `<= 350.0 MB`.
2. **Numerical Accuracy**: Relative L2 error `||w_hat - w_true||_2 / ||w_true||_2`
   MUST be `< 1.0e-3`.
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

# ==============================================================================
# TODO 1: Prevent nested BLAS/OpenMP thread oversubscription BEFORE importing
#         numpy! Set OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS,
#         VECLIB_MAXIMUM_THREADS, and NUMEXPR_NUM_THREADS to "1".
# ==============================================================================
# YOUR CODE HERE (TODO 1):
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
N_SAMPLES: int = 2_500_000
N_FEATURES: int = 80
NOISE_STD: float = 0.25
SEED_X: int = 2026
SEED_NOISE: int = 2027
MEM_LIMIT_MB: float = 350.0


def make_ground_truth_weights(n_features: int = N_FEATURES) -> np.ndarray:
    """Deterministic ground-truth weight vector w_true in R^P (tiny: 640 bytes)."""
    rng = np.random.default_rng(12345)
    return rng.uniform(-2.0, 2.0, size=(n_features,)).astype(np.float64)


def solve_naive_numpy(w_true: np.ndarray) -> np.ndarray:
    """
    Baseline eager NumPy solver.
    Allocates the entire 1.60 GB matrix X in RAM at once -> FAILS the 350 MB cap!
    """
    rng_x = np.random.RandomState(SEED_X)
    rng_n = np.random.RandomState(SEED_NOISE)

    X = rng_x.standard_normal(size=(N_SAMPLES, N_FEATURES))  # 1,600 MB right here!
    noise = NOISE_STD * rng_n.standard_normal(size=(N_SAMPLES,))
    y = X @ w_true + noise

    G = X.T @ X
    c = X.T @ y
    return np.linalg.solve(G, c)


def solve_out_of_core_dask(
    w_true: np.ndarray, row_chunk: int = 25_000, num_workers: int = 2
) -> np.ndarray:
    """
    Complete TODO 2 through TODO 5 so the entire 1.60 GB regression runs under
    350 MB Peak RSS!
    """
    # ==========================================================================
    # TODO 2: Choose a safe `ROW_CHUNK` (number of rows per block) and `NUM_WORKERS`.
    #
    # Hint:
    #   - One chunk of X with shape `(ROW_CHUNK, 80)` in float64 occupies:
    #         ROW_CHUNK * 80 * 8 bytes.
    #   - Try calculating how many MB a chunk of 50,000 or 100,000 rows takes,
    #     and remember that `NUM_WORKERS` threads will process chunks concurrently!
    #   - Create lazy `X` of shape `(N_SAMPLES, N_FEATURES)` with
    #     `chunks=(ROW_CHUNK, N_FEATURES)` using `da.random.RandomState(SEED_X)`.
    #   - Create lazy `noise` of shape `(N_SAMPLES,)` with `chunks=(ROW_CHUNK,)`
    #     using `NOISE_STD * da.random.RandomState(SEED_NOISE).standard_normal(...)`.
    # ==========================================================================
    ROW_CHUNK = row_chunk
    NUM_WORKERS = num_workers

    # YOUR CODE HERE (TODO 2 - create lazy X and lazy noise):
    X = da.random.RandomState(SEED_X).standard_normal(
        size=(N_SAMPLES, N_FEATURES), chunks=(ROW_CHUNK, N_FEATURES)
    )
    noise = NOISE_STD * da.random.RandomState(SEED_NOISE).standard_normal(
        size=(N_SAMPLES,), chunks=(ROW_CHUNK,)
    )

    # ==========================================================================
    # TODO 3: Build the lazy target vector `y = X @ w_true + noise`.
    #         Verify mentally: what is `y.shape` and `y.chunks`?
    # ==========================================================================
    # YOUR CODE HERE (TODO 3):
    y = X @ w_true + noise

    # ==========================================================================
    # TODO 4: Build the lazy Normal Equations quantities:
    #             G_lazy = X.T @ X     (shape: 80 x 80)
    #             c_lazy = X.T @ y     (shape: 80,)
    # ==========================================================================
    # YOUR CODE HERE (TODO 4):
    G_lazy = X.T @ X
    c_lazy = X.T @ y

    # ==========================================================================
    # TODO 5: Configure Dask to use the threaded scheduler with `NUM_WORKERS`
    #         (`with dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):`),
    #         evaluate `G` and `c` IN A SINGLE PASS using `dask.compute(...)`,
    #         and solve `G @ w_hat = c` in NumPy (`np.linalg.solve`).
    # ==========================================================================
    # YOUR CODE HERE (TODO 5):
    with dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):
        G, c = dask.compute(G_lazy, c_lazy)
        w_hat = np.linalg.solve(G, c)

        # Second pass over the data: only the final scalar is kept in RAM
        residual = X @ w_hat - y
        mse = (residual ** 2).mean().compute()

    print(f"MSE: {mse:.6f} (expected: about {NOISE_STD ** 2:.4f})")

    if w_hat is None:
        raise NotImplementedError(
            "Complete TODO 1 through TODO 5 in `solve_out_of_core_dask()`!"
        )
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

    rel_err = float(np.linalg.norm(w_hat - w_true) / np.linalg.norm(w_true))
    acc_passed = rel_err < 1.0e-3

    print("-" * 76)
    print(monitor.summary())
    print(
        f"[{'PASS' if acc_passed else 'FAIL'}] Relative L2 weight error: "
        f"{rel_err:.6e} (threshold: < 1.0e-3)"
    )
    print("-" * 76)

    if monitor.passed and acc_passed:
        print("CONGRATULATIONS! Both memory budget and numerical accuracy checks PASSED!")
    else:
        print("Challenge not yet passed — inspect the diagnostics above and tune your solution.")


if __name__ == "__main__":
    main()
