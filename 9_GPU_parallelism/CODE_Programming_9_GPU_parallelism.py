"""
Homework: GPU parallelism.

Compare two datasets a and b (N measurements each) with three metrics:
    E_mean = mean(|a - b|)                      (mean absolute difference)
    E_max  = max(|a - b|)                       (maximum absolute difference)
    E_rel  = sqrt(sum((a-b)^2)) / sqrt(sum(a^2))  (relative Euclidean difference)

CPU version -> NumPy.   GPU version -> CuPy (same syntax, runs on the GPU).

What this script does (one function per homework part):
    verification_experiment()          Part 2: do NumPy and CuPy give the same numbers?
    benchmark_experiment()             Part 2: CPU vs GPU (compute-only) vs GPU (end-to-end),
                                       float32 and float64, increasing N
    intermediate_arrays_experiment()   Part 3: explicit intermediate arrays vs combined expressions

Everything is saved in the folder "results/" (CSV tables, including the verification
results, and PNG plots).
"""

import csv
import os
import time

import cupy as cp
import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw to files only (no window), so it also works on Colab / servers
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Settings (can be changed here if you want other sizes / types)
# ------------------------------------------------------------

# Dataset sizes. 10**8 float64 = 800 MB per array on the GPU: if memory runs out,
# remove it here AND lower VERIFICATION_N below.
SIZES = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8]

DTYPES = [np.float32, np.float64]

# The data type used for Part 3 (from the homework statement "choose one data type").
INTERMEDIATE_DTYPE = np.float32

# Size used to check that NumPy and CuPy agree.
VERIFICATION_N = 10**8

# Folder (next to this script) where CSV files and PNG plots are saved.
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ------------------------------------------------------------
# Benchmarking helper (the one from the class example, unchanged)
# ------------------------------------------------------------

def benchmark(function, *args, gpu=False, repeats=7):
    """Return the median execution time in seconds."""

    # Warm-up: the first call includes one-time costs (kernel compilation,
    # memory allocation, ...). We run it once and do not time it.
    function(*args)

    if gpu:
        cp.cuda.Stream.null.synchronize()

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)

        # GPU calls are asynchronous: Python returns before the GPU has finished.
        # Without this synchronize() we would only measure the time to *launch* the work.
        if gpu:
            cp.cuda.Stream.null.synchronize()

        times.append(time.perf_counter() - start)

    # Median instead of mean: robust against a few unusually slow runs.
    return np.median(times)


# ------------------------------------------------------------
# Helpers: input data, printing, CSV, system information
# ------------------------------------------------------------

def make_data(N, dtype):
    """Create the two input arrays ONCE on the CPU with a fixed seed (reproducible).
    The GPU gets a copy of these same arrays, so CPU and GPU use identical data."""
    rng = np.random.default_rng(42)
    a = rng.random(N, dtype=dtype)
    b = rng.random(N, dtype=dtype)
    return a, b


def print_header(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def save_csv(rows, filename):
    """Save a list of dictionaries (all with the same keys) as a CSV file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def system_info():
    print_header("SYSTEM INFORMATION")
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    # CuPy returns the name as bytes (b'...'): convert it to normal text.
    if isinstance(name, bytes):
        name = name.decode()
    print("GPU:         ", name)
    print("CuPy version:", cp.__version__)
    print("NumPy version:", np.__version__)


# ------------------------------------------------------------
# 1. The three metrics: NumPy (CPU) and CuPy (GPU)
# ------------------------------------------------------------
# Two kinds of operations appear below:
#   ELEMENT-WISE: one output per input element, every element is independent
#                 (a - b, abs, **2). Perfect for the GPU: one thread per element.
#   REDUCTION:    many values are combined into ONE number (mean, sum, max).
#                 Elements are NOT independent, so the GPU threads must cooperate
#                 (partial results per block that are then combined).
# All three metrics end with a reduction. E_rel has TWO reductions (the two sums).
# The NumPy and CuPy functions are identical except for np -> cp.

def mean_abs_diff_numpy(a, b):
    return np.mean(np.abs(a - b))          # a-b, abs: element-wise | mean: reduction


def mean_abs_diff_cupy(a, b):
    return cp.mean(cp.abs(a - b))


def max_abs_diff_numpy(a, b):
    return np.max(np.abs(a - b))           # a-b, abs: element-wise | max: reduction


def max_abs_diff_cupy(a, b):
    return cp.max(cp.abs(a - b))


def rel_diff_numpy(a, b):
    # (a-b)**2 and a**2: element-wise | the two sums: reductions | sqrt and / act on 2 scalars
    return np.sqrt(np.sum((a - b) ** 2)) / np.sqrt(np.sum(a ** 2))


def rel_diff_cupy(a, b):
    return cp.sqrt(cp.sum((a - b) ** 2)) / cp.sqrt(cp.sum(a ** 2))


# Name -> (CPU function, GPU function). Lets us loop over the three metrics.
METRICS = {
    "E_mean": (mean_abs_diff_numpy, mean_abs_diff_cupy),
    "E_max": (max_abs_diff_numpy, max_abs_diff_cupy),
    "E_rel": (rel_diff_numpy, rel_diff_cupy),
}


def end_to_end(cupy_function, a_cpu, b_cpu):
    """Complete GPU workflow: CPU -> GPU transfer, computation, GPU -> CPU transfer."""
    a_gpu = cp.asarray(a_cpu)               # transfer input a to the GPU
    b_gpu = cp.asarray(b_cpu)               # transfer input b to the GPU
    result_gpu = cupy_function(a_gpu, b_gpu)  # computation on the GPU
    return float(cp.asnumpy(result_gpu))    # transfer the resulting metric (1 number) back


# ------------------------------------------------------------
# 2a. Verification: NumPy and CuPy must give equivalent results
# ------------------------------------------------------------

def verification_experiment():

    print_header("VERIFICATION: NumPy vs CuPy")

    rows = []  # one row per (data type, metric), saved to a CSV at the end

    for dtype in DTYPES:

        a_cpu, b_cpu = make_data(VERIFICATION_N, dtype)
        a_gpu = cp.asarray(a_cpu)
        b_gpu = cp.asarray(b_cpu)

        # NumPy and CuPy add numbers in a different order (NumPy: pairwise summation,
        # GPU: parallel tree reduction). Floating point addition is not associative,
        # so the results can differ slightly: we compare with a tolerance, not with ==.
        # float32 has ~7 digits, float64 ~16 digits, so the tolerance depends on the type.
        rtol = 1e-4 if dtype == np.float32 else 1e-10

        print(f"\n{np.dtype(dtype).name}, N = {VERIFICATION_N:,}")

        for name, (f_cpu, f_gpu) in METRICS.items():
            value_cpu = float(f_cpu(a_cpu, b_cpu))
            value_gpu = float(cp.asnumpy(f_gpu(a_gpu, b_gpu)))
            rel_error = abs(value_cpu - value_gpu) / abs(value_cpu)

            print(f"  {name:6s} | NumPy = {value_cpu:.10f} | CuPy = {value_gpu:.10f} "
                  f"| relative difference = {rel_error:.2e}")

            rows.append({
                "dtype": np.dtype(dtype).name,
                "N": VERIFICATION_N,
                "metric": name,
                "numpy_value": value_cpu,    # full precision (Python float repr)
                "cupy_value": value_gpu,
                "relative_difference": rel_error,
                "rtol": rtol,
                "passed": rel_error <= rtol,
            })

    # Save the CSV BEFORE checking, so the file exists even if a comparison fails.
    save_csv(rows, "verification.csv")

    # Stop with an error if any result is not equal within the tolerance.
    failed = [r for r in rows if not r["passed"]]
    if failed:
        raise AssertionError(f"NumPy and CuPy disagree: {failed}")

    print("\nOK: NumPy and CuPy results are equivalent.")


# ------------------------------------------------------------
# 2b. Benchmark: CPU vs GPU (compute-only) vs GPU (end-to-end)
# ------------------------------------------------------------

def benchmark_experiment():

    print_header("BENCHMARK: CPU vs GPU, increasing dataset size")
    print("CPU      = NumPy")
    print("GPU      = CuPy, input arrays already on the GPU (computation only)")
    print("GPU e2e  = CuPy, includes transfer of a,b to the GPU and the result back")
    print("S_comp   = T_CPU / T_GPU          S_e2e = T_CPU / T_GPU_e2e")

    pool = cp.get_default_memory_pool()
    rows = []

    for dtype in DTYPES:

        print(f"\n--- {np.dtype(dtype).name} ---")

        for N in SIZES:

            # Input data created ONCE on the CPU (not included in any timing) ...
            a_cpu, b_cpu = make_data(N, dtype)
            # ... and copied to the GPU BEFORE timing, so the computation-only
            # measurement does not include the transfer.
            a_gpu = cp.asarray(a_cpu)
            b_gpu = cp.asarray(b_cpu)

            for name, (f_cpu, f_gpu) in METRICS.items():

                t_cpu = benchmark(f_cpu, a_cpu, b_cpu)
                t_gpu = benchmark(f_gpu, a_gpu, b_gpu, gpu=True)
                t_e2e = benchmark(end_to_end, f_gpu, a_cpu, b_cpu, gpu=True)

                print(
                    f"N = {N:>11,} | {name:6s} | "
                    f"CPU = {t_cpu * 1e3:10.4f} ms | "
                    f"GPU = {t_gpu * 1e3:9.4f} ms | "
                    f"GPU e2e = {t_e2e * 1e3:10.4f} ms | "
                    f"S_comp = {t_cpu / t_gpu:7.2f}x | "
                    f"S_e2e = {t_cpu / t_e2e:6.2f}x"
                )

                rows.append({
                    "dtype": np.dtype(dtype).name,
                    "N": N,
                    "metric": name,
                    "cpu_ms": t_cpu * 1e3,
                    "gpu_ms": t_gpu * 1e3,
                    "gpu_e2e_ms": t_e2e * 1e3,
                    "speedup_compute": t_cpu / t_gpu,
                    "speedup_e2e": t_cpu / t_e2e,
                })

            # Free the GPU memory kept by CuPy's pool before the next (bigger) size.
            del a_gpu, b_gpu
            pool.free_all_blocks()

    save_csv(rows, "benchmark_metrics.csv")
    plot_benchmark(rows)


# ------------------------------------------------------------
# 3. Intermediate arrays: explicit arrays vs combined expressions
# ------------------------------------------------------------
# EXPLICIT: every step is stored in a named array (an "intermediate array").
#           Each array is a real allocation in GPU memory.
# COMBINED: the operations are written inside one expression (the CuPy functions
#           of part 1). NOTE: CuPy still creates temporary arrays behind the scenes
#           (without fusion every operation launches its own kernel), they just
#           have no name. So for ONE metric both versions do the same work and
#           we expect about the same time.
# The real difference appears when the same intermediate result is needed by
# several metrics: the explicit version computes a-b ONCE and reuses it, while
# the three combined one-liners compute a-b three times (and abs twice).
# Moral: combining operations does not automatically make things faster.

def mean_abs_diff_explicit(a, b):
    diff = a - b
    abs_diff = cp.abs(diff)
    return cp.mean(abs_diff)


def max_abs_diff_explicit(a, b):
    diff = a - b
    abs_diff = cp.abs(diff)
    return cp.max(abs_diff)


def rel_diff_explicit(a, b):
    diff = a - b
    diff_sq = diff ** 2
    a_sq = a ** 2
    return cp.sqrt(cp.sum(diff_sq)) / cp.sqrt(cp.sum(a_sq))


def all_metrics_explicit(a, b):
    # diff and abs_diff are computed ONCE and shared by the three metrics.
    diff = a - b
    abs_diff = cp.abs(diff)
    diff_sq = diff ** 2
    a_sq = a ** 2
    e_mean = cp.mean(abs_diff)
    e_max = cp.max(abs_diff)
    e_rel = cp.sqrt(cp.sum(diff_sq)) / cp.sqrt(cp.sum(a_sq))
    return e_mean, e_max, e_rel


def all_metrics_combined(a, b):
    # Each one-liner recomputes a - b by itself (3 times in total).
    return mean_abs_diff_cupy(a, b), max_abs_diff_cupy(a, b), rel_diff_cupy(a, b)


# Name -> (explicit version, combined version)
INTERMEDIATE_PAIRS = {
    "E_mean": (mean_abs_diff_explicit, mean_abs_diff_cupy),
    "E_max": (max_abs_diff_explicit, max_abs_diff_cupy),
    "E_rel": (rel_diff_explicit, rel_diff_cupy),
    "all three metrics": (all_metrics_explicit, all_metrics_combined),
}


def intermediate_arrays_experiment():

    print_header("INTERMEDIATE ARRAYS: explicit vs combined (CuPy, "
                 f"{np.dtype(INTERMEDIATE_DTYPE).name})")
    print("ratio = T_combined / T_explicit  (ratio > 1: explicit is faster)")

    pool = cp.get_default_memory_pool()
    rows = []

    for N in SIZES:

        a_cpu, b_cpu = make_data(N, INTERMEDIATE_DTYPE)
        a_gpu = cp.asarray(a_cpu)
        b_gpu = cp.asarray(b_cpu)

        for name, (f_explicit, f_combined) in INTERMEDIATE_PAIRS.items():

            t_explicit = benchmark(f_explicit, a_gpu, b_gpu, gpu=True)
            t_combined = benchmark(f_combined, a_gpu, b_gpu, gpu=True)

            print(
                f"N = {N:>11,} | {name:17s} | "
                f"explicit = {t_explicit * 1e3:9.4f} ms | "
                f"combined = {t_combined * 1e3:9.4f} ms | "
                f"ratio = {t_combined / t_explicit:5.2f}"
            )

            rows.append({
                "N": N,
                "variant": name,
                "explicit_ms": t_explicit * 1e3,
                "combined_ms": t_combined * 1e3,
                "ratio_combined_over_explicit": t_combined / t_explicit,
            })

        del a_gpu, b_gpu
        pool.free_all_blocks()

    save_csv(rows, "intermediate_arrays.csv")
    plot_intermediate(rows)


# ------------------------------------------------------------
# Plots (kept simple; colours are a colour-blind-safe set)
# ------------------------------------------------------------

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT = "#191919"
GRID = "#e3e3e3"


def style_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT)


def save_figure(fig, filename):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def select(rows, **conditions):
    """Rows whose fields match all the given conditions (e.g. dtype='float32')."""
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def plot_benchmark(rows):
    metric_names = list(METRICS.keys())

    # One figure per data type: execution time vs N (log-log), one panel per metric.
    for dtype in DTYPES:
        dname = np.dtype(dtype).name
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")

        for ax, metric in zip(axes, metric_names):
            r = select(rows, dtype=dname, metric=metric)
            n = [x["N"] for x in r]
            ax.loglog(n, [x["cpu_ms"] for x in r], "o-", color=BLUE, lw=2, ms=6, label="CPU (NumPy)")
            ax.loglog(n, [x["gpu_ms"] for x in r], "s-", color=ORANGE, lw=2, ms=6, label="GPU compute only")
            ax.loglog(n, [x["gpu_e2e_ms"] for x in r], "^-", color=AQUA, lw=2, ms=6, label="GPU end-to-end")
            style_axis(ax, f"{metric} ({dname})", "N (elements)", "time (ms)")

        axes[0].legend(frameon=False)
        save_figure(fig, f"times_{dname}.png")

    # One figure: speedup vs N. Colour = which GPU measurement, line style = data type.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, metric in zip(axes, metric_names):
        for dtype, style in [(np.float32, "-"), (np.float64, "--")]:
            dname = np.dtype(dtype).name
            r = select(rows, dtype=dname, metric=metric)
            n = [x["N"] for x in r]
            ax.semilogx(n, [x["speedup_compute"] for x in r], "o" + style, color=ORANGE, lw=2, ms=6,
                        label=f"compute only, {dname}")
            ax.semilogx(n, [x["speedup_e2e"] for x in r], "^" + style, color=AQUA, lw=2, ms=6,
                        label=f"end-to-end, {dname}")
        ax.axhline(1.0, color=TEXT, linestyle=":", lw=1)  # S = 1: GPU and CPU equally fast
        ax.set_yscale("log")
        style_axis(ax, f"Speedup {metric}", "N (elements)", "S = T_CPU / T_GPU")

    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, "speedup.png")


def plot_intermediate(rows):
    fig, ax = plt.subplots(figsize=(7, 4.5))

    colors = [BLUE, ORANGE, AQUA, YELLOW]
    markers = ["o", "s", "^", "D"]

    for (variant, color, marker) in zip(INTERMEDIATE_PAIRS.keys(), colors, markers):
        r = select(rows, variant=variant)
        ax.semilogx([x["N"] for x in r], [x["ratio_combined_over_explicit"] for x in r],
                    marker + "-", color=color, lw=2, ms=6, label=variant)

    ax.axhline(1.0, color=TEXT, linestyle=":", lw=1)  # ratio 1: both versions equally fast
    style_axis(ax, "Combined vs explicit intermediate arrays (CuPy)",
               "N (elements)", "T_combined / T_explicit")
    ax.legend(frameon=False)
    save_figure(fig, "intermediate_arrays.png")


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == "__main__":

    system_info()
    verification_experiment()        # always check correctness BEFORE benchmarking
    benchmark_experiment()
    intermediate_arrays_experiment()
