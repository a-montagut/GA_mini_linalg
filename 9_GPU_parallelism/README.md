# 9 – GPU parallelism

NumPy (CPU) and CuPy (GPU) implementations of three metrics that compare two datasets `a` and `b`,
plus the benchmarks used to study how problem size, data transfers, data type and intermediate arrays
affect GPU performance.

| Metric | Formula |
|---|---|
| `E_mean` | `mean(abs(a - b))` |
| `E_max`  | `max(abs(a - b))` |
| `E_rel`  | `sqrt(sum((a - b)**2)) / sqrt(sum(a**2))` |

## Files

- `CODE_Programming_9_GPU_parallelism.py` – everything (implementations, benchmarks, plots).
- `requirements.txt` – Python dependencies.
- `results/` – created when the script runs: CSV tables and PNG plots.

## Requirements

- An NVIDIA GPU (locally, or Google Colab with *Runtime → Change runtime type → GPU*).
- Python packages (NumPy, Matplotlib, CuPy), listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` uses `cupy-cuda12x` (CUDA 12.x). For CUDA 13.x, edit the file and use the `cupy-cuda13x` line instead.

## How to run

```bash
python CODE_Programming_9_GPU_parallelism.py
```

On Colab: upload the `.py` file, run `!python CODE_Programming_9_GPU_parallelism.py`, then download the `results/` folder.

The script runs, in this order:

| Step | Function | Homework part |
|---|---|---|
| System info | `system_info()` | (GPU name and library versions for the report) |
| Correctness check | `verification_experiment()` | Part 2: NumPy and CuPy give equivalent results |
| CPU vs GPU benchmark | `benchmark_experiment()` | Part 2: CPU, GPU computation-only, GPU end-to-end; float32 and float64 |
| Intermediate arrays | `intermediate_arrays_experiment()` | Part 3: explicit intermediate arrays vs combined expressions |

Settings (dataset sizes, data types, ...) are constants at the top of the script. With the largest size
(N = 10⁸ in float64, 800 MB per array) the script needs roughly 5 GB of GPU memory and 4 GB of RAM.
If the GPU runs out of memory, change **both** constants:

- remove `10**8` from `SIZES`, and
- set `VERIFICATION_N = 10**7` (the verification runs first, so it would fail before the benchmark starts).

## Measurement method

- Inputs are generated **once** on the CPU with `np.random.default_rng(42)` and copied to the GPU, so CPU and GPU use identical data and precision.
- `benchmark()` does: one warm-up call (not timed) → `n` timed repetitions → GPU synchronisation before stopping the timer
  (GPU calls are asynchronous) → **median** of 7 repetitions.
- **CPU**: NumPy function on CPU arrays.
- **GPU (computation only)**: CuPy function on arrays already on the GPU. No input generation, no transfers.
- **GPU (end-to-end)**: copy `a` and `b` to the GPU, compute, copy the resulting number back to the CPU.
- Speedup: `S = T_CPU / T_GPU`, reported for both GPU measurements.
- Part 3 uses CuPy with `float32` only. "Explicit" stores each step in a named array; "combined" writes the whole metric as one expression.
  The "all three metrics" case computes `a - b` once (explicit) versus three times (three combined one-liners).

## Outputs (in `results/`)

| File | Content |
|---|---|
| `verification.csv` | NumPy and CuPy values, relative difference and pass/fail for each metric and dtype |
| `benchmark_metrics.csv` | CPU, GPU, GPU end-to-end times (ms) and both speedups, per dtype, N and metric |
| `times_float32.png`, `times_float64.png` | Time vs N (log-log), one panel per metric |
| `speedup.png` | Speedup vs N (compute-only and end-to-end, float32 and float64); dotted line = speedup 1 |
| `intermediate_arrays.csv` | Explicit vs combined times (ms) and their ratio |
| `intermediate_arrays.png` | `T_combined / T_explicit` vs N; dotted line = both equal |
