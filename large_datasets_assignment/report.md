# Homework 10: Large Datasets Assignment
*Out-of-Core Linear Regression with Dask*

## Objective

We recover the weights of the model `y = X @ w_true + noise`. The matrix `X` takes 1.6 GB in `float64`, but the whole Python process must stay under 350 MiB of RAM. With `dask.array` we generate and process `X` in blocks of rows, so the full matrix is never in memory.

Considering that the lecture slides and the supplied code template define the problem for the assignment differently, we decided to report both versions.

| | Slides version | Template version |
|---|---|---|
| Size of `X` | 10,000,000 × 20 | 2,500,000 × 80 |
| Noise standard deviation | 0.05 | 0.25 |
| Random generator | `default_rng` (seeds 42, 99) | `RandomState` (seeds 2026, 2027) |
| True weights | `np.linspace(-2, 2, 20)` | 80 random values in [-2, 2] |
| Accuracy check | max absolute error < 1e-4 | relative L2 error < 1e-3 |
| Rows per chunk | 1,000 / 100,000 / 2,500,000 | 250 / 25,000 / 625,000 |

The template rows are 4 times wider, so we divided the row counts by 4. Both versions therefore have the same chunk sizes in MiB and the same numbers of chunks.

## Setup

Both versions were measured on the same computer: 16 GB of RAM (about 4 to 5 GB free), an Intel processor with 4 cores (8 threads), Windows, Python 3.14.7, NumPy 2.5.4 and Dask 2026.11.0. Each configuration was run once, in its own Python process. Time and peak RAM come from the supplied `mem_guard.py`, which we did not change.

The submitted code is set to the slides version:

```bash
pip install -r requirements.txt
python lab_starter.py              # default: 100,000 rows per chunk, 2 workers
python experiments.py              # all configurations, saved in results.csv
python lab_starter.py --run-naive  # NumPy baseline
```

The template results are saved in `results_template.csv`. In that run, `experiments.py` skipped 625,000 rows with 8 workers because free RAM was 20 MB below its safety estimate, so we ran that configuration on its own with `python experiments.py 625000 8`.

## Method

1. **BLAS threads.** We set the BLAS libraries to 1 thread before importing NumPy, so that only Dask decides how many threads run.
2. **Lazy data.** `X` and `noise` use the same row chunks. The middle chunk size takes 15.3 MiB, which gives 100 chunks.
3. **Normal equations.** `G = X.T @ X` and `c = X.T @ y` are sums of small results, one per chunk. We compute them with a single `dask.compute(G, c)`, so each chunk of `X` is generated once and used for both.
4. **Solution.** NumPy solves the small system `G w = c`.
5. **MSE.** We compute the mean of `(X @ w_hat - y)²` lazily and keep only the final number. This is a second pass over the data and it is included in the measured time.

## Results

### Slides version

| Rows per chunk | Chunk size (MiB) | Chunks | Workers | Time (s) | Peak RAM (MiB) | Max weight error | MSE | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1,000 | 0.15 | 10,000 | 1 | 70.58 | 389.1 | 3.064e-05 | 0.002501 | FAIL (memory) |
| 1,000 | 0.15 | 10,000 | 2 | 66.54 | 391.0 | 3.064e-05 | 0.002501 | FAIL (memory) |
| 1,000 | 0.15 | 10,000 | 8 | 65.87 | 390.0 | 3.064e-05 | 0.002501 | FAIL (memory) |
| 100,000 | 15.26 | 100 | 1 | 7.47 | 94.1 | 4.327e-05 | 0.002498 | PASS |
| **100,000** | **15.26** | **100** | **2** | **5.17** | **108.9** | **4.327e-05** | **0.002498** | **PASS** |
| 100,000 | 15.26 | 100 | 8 | 3.57 | 212.6 | 4.327e-05 | 0.002498 | PASS |
| 2,500,000 | 381.47 | 4 | 1 | 6.89 | 1731.9 | 4.317e-05 | 0.002499 | FAIL (memory) |
| 2,500,000 | 381.47 | 4 | 2 | 4.84 | 1731.9 | 4.317e-05 | 0.002499 | FAIL (memory) |
| 2,500,000 | 381.47 | 4 | 8 | 3.33 | 1828.5 | 4.317e-05 | 0.002499 | FAIL (memory) |

**NumPy baseline:** 3.07 s, peak **1,813.0 MiB** (FAIL), maximum weight error 3.444e-05.

### Template version

| Rows per chunk | Chunk size (MiB) | Chunks | Workers | Time (s) | Peak RAM (MiB) | Relative L2 error | MSE | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 250 | 0.15 | 10,000 | 1 | 75.08 | 433.3 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 2 | 64.32 | 432.4 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 8 | 65.29 | 431.9 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 25,000 | 15.26 | 100 | 1 | 12.47 | 93.6 | 1.472e-04 | 0.062557 | PASS |
| **25,000** | **15.26** | **100** | **2** | **7.78** | **109.1** | **1.472e-04** | **0.062557** | **PASS** |
| 25,000 | 15.26 | 100 | 8 | 4.27 | 203.8 | 1.472e-04 | 0.062557 | PASS |
| 625,000 | 381.47 | 4 | 1 | 11.38 | 1627.8 | 1.228e-04 | 0.062486 | FAIL (memory) |
| 625,000 | 381.47 | 4 | 2 | 7.34 | 1627.8 | 1.228e-04 | 0.062486 | FAIL (memory) |
| 625,000 | 381.47 | 4 | 8 | 3.72 | 1627.7 | 1.228e-04 | 0.062486 | FAIL (memory) |

**NumPy baseline:** 5.53 s, peak **1,636.4 MiB** (FAIL), relative L2 error 1.708e-04.

## Discussion

### General comments

Every configuration has the same pass/fail result in both versions. The smallest and largest chunks exceed the memory limit, and the middle size passes with 1, 2 and 8 workers. All runs pass their accuracy check. The two error columns measure different things, so their values cannot be compared. The MSE is close to the noise variance in each case (0.0025 and 0.0625).

An earlier run of the template version on a laptop with 64 GB of RAM gave the same errors, MSE values and pass/fail results, with different times and peak RAM.

However, there were some differences between the two versions: With the middle chunk size, peak RAM is nearly the same (94 to 213 MiB against 94 to 204 MiB), but the template version took longer: 7.78 s against 5.17 s with 2 workers. It was also slower with the largest chunks. Its smallest chunks used more RAM (432 to 433 MiB against 389 to 391 MiB), while its largest used less (about 1,628 MiB against 1,732 to 1,829 MiB). The versions differ in data shape, noise and random generator at once, and we did not test which of these causes each difference.

### Small chunks

The smallest chunks were 9.4× to 18.5× slower than the middle size in the slides version, and 6.0× to 15.3× slower in the template version. Adding workers hardly helped.

The cause is the size of the task graph. We measured it for the slides version: for `G` and `c`, Dask builds 96,671 tasks with 1,000-row chunks, against 971 with 100,000-row chunks. The lecture estimates about 0.5 ms of scheduling per task, which is about 48 s for the larger graph. We did not count the tasks for the template version, which has the same number of chunks.

The lecture's table shows 145 MB and a pass for this case, which we could not reproduce. In a separate test with the slides version (one run each, 2 workers), the peak depended on the Dask version: 324 MiB with 2024.8.0, 502 MiB with 2025.1.0 and 397 MiB with 2026.11.0. The lecture does not state which version it used.

### Workers

With the middle chunk size, going from 1 to 8 workers made the run 2.1× faster in the slides version (7.47 s to 3.57 s) and 2.9× faster in the template version (12.47 s to 4.27 s). Peak RAM grew from 94.1 to 212.6 MiB and from 93.6 to 203.8 MiB, because more chunks are in memory at the same time.

### Large chunks

One chunk is 381 MiB, which is already larger than the limit. The peak was more than 4 times the size of one chunk in both versions. These runs can be fast (3.33 s and 3.72 s with 8 workers) but are unusable under the memory limit.

### Memory formula

The lecture gives Peak RAM ≈ M_python + W × k × S_chunk, with M_python = 130 MiB and k = 3. With the middle chunk size and 2 workers this is about 222 MiB, and we measured 108.9 MiB (slides) and 109.1 MiB (template). The formula is only an estimate: our processes started at about 72 MiB instead of 130 MiB, and it does not include the graph overhead of small chunks. For the largest chunks it gives about 1,274 MiB with 1 worker (we measured 1,732 and 1,628) and 2,419 MiB with 2 workers (we measured 1,732 and 1,628), so it was too low in one case and too high in the other.

### Limitations

Each configuration was run once, so the times are approximate. For the default configuration, `python lab_starter.py` and `experiments.py` gave 4.04 s and 5.17 s in the slides version, and 6.22 s and 7.78 s in the template version. The two versions were also run at different moments, with whatever else the computer was doing.

## Conclusions

In both versions, Dask solves the 1.6 GB problem with a peak of about 109 MiB using the middle chunk size and 2 workers. The results found agree with the main trends expected from the lecture slides, although the smallest chunks failed the memory limit (as opposed to the lecture example, in which they passed):

1. **Chunk size matters in both directions.** Very small chunks were much slower and used more than 350 MiB; very large chunks used more than 1,600 MiB.
2. **More workers means less time but more RAM.** With the middle chunk size, 8 workers were 2.1× and 2.9× faster than 1 worker and used about twice the RAM.
3. **One `dask.compute(G, c)` generates `X` once for both `G` and `c`** (the MSE needs a second pass). Eager NumPy needed 1,813.0 MiB (slides) and 1,636.4 MiB (template), about 17 and 15 times more than Dask.
