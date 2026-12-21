# CODE – Scientific Programming
*Out-of-Core Linear Regression with Dask*

> Draft in progress: only the CPU, Python and NumPy versions in Setup are still `TBD`. Delete this note when done.

## Objective

We recover the 80 weights of the model `y = X @ w_true + noise`. The matrix `X` has 2,500,000 × 80 values in `float64` (1.6 GB), but the whole Python process must stay under 350 MiB of RAM. With `dask.array` we generate and process `X` in blocks of rows, so the full matrix is never in memory.

## Setup

All timings come from a single run of each configuration on one laptop: TBD (CPU, cores), 64 GB of RAM, Windows, Python TBD, NumPy TBD and Dask 2026.11.0. Every configuration runs in its own Python process, and time and peak RAM come from the supplied `mem_guard.py`, which we did not change.

```bash
pip install -r requirements.txt
python lab_starter.py     # default: 25,000 rows per chunk, 2 workers
python experiments.py     # all configurations, saved in results.csv
```

## Method

1. **BLAS threads.** We set the BLAS libraries to 1 thread before importing NumPy, so that only Dask decides how many threads run.
2. **Lazy data.** `X` and `noise` use the same row chunks. A chunk of 25,000 rows takes 15.3 MiB, which gives 100 chunks.
3. **Normal equations.** `G = X.T @ X` (80 × 80) and `c = X.T @ y` (80 values) are sums of small results, one per chunk. We compute them with a single `dask.compute(G, c)`, so each chunk of `X` is generated once and used for both.
4. **Solution.** NumPy solves the small system `G w = c`.
5. **MSE.** We compute the mean of `(X @ w_hat - y)²` lazily and keep only the final number. This is a second pass over the data and it is included in the measured time.

### Differences between the template and the lecture

The lecture uses 10,000,000 × 20 values and noise 0.05. We follow the supplied template, which uses 2,500,000 × 80 values and noise 0.25. This changes two things:

- **Accuracy.** We use the template's check, relative L2 error < 1e-3. The expected MSE is 0.25² = 0.0625, not 0.0025.
- **Chunk rows.** Our rows are 4 times wider, so we divided the lecture's row counts (1,000, 100,000 and 2,500,000) by 4. The chunks keep the same size in MB and the same number of chunks.

## Results

| Rows per chunk | Chunk size (MiB) | Chunks | Workers | Time (s) | Peak RAM (MiB) | Relative L2 error | MSE | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 250 | 0.15 | 10,000 | 1 | 29.51 | 405.9 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 2 | 27.61 | 413.1 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 8 | 27.97 | 407.3 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 25,000 | 15.26 | 100 | 1 | 5.66 | 69.4 | 1.472e-04 | 0.062557 | PASS |
| **25,000** | **15.26** | **100** | **2** | **3.34** | **85.8** | **1.472e-04** | **0.062557** | **PASS** |
| 25,000 | 15.26 | 100 | 8 | 1.24 | 182.4 | 1.472e-04 | 0.062557 | PASS |
| 625,000 | 381.47 | 4 | 1 | 5.43 | 1594.2 | 1.228e-04 | 0.062486 | FAIL (memory) |
| 625,000 | 381.47 | 4 | 2 | 3.38 | 1585.3 | 1.228e-04 | 0.062486 | FAIL (memory) |
| 625,000 | 381.47 | 4 | 8 | 1.91 | 1616.3 | 1.228e-04 | 0.062486 | FAIL (memory) |

**Failed runs:** the three runs with 250 rows gave accurate weights, but used about 406 to 413 MiB. The three runs with 625,000 rows were accurate too, but used about 1,585 to 1,616 MiB. All six are above the 350 MiB limit.

**NumPy baseline:** we also ran `python lab_starter.py --run-naive`, which builds the whole matrix `X` in memory. It took 2.78 s, reached a peak of **1,612.5 MiB** (FAIL) and had a relative L2 error of 1.708e-04. This is 18.8 times more RAM than the default Dask run (85.8 MiB), and the same order as the 625,000-row runs. The time is similar to the Dask default (2.83 s with `lab_starter.py`), although the Dask time also includes the MSE pass and the NumPy baseline does not compute the MSE.

## Discussion

### Accuracy

All nine runs pass the accuracy check, with a relative L2 error between 1.2e-4 and 1.5e-4 (limit 1e-3), and the MSE is close to 0.0625. The error changes a little with the chunk size (1.410e-4, 1.472e-4 and 1.228e-4) because Dask generates different random numbers for each chunk layout. It does not change with the number of workers.

### Small chunks (250 rows)

With 250 rows per chunk, the runs were 5.2×, 8.3× and 22.6× slower than with 25,000 rows for 1, 2 and 8 workers. They also used 406 to 413 MiB, above the limit, while the lecture's table shows 145 MB for this case. Adding workers hardly helped: 29.51 s with 1 worker and 27.97 s with 8.

The lecture explains that every task costs about 0.5 ms of scheduling and that a graph with 10,000 chunks uses a lot of RAM by itself. This is our explanation for the slowdown and the extra memory, but we did not measure the size of the graph. It also fits that the peak RAM is almost the same for 1, 2 and 8 workers, so the chunks being processed are not the main cost.

### Workers

With 25,000 rows, going from 1 to 8 workers made the run 4.6× faster (5.66 s to 1.24 s), while the peak RAM grew from 69.4 to 182.4 MiB, because more chunks are in memory at the same time. Going from 1 to 2 workers gave 1.7× and cost 16 MiB more.

### Large chunks (625,000 rows)

One chunk is 381 MiB, which is already larger than the limit, and the runs confirmed that they fail: the peak was 1,594 MiB with 1 worker, 1,585 MiB with 2 and 1,616 MiB with 8, about 4 times the size of one chunk. The peak does not grow with the number of workers here. We did not investigate why. The runs are fast (1.91 s with 8 workers) but unusable under the memory limit.

### Memory formula

The lecture gives Peak RAM ≈ M_python + W × k × S_chunk. For 25,000 rows and 2 workers this is 130 + 2 × 3 × 15.3 ≈ 222 MiB. We measured 85.8 MiB. The formula is only an estimate: our process started at 48.0 MiB instead of the 130 MiB it assumes. It also says nothing about the graph overhead of small chunks, or about the 625,000-row case, where the measured peak was far above `W × 3 × S_chunk`.

### Limitations

Each configuration was run once, so the times are approximate. For example, `python lab_starter.py` took 2.83 s for the default configuration, against 3.34 s in `experiments.py`, with nearly the same peak RAM (85.9 and 85.8 MiB) and the same accuracy.

## Conclusions

With 25,000 rows per chunk and 2 workers, Dask solves the 1.6 GB problem with a peak of 85.8 MiB and a relative L2 error of 1.47e-4, so both requirements are met. Our results agree with the lecture:

1. **Chunk size matters in both directions.** With 250 rows the runs were 5 to 23 times slower and used more than 350 MiB; with 625,000 rows they used about 1,600 MiB.
2. **More workers means less time but more RAM.** With 25,000 rows, 8 workers were 4.6× faster than 1 worker and used 182.4 MiB instead of 69.4 MiB.
3. **One `dask.compute(G, c)` generates `X` only once**, and the 1.6 GB problem is solved under 350 MiB. Eager NumPy needed 1,612.5 MiB for the same result, about 19 times more, with a similar run time.
