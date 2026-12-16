# Large Datasets: Out-of-Core Linear Regression with Dask

## Objective

We recover 80 unknown weights from the model `y = X @ w_true + noise`. The matrix `X` has shape 2,500,000 × 80 in `float64` (1.6 GB), but the whole Python process must stay below 350 MiB of RAM. We use `dask.array` to generate and process `X` in blocks of rows, so the full matrix is never in memory.

## Setup

All measurements come from one laptop: Intel Core i5-1235U (10 cores, 12 logical processors), 7.6 GB of RAM, Windows 11, Python 3.11.9, NumPy 2.4.6 and Dask 2026.11.0. Each configuration was run once, in its own Python process. Time and peak RAM (RSS) come from the supplied `mem_guard.py`, which we did not change.

```bash
pip install -r requirements.txt
python lab_starter.py     # default: 25,000 rows per chunk, 2 workers
python experiments.py     # all configurations, saved in results.csv
```

We used Claude as an AI assistant for parts of the code, the experiment script and the report draft.

## Method

1. **BLAS threads:** we set BLAS to 1 thread before importing NumPy, so only Dask controls the parallelism.
2. **Lazy data:** `X` and `noise` use the same row chunks. One chunk of 25,000 rows takes 15.3 MiB, which gives 100 chunks.
3. **Normal equations:** `G = X.T @ X` (80 × 80) and `c = X.T @ y` (80 values) are sums of small results from each chunk. We compute them together with one `dask.compute(G, c)`, which allows Dask to reuse the tasks they share, such as generating the chunks of `X`.
4. **Solution:** NumPy solves the small system `G w = c`.
5. **MSE:** we compute the mean of `(X @ w_hat - y)²` lazily and keep only the final number. This is a second pass over the data and is included in the measured time.

### Differences between the template and the lecture

The lecture uses 10,000,000 × 20 values and noise 0.05. We follow the supplied template: 2,500,000 × 80 values and noise 0.25. This changes two things:

- **Accuracy:** we use the template's check, relative L2 error < 1e-3. The expected MSE is 0.25² = 0.0625, not 0.0025.
- **Chunk rows:** our rows are 4 times wider, so we divided the lecture's row counts (1,000, 100,000 and 2,500,000) by 4. This keeps the same chunk sizes in MB and the same number of chunks.

## Results

| Rows per chunk | Chunk size (MiB) | Chunks | Workers | Time (s) | Peak RAM (MiB) | Relative L2 error | MSE | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 250 | 0.15 | 10,000 | 1 | 134.37 | 402.7 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 2 | 55.37 | 403.3 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 250 | 0.15 | 10,000 | 8 | 49.51 | 404.8 | 1.410e-04 | 0.062417 | FAIL (memory) |
| 25,000 | 15.26 | 100 | 1 | 10.24 | 69.3 | 1.472e-04 | 0.062557 | PASS |
| **25,000** | **15.26** | **100** | **2** | **5.46** | **85.0** | **1.472e-04** | **0.062557** | **PASS** |
| 25,000 | 15.26 | 100 | 8 | 2.40 | 179.5 | 1.472e-04 | 0.062557 | PASS |
| 625,000 | 381.47 | 4 | 1 | — | — | — | — | Skipped |
| 625,000 | 381.47 | 4 | 2 | — | — | — | — | Skipped |
| 625,000 | 381.47 | 4 | 8 | — | — | — | — | Skipped |

**Failed runs:** the three runs with 250 rows gave accurate weights, but their peak RAM was about 403 to 405 MiB, above the 350 MiB limit.

**Skipped runs:** we did not run the 625,000-row configurations because only 1,252 MiB of RAM was free. Using the lecture's formula plus a 250 MiB safety margin, they needed about 1,524, 2,669 and 4,958 MiB for 1, 2 and 8 workers. We expect them to fail the limit, because one chunk alone (381 MiB) is larger than 350 MiB, but we did not measure this. We also did not run the NumPy baseline, because the assignment asks for at least 4 GB of free RAM.

## Discussion

**Accuracy.** All completed runs pass the accuracy check, and the MSE is close to 0.0625. The results change slightly with the chunk size because Dask generates different random numbers for each chunk layout. The number of workers does not change them.

**Small chunks.** With 250 rows per chunk, the runs were about 10 to 21 times slower than with 25,000 rows and the same number of workers. They also used more than 350 MiB, while the lecture's table shows 145 MB for this case. A likely explanation is the overhead of the task graph. In a separate check, the graph for `G` and `c` had 136,675 tasks and took about 110 MiB, compared with 1,373 tasks for 25,000 rows. Peak RAM was also almost the same for 1, 2 and 8 workers, which suggests that the chunks being processed are not the main cost. However, the graph we measured does not account for the full peak, so other causes may also contribute.

**Workers.** With 25,000 rows, going from 1 to 8 workers was 4.3 times faster, but peak RAM grew from 69.3 to 179.5 MiB because more chunks are in memory at the same time.

**Memory formula.** For 25,000 rows and 2 workers, the lecture's formula gives 130 + 2 × 3 × 15.3 ≈ 222 MiB. We measured 85.0 MiB. The formula is only an approximate estimate. Our peak was lower, partly because our process started at about 48 MiB instead of 130 MiB.

**Limitations.** Each configuration was run once, so the times are approximate. For example, a separate run of the default configuration took 10.39 s instead of 5.46 s, with nearly the same peak RAM and the same accuracy.

## Conclusion

With 25,000 rows per chunk and 2 workers, Dask solves the 1.6 GB problem with a peak of 85.0 MiB and a relative L2 error of 1.47e-4, so both requirements are met. Chunk size matters in both directions: very small chunks were slow and exceeded the memory limit, while a single very large chunk is already bigger than the limit. More workers reduce the time but use more RAM.
