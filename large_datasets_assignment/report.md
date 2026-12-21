# CODE – Scientific Programming
*Out-of-Core Linear Regression with Dask*

> Draft in progress: every `TBD` is a measurement still to be filled in after running `python experiments.py` on the 64 GB laptop. Delete this note when done.

## Objective

We recover the 80 weights of the model `y = X @ w_true + noise`. The matrix `X` has 2,500,000 × 80 values in `float64` (1.6 GB), but the whole Python process must stay under 350 MiB of RAM. With `dask.array` we generate and process `X` in blocks of rows, so the full matrix is never in memory.

## Setup

All timings come from a single run of each configuration on one laptop: TBD (CPU, cores), 64 GB of RAM, Windows 11, Python TBD, NumPy TBD and Dask 2026.11.0. Every configuration runs in its own Python process, and time and peak RAM come from the supplied `mem_guard.py`, which we did not change.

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
| 250 | 0.15 | 10,000 | 1 | TBD | TBD | TBD | TBD | TBD |
| 250 | 0.15 | 10,000 | 2 | TBD | TBD | TBD | TBD | TBD |
| 250 | 0.15 | 10,000 | 8 | TBD | TBD | TBD | TBD | TBD |
| 25,000 | 15.26 | 100 | 1 | TBD | TBD | TBD | TBD | TBD |
| **25,000** | **15.26** | **100** | **2** | **2.83** | **85.9** | **1.472e-04** | **0.062557** | **PASS** |
| 25,000 | 15.26 | 100 | 8 | TBD | TBD | TBD | TBD | TBD |
| 625,000 | 381.47 | 4 | 1 | TBD | TBD | TBD | TBD | TBD |
| 625,000 | 381.47 | 4 | 2 | TBD | TBD | TBD | TBD | TBD |
| 625,000 | 381.47 | 4 | 8 | TBD | TBD | TBD | TBD | TBD |

The bold row comes from `python lab_starter.py` (baseline 48.0 MiB at the start of the run). We did not run the eager NumPy baseline, because the assignment asks for at least 4 GB of free RAM for it. *(Change this line if you do run it.)*

## Discussion

### Accuracy

TBD. Check that all passing runs have a relative L2 error below 1e-3 and an MSE close to 0.0625. Dask generates different random numbers for each chunk layout, so the error changes slightly with the chunk size, but not with the number of workers.

### Small chunks (250 rows)

TBD. Compare the time with the 25,000-row runs for the same number of workers, and say whether the peak RAM went over 350 MiB. The lecture's table shows 145 MB for this case and about 5× slower.

The lecture explains that every task costs about 0.5 ms of scheduling and that a graph with 10,000 chunks uses a lot of RAM by itself. This is our explanation for the slowdown, but we did not measure the size of the graph.

### Workers

TBD. Compare 1, 2 and 8 workers with 25,000 rows: how much faster, and how much more peak RAM, because more chunks are in memory at the same time.

### Large chunks (625,000 rows)

TBD. One chunk is 381 MiB, which is already larger than the 350 MiB limit, so we expect these runs to fail. Say what was measured.

### Memory formula

The lecture gives Peak RAM ≈ M_python + W × k × S_chunk. For 25,000 rows and 2 workers this is 130 + 2 × 3 × 15.3 ≈ 222 MiB. We measured 85.9 MiB. The formula is only an estimate: our process started at 48.0 MiB instead of the 130 MiB it assumes.

### Limitations

Each configuration was run once, so the times are approximate. TBD: mention if a repeated run of the default configuration gave a different time.

## Conclusions

TBD, after the results. Suggested structure, following the lecture:

1. **Chunk size matters in both directions.** Too small is slow (DAG overhead); too large does not fit in RAM.
2. **More workers means less time but more RAM**, because each worker holds its own chunks.
3. **One `dask.compute(G, c)` generates `X` only once**, and the 1.6 GB problem is solved under 350 MiB.
