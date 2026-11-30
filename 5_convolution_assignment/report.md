# CODE – Scientific Programming
*Parallel 2D Image Convolution & Synchronization*

## Setup

All timings in this report come from a single run on one laptop: Intel Core i7-8650U (4 physical cores, 8 logical), Windows 11, Python 3.14.7, NumPy 2.5.4 and Numba 0.68.1. We checked with `sys._is_gil_enabled()` that this Python build has the GIL enabled.

The threads and processes use 4 workers. Numba uses its default thread count, which is the number of logical cores (8 on this machine).

We time with `time.perf_counter()`. Speedup is S = T₁ / T_P and parallel efficiency is E = S / P.

## Benchmark Summary

All rows use the 600 × 800 image unless stated otherwise. Speedup is relative to the sequential Python run (5.104 s).

| Milestone | Method | Workers | Time (s) | Speedup vs. sequential |
|---|---|---:|---:|---:|
| M1 | Sequential Python | 1 | 5.104 | 1.00× |
| M1 | Row chunks, run one after another | 4 chunks | — | Passed |
| M2 | Python threads | 1 | 5.137 | 0.99× |
| M2 | Python threads | 4 | 5.077 | 1.01× |
| M3A | Processes + SharedMemory | 1 | 5.869 | 0.87× |
| M3A | Processes + SharedMemory | 4 | 2.828 | 1.80× |
| M3B | Numba `prange` + energy sum | default (8) | 0.00127 | 4,013× |
| M3B | Numba `prange` + energy sum, 1600 × 2400 | default (8) | 0.01229 | — |

Strong scaling: same problem size, going from 1 to 4 workers, each method compared with its own 1-worker run.

| Method | T₁ (s) | T₄ (s) | S(4) | E(4) |
|---|---:|---:|---:|---:|
| Python threads | 5.137 | 5.077 | 1.01× | 25% |
| Processes + SharedMemory | 5.869 | 2.828 | 2.08× | 52% |

Every parallel version produced the same output as the sequential one (checked with `np.allclose`).

## Milestone 1: Sequential Baseline and Row Chunking

Our sequential convolution took **5.104 s**. 
The row-chunked calculation matched the sequential output, 
and the `np.allclose` verification passed.

## Milestone 2: Python Threads and the GIL

With 4 threads the convolution took **5.077 s**, against **5.137 s** with one thread: a speedup of 1.01×, which is the same as no speedup at all. The lecture measured 0.93× for the same experiment on array addition.

The reason is CPython's **Global Interpreter Lock (GIL)**: only one thread can run Python bytecode at a time. The threads are concurrent (they take turns) but not parallel (they never run at the same instant).

No lock is needed for the output array: each thread writes to a different range of rows, and the input image is only read.

## Milestone 3A: Multiprocessing and Shared Memory

Each process has its own Python interpreter and its own GIL, so 4 processes can run on 4 cores at the same time. Processes do not share memory by default, and passing the image through `args` would copy it into every worker. To avoid this, we place the input and output arrays in **SharedMemory** once. Each worker attaches by name and wraps the buffer in a NumPy view, without copying. As in Milestone 2, each worker writes only its own rows, so no lock is needed.

With 4 processes the run took **2.828 s**: 1.80× faster than sequential, and 2.08× faster than the 1-process version (52% efficiency).

The speedup is far from 4× because of overhead. The 1-process run did exactly the same work as the sequential run but took 0.77 s longer. We measured that importing NumPy and Numba alone takes 0.57 s on this machine. On Windows, every child process starts a fresh interpreter and re-imports our script (which is why the `if __name__ == "__main__":` guard is required), so every worker pays this cost before it starts computing. With 4 processes starting at once, they also compete for the CPU while starting up.

The lecture writes this as T_P ≈ T_serial + T_parallel / P + T_overhead. Fitting Amdahl's law to our measured S(4) = 2.08 gives a parallel fraction f ≈ 0.69, and so a maximum speedup of 1 / (1 − f) ≈ 3.2×. In other words, the startup overhead behaves like a serial part of the program. With only about 5 s of work, it is a large fraction; a bigger image would make it relatively smaller.

The work itself does scale once the GIL is out of the way. Each output pixel needs 25 multiplications and 25 additions (50 operations), compared with 1 for the lecture's array addition, which did not scale. This higher arithmetic intensity means the cores spend their time computing rather than waiting for memory.

## Milestone 3B: Numba and `prange`

We used Numba’s `@njit(parallel=True)` and `prange` to parallelize the convolution’s row loop and the image-energy calculation, which sums the squared output values. We kept the warm-up calls outside the timed sections to exclude Numba’s first-call compilation time.

On the 600 × 800 image, Numba took **0.00127 s**, about **4,000× faster** than the sequential baseline. On the 1600 × 2400 image, it took **0.01229 s**. The energy values were **16613.47** for the small image and **30201.40** for the large image.

## Bonus: 256-Bin Brightness Histogram

Each pixel goes into bin b = int(value × 255). Unlike convolution, the location a worker writes to depends on the pixel's value, so different workers update the same bins.

| Version | Workers | Time (s) | Result |
|---|---:|---:|---|
| Sequential | 1 | 0.291 | Reference |
| Shared histogram, no lock | 4 | — | 478,996 of 480,000 pixels counted (1,004 updates lost) |
| Shared histogram, `Lock` | 4 | 8.433 | Correct |
| Private histogram per worker | 4 | 1.195 | Correct |

**No lock (race condition).** `hist[b] += 1` is a read, an addition and a write. If two processes read the same bin before either writes it back, one increment is lost. The number of lost updates changes every run (1,004 here; 957 and 1,059 in earlier runs), because it depends on how the operating system schedules the processes.

**With a lock (critical section).** `with lock:` lets only one process increment at a time, which works like `#pragma omp critical`. The result is correct, but the lock is taken 480,000 times and the processes spend most of their time waiting for each other (contention). It was 29× slower than sequential.

**Private histograms (reduction).** Each worker counts into its own `local_hist` with no sharing, then copies its 256 counts into its own row of a shared (4, 256) array, and the main process adds the rows. This is a hand-written reduction: private copies, combined once at the end. It was 7.05× faster than the locked version and exactly correct.

Even so, it is still slower than sequential (0.24×). Each worker only has about 0.07 s of counting to do, while starting a process costs about 0.57 s. Parallelism only pays off when the work is much larger than the overhead.

## Conclusions

Our results confirm the three rules from the lecture:

1. **Threads do not speed up Python loops**, because of the GIL (1.01× with 4 threads).
2. **Parallelism only pays off when the work outweighs the overhead.** Processes gave 2.08× on about 5 s of work, but the private histogram was slower than sequential on 0.29 s of work.
3. **Numba `prange` gives real shared-memory parallelism**, and by far the fastest result: about 4,000× faster than sequential Python.

For synchronization, the fastest correct approach was to avoid shared writes altogether (private copies combined at the end) rather than protect them with a lock.
