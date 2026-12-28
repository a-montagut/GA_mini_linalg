# Homework 9: GPU parallelism

## 1. Introduction

In this homework the objective is to compare two datasets `a` and `b`, each with N measurements of the same quantity, using three error metrics. We
implemented them twice, with NumPy on the CPU and with CuPy on the GPU, and then timed both versions to see when the GPU is worth using. The
three metrics are:

| Metric                        | Formula                      | Operations involved                                                                                 |
| ----------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------- |
| Mean absolute difference      | E_mean = (1/N) Σ \|aᵢ − bᵢ\| | `a - b` and `abs` element by element, then a `mean`                                                 |
| Maximum absolute difference   | E_max = maxᵢ \|aᵢ − bᵢ\|     | `a - b` and `abs` element by element, then a `max`                                                  |
| Relative Euclidean difference | E_rel = √Σ(aᵢ − bᵢ)² / √Σaᵢ² | `a - b`, `**2` and `a**2` element by element, then two `sum`, then `sqrt` and a division on scalars |

The goal is to visualize how the run time and the speedup change with the dataset size, with the data type (float32 or float64), and with whether the
data transfers between CPU and GPU are counted. At the end we also check what happens when intermediate arrays are stored explicitly instead of writing everything as one expression.

## 2. Methodology

### 2.1 Implementation

The NumPy and CuPy functions are the same line of code with `np` replaced by `cp`. For example:

```python
def mean_abs_diff_numpy(a, b): return np.mean(np.abs(a - b))
def mean_abs_diff_cupy(a, b):  return cp.mean(cp.abs(a - b))
```

Everything is in `CODE_Programming_9_GPU_parallelism.py`, and the `README.md` explains how to run it.

### 2.2 Input data

To make the comparison fair, the arrays are created once on the CPU with a fixed seed and the GPU receives a copy, so therefore both implementations work with the same numbers and precision:

```python
rng = np.random.default_rng(42)
a = rng.random(N, dtype=dtype)   # np.float32 or np.float64
b = rng.random(N, dtype=dtype)
```

Regarding data size, seven sizes were used: N = 10², 10³, ..., 10⁸, and creating the data is not considered part of a measurement.

### 2.3 Time measurements

For the measurements, we used the benchmarking function from the class examples, which first calls the function once without timing it in order to disregard one-time costs such as compiling the kernel or allocating memory. Afterwards, it times 7 runs and returns the median, which we used instead of the mean because it is less affected by an outlier slow run. For the GPU it also calls `cp.cuda.Stream.null.synchronize()` before stopping the clock, due to the asynchronous nature of the GPU calls: the Python call returns as soon as the work is queued. Therefore, without the synchronisation only the launch would be timed.

For every metric, size and data type three measurements were taken:

- **CPU:** the NumPy function on arrays in CPU memory.
- **GPU, compute only:** the CuPy function on arrays that were already copied to the GPU before the timer starts, so there are no transfers inside the measurement. This is an *operation-level* measurement, not a pure kernel time: the temporary arrays that CuPy creates for each step (such as the result of `a - b`) are also created and written inside the timer.
- **GPU, end-to-end:** copy `a` and `b` to the GPU, compute, and copy the resulting number back to the CPU, all inside the timer.

The speedup is S = T_CPU / T_GPU, and we compute it for both GPU measurements (S_comp and S_e2e).

All the figures and tables in this report come from the CSV files in `results/` (`verification.csv`, `benchmark_metrics.csv` and `intermediate_arrays.csv`).

## 3. Verification of the results

Before timing, `verification_experiment()` computes the three metrics with both libraries for N = 10⁸, in float32 and in float64, and compares the results. Given that NumPy and CuPy add the numbers in a different order (pairwise summation on the CPU, as opposed to a parallel tree on the GPU) and floating-point addition is not associative, the last digits can differ. Therefore, instead of demanding exact equality, the requirement is that the relative difference is below 10⁻⁴ for float32 and below 10⁻¹⁰ for float64, which are loose bounds compared with the precision of each type. The script stops with an error if any comparison fails.

The following table summarises the results, with the six comparisons passing.

| Type    | Metric | NumPy        | CuPy         | Relative difference |
| ------- | ------ | ------------:| ------------:| -------------------:|
| float32 | E_mean | 0.3333556354 | 0.3333556056 | 8.94e-08            |
| float32 | E_max  | 0.9999215603 | 0.9999215603 | 0                   |
| float32 | E_rel  | 0.7071560025 | 0.7071559429 | 8.43e-08            |
| float64 | E_mean | 0.3333323459 | 0.3333323459 | 1.67e-16            |
| float64 | E_max  | 0.9999243331 | 0.9999243331 | 0                   |
| float64 | E_rel  | 0.7071195229 | 0.7071195229 | 1.57e-16            |

The differences are of the order of 10⁻⁷ in float32 and 10⁻¹⁶ in float64, which is the rounding precision of each type, and thus the two implementations can be considered equivalent. E_max is identical in both libraries, which makes sense since a maximum does not add numbers, so the order of the operations cannot change its result.

## 4. CPU and GPU comparison

The plots below show the time against N for each metric (float32, float64) and the speedups.

![Execution time, float32](results/times_float32.png)

![Execution time, float64](results/times_float64.png)

![Speedup](results/speedup.png)

To give an idea of the raw numbers, the following tables contain the times for E_mean in milliseconds, and the other metrics are in the appendix:

| N   | float32 CPU | float32 GPU | float32 GPU e2e | float64 CPU | float64 GPU | float64 GPU e2e |
| ---:| -----------:| -----------:| ---------------:| -----------:| -----------:| ---------------:|
| 10² | 0.0035      | 0.0501      | 0.0976          | 0.0022      | 0.0378      | 0.0975          |
| 10³ | 0.0038      | 0.0389      | 0.0961          | 0.0028      | 0.0326      | 0.0967          |
| 10⁴ | 0.0057      | 0.0522      | 0.0982          | 0.0054      | 0.0491      | 0.1002          |
| 10⁵ | 0.0314      | 0.0501      | 0.1535          | 0.0497      | 0.0525      | 0.2140          |
| 10⁶ | 1.2286      | 0.1074      | 0.8035          | 2.1652      | 0.0478      | 1.4919          |
| 10⁷ | 11.0826     | 0.2742      | 7.2903          | 23.7496     | 0.6050      | 14.7317         |
| 10⁸ | 131.4538    | 3.0852      | 73.3734         | 269.3081    | 6.1599      | 145.3930        |

Speedup of the GPU computation alone (S_comp):

| N   | f32 E_mean | f32 E_max | f32 E_rel | f64 E_mean | f64 E_max | f64 E_rel |
| ---:| ----------:| ---------:| ---------:| ----------:| ---------:| ---------:|
| 10² | 0.07       | 0.06      | 0.04      | 0.06       | 0.05      | 0.04      |
| 10³ | 0.10       | 0.07      | 0.05      | 0.09       | 0.07      | 0.05      |
| 10⁴ | 0.11       | 0.09      | 0.08      | 0.11       | 0.12      | 0.12      |
| 10⁵ | 0.63       | 0.55      | 0.58      | 0.95       | 1.17      | 0.88      |
| 10⁶ | 11.44      | 29.69     | 20.71     | 45.30      | 39.16     | 39.78     |
| 10⁷ | 40.42      | 37.85     | 43.65     | 39.26      | 34.67     | 42.49     |
| 10⁸ | 42.61      | 35.31     | 45.65     | 43.72      | 35.59     | 44.96     |

Speedup of the complete GPU workflow with transfers (S_e2e):

| N   | f32 E_mean | f32 E_max | f32 E_rel | f64 E_mean | f64 E_max | f64 E_rel |
| ---:| ----------:| ---------:| ---------:| ----------:| ---------:| ---------:|
| 10² | 0.04       | 0.02      | 0.03      | 0.02       | 0.02      | 0.02      |
| 10³ | 0.04       | 0.02      | 0.03      | 0.03       | 0.02      | 0.03      |
| 10⁴ | 0.06       | 0.03      | 0.06      | 0.05       | 0.04      | 0.07      |
| 10⁵ | 0.20       | 0.12      | 0.25      | 0.23       | 0.18      | 0.33      |
| 10⁶ | 1.53       | 1.24      | 2.44      | 1.45       | 1.34      | 2.36      |
| 10⁷ | 1.52       | 1.40      | 2.36      | 1.61       | 1.44      | 2.51      |
| 10⁸ | 1.79       | 1.48      | 2.80      | 1.85       | 1.51      | 2.79      |

The interpretation of these results is that for small arrays (N up to 10⁴) the CPU is clearly faster: the GPU computation alone is 8 to 25 times slower, and the complete workflow 14 to 50 times slower.

Around N = 10⁵ the two are close if we only count the computation (S_comp between 0.55 and 1.17, and only float64 E_max is faster on the GPU), while the complete workflow is still 3 to 8 times slower than the CPU.

From N = 10⁶ the GPU computation is faster. At N ≥ 10⁷ its speedup is between 35 and 46 and stops growing. At N = 10⁶ the values go from 21 to 45, except for one point (float32 E_mean, 11) that we consider an outlier (discussed in the questions). Including the transfers, the GPU is faster than the CPU only from N = 10⁶, and only by a factor of 1.2 to 2.8. Float32 and float64 give almost the same speedups for N ≥ 10⁷, but the times themselves are about twice as long in float64: at N = 10⁸ the float64 time divided by the float32 time is between 1.98 and 2.05 for the CPU, the GPU and the end-to-end measurement.

## 5. Intermediate arrays

For this part we used CuPy with float32 and timed only the computation. Each metric was written in two ways. In the explicit version every step is saved in a named array (`diff = a - b`, `abs_diff = cp.abs(diff)`, `diff_sq = diff**2`, `a_sq = a**2`, and so on). In the combined version the whole metric is one expression, which is the CuPy function from Section 2. A fourth case was added that computes all three metrics together. There the explicit version calculates `a - b` and `abs` once and reuses them, while the combined version calls the three one-line functions, so `a - b` is computed three times and `abs` twice.

This is the ratio T_combined / T_explicit, so a value above 1 means the explicit version is faster:

| N   | E_mean | E_max | E_rel | all three metrics |
| ---:| ------:| -----:| -----:| -----------------:|
| 10² | 0.59   | 1.04  | 1.06  | 1.11              |
| 10³ | 1.43   | 1.00  | 1.03  | 1.46              |
| 10⁴ | 0.75   | 1.00  | 0.93  | 1.04              |
| 10⁵ | 0.80   | 0.94  | 1.11  | 1.14              |
| 10⁶ | 0.65   | 1.00  | 1.36  | 1.25              |
| 10⁷ | 0.90   | 1.01  | 0.91  | 1.43              |
| 10⁸ | 1.00   | 1.00  | 0.99  | 1.60              |

In the following table the times at N = 10⁸, in milliseconds, are shown:

|                   | explicit | combined |
| ----------------- | --------:| --------:|
| E_mean            | 3.097    | 3.089    |
| E_max             | 3.091    | 3.100    |
| E_rel             | 4.655    | 4.612    |
| all three metrics | 6.691    | 10.721   |

![Intermediate arrays](results/intermediate_arrays.png)

For a single metric there is little to no difference at large N. Writing the metric as one expression does not remove the intermediate arrays in plain CuPy, since each operation still launches its own kernel and writes its result to an unnamed temporary array. Therefore, both versions run the same kernels, and at N = 10⁸ the times are equal to within 1%. At N ≥ 10⁷ the ratios are between 0.90 and 1.01. For N ≤ 10⁶ they move between 0.59 and 1.43 without any clear trend. The whole computation takes only 0.03 to 0.1 ms there, and we believe this to be launch latency and noise, not a real difference.

The case with three metrics is different, and the ratio grows with N until the combined version is 1.60 times slower at N = 10⁸. We can explain this number by counting memory traffic. Let one unit be one array read or written (400 MB at N = 10⁸ in float32). The explicit version moves 13 units: 3 for `a - b`, 2 each for `abs`, `diff²` and `a²`, and 4 for the four reductions that read their input once. The combined version moves 21 units: 6 for E_mean, 6 for E_max and 9 for E_rel. The prediction is 21/13 = 1.62 and we measured 1.60. The explicit version is faster because it reuses `a - b` and `abs`, not due to its intermediate arrays as such.

However, our comparison only measured execution time, not memory use. In the explicit version, the four intermediate arrays have names, so they all stay in GPU memory at the same time: 1.6 GB at N = 10⁸. In a single expression, the temporary arrays have no name, so each one can be freed and its memory reused as soon as it is no longer needed, and at most about two of them (0.8 GB) exist at once. The explicit version therefore needs about 0.8 GB more GPU memory. On a GPU with little memory, this difference could matter more than speed. Furthermore, we also did not test `cp.fuse`, which combines several operations into one kernel, so no conclusions can be drawn about the effect of real kernel fusion.

## 6. Discussion

**1. How does the execution time change with the dataset size? Is the GPU faster for all sizes?**

On the CPU the time grows with N all the way, and from N = 10⁶ it is roughly proportional to N (E_mean in float32 goes from 3.5 µs at N = 10² to 1.2 ms at 10⁶, 11 ms at 10⁷ and 131 ms at 10⁸).
For the GPU case, it behaves differently. Up to about N = 10⁶ its computation time is almost flat (E_max in float32 takes 0.026 ms at N = 10² and 0.033 ms at 10⁶), and only after that does it grow in proportion to N (0.27 ms at 10⁷ and 3.06 ms at 10⁸). In the flat part the time is not spent on the arithmetic but on the fixed cost of launching kernels, and therefore it depends on how many kernels the metric needs, and not on N. This fits the results at a small N:
E_max needs about 3 kernels and takes about 0.026 ms, while E_rel needs about 8 and takes about 0.075 ms. We counted the kernels from the operations in the code and did not check this with a profiler.

In conclusion, the GPU is not faster for all sizes. With N ≤ 10⁴ the CPU is 8 to 25 times faster on the computation alone, the even point is around N = 10⁵ to 10⁶, and for N ≥ 10⁷ the GPU computation is 35 to 46 times faster. Using the GPU yields gains when the parallel work makes up for the kernel launch overhead.

**2. How does including data transfers affect the GPU performance? Why is it important to separate computation-only from end-to-end performance?**

Transfers account for most of the end-to-end time. For E_mean in float32 at N = 10⁸ the computation takes 3.09 ms but the whole workflow takes 73.37 ms, so about 70 ms (96%) is overhead. With E_rel it is 94%. In float64 there is twice as much data and the overhead is about 139 ms, in this case as well 94–96% of the total.
Almost all of this overhead is the copy of `a` and `b` to the GPU. After the warm-up call, CuPy takes the memory for the new arrays from its memory pool instead of asking the driver for it, so the allocation costs very little, and copying the single-number result back is negligible.
Dividing the copied data by the overhead gives about 11.4 GB/s, the same for both data types and the three metrics. This is the effective copy rate from ordinary (pageable) host memory, which is usually well below the peak speed of the CPU–GPU link, and it is about 70 times lower than the memory bandwidth of the GPU itself (around 780 GB/s). With small arrays the transfers still add a fixed cost of roughly 0.04 to 0.07 ms, so even there the end-to-end time is between 1.4 and 3.7 times the computation time.

The effect on the speedup is large. At big N the computation alone is 35 to 46 times faster than the CPU, but the complete workflow is only 1.4 to 2.8 times faster, and for N below 10⁶ it is slower than the CPU. This is due to each element being
used in very few operations, so there is little computation to pay for the copy. The two numbers answer different questions. The computation-only one says how good the GPU is at the kernel, and it is the number that matters if the data stay on the GPU for a longer chain of operations. The end-to-end one says what an application gains when it sends the data, computes one metric and brings the result back. If we only reported the first, it would look like a 40 times gain when a user of this workflow would get something between 1.5 and 3 times. This is similar to the example seen in class, where a 10 times faster computation gives only a 2 times faster application.

**3. Which of the three metrics involves a reduction? What is the difference between element-wise operations and reductions?**

All three metrics involve  reduction: E_mean ends with a `mean`, E_max with a `max`, and E_rel has two reductions, the sums of (a−b)² and of a². The other steps (`a - b`, `abs`, the squares) are element-wise, and the final `sqrt` and division in E_rel are performed on single numbers.

For the second part of the question, an element-wise operation gives one output for each input element and every output depends only on its own inputs. Therefore, every element can be handled by a different thread without any communication. On the other hand, a reduction turns N values into one, so the result depends on all of them and the threads have to "cooperate". Each thread produces a partial result, and these partial results are combined in several steps. This is harder to parallelise, and is the cause of the order of the additions differing from the CPU and the last digits potentially changing (Section 3). In our measurements the reductions were not a bottleneck at large N. If each reduction is counted as one more read of its input array, all three metrics reach the same effective memory bandwidth on the GPU (about 780 GB/s), so the reductions run at memory speed just like the element-wise steps. At small N it does cost something, since E_rel has two of them and so needs more kernel launches.

**4. What differences do you see between explicit intermediate arrays and combined expressions?**

For one metric we see none at large N: the ratio is between 0.90 and 1.01 for N ≥ 10⁷ and the times at N = 10⁸ agree within 1%, because CuPy creates the same temporary arrays and launches the same kernels in both cases. The only clear difference is when several metrics share intermediate results. Then the explicit version, which reuses `a - b` and `abs`, is up to 1.60 times faster at N = 10⁸ (and 1.1 to 1.4 times from N = 10⁵ to 10⁷), which matches the count of memory transfers (21/13 = 1.62).
The cost is more memory in use at the same time, which was not timed in this homework. Therefore, putting the operations in one expression is not an optimisation by itself, and what must be revised is the amount of work and memory traffic performed in total. A combined expression would only be useful if it removed kernels and temporary arrays, as real fusion with `cp.fuse` would, which we did not test in this project.

**5. Are there unexpected results or deviations from the expected behaviour? What could explain them?**

There are four noteworthy situations:
The first one is that the GPU speedup stops at 35-46 times instead of growing with N. The interpretation is that both devices are limited by memory bandwidth and not by arithmetic, since every element takes part in so few operations. If we count the array reads and writes of each implementation (6 for E_mean, 6 for E_max, 9 for E_rel, each of N elements) and divide by the measured time at N = 10⁸, we get an effective bandwidth of 778 to 785 GB/s on the GPU, the same for all metrics and both data types, and 17 to 22 GB/s on the CPU.
The ratio is approximately 40, which is close to the measured speedup. NumPy runs these element-wise operations and reductions on a single CPU core, so the CPU figure is the bandwidth that one core can use. A multithreaded CPU implementation would use more of the machine's memory bandwidth, and the speedup against it would be lower. It also explains why float64 takes twice as long as float32 on both devices (twice the bytes) and why the speedups barely change with the data type. These bandwidths are only estimates based on counting reads and writes, but the fact that they come out so similar for all cases adds confidence to the explanation.

Second, the end-to-end speedup at N = 10⁸ is the highest for E_rel (2.8) and the lowest for E_max (1.5). The transfers cost the same for the three metrics, but the CPU does not, with E_rel making more passes over the data (209 ms against 108 ms for E_max in float32), so the more expensive the metric is on the CPU, the better the GPU workflow looks.

Third, there is one outlier: float32 E_mean at N = 10⁶. Its GPU time is 0.107 ms, more than twice the value at N = 10⁵ (0.050 ms) and three times that of float32 E_max at the same size (0.033 ms), and its speedup of 11 is far below the 21 to 45 of the other
points at that size (it is the dip in the solid orange line of the first panel of the speedup plot). Our interpretation is that it is a noisy measurement and not a real effect, because the same function (the combined E_mean of Section 5) ran on the same data in the other experiment and took 0.037 ms. Smaller irregularities of the same kind appear for N ≤ 10⁶: for float32 E_mean the GPU takes 0.050 ms at N = 10² but 0.039 ms at 10³, and a bigger problem cannot really be faster. Given the short duration of these calls (a few tens of microseconds), launch latency and run-to-run noise dominate, and this is compounded by only taking 7 repetitions per point. The same noise would potentially explain why the ratios of the intermediate-arrays table move between 0.59 and 1.43 for a single metric at small N, without a visible trend.

Finally, at N = 10² the speedups (0.04 to 0.07 for the computation) compare overheads rather than computing speed: the 1.4 to 3.5 µs on the CPU are mostly the cost of calling NumPy from Python, and the GPU time is mostly kernel launches.

## 7. Conclusions

Using the GPU is worth it for large datasets, supported by the results our runs the CPU was 8 to 25 times faster on the computation for N ≤ 10⁴, the break-even was between N = 10⁵ and 10⁶, and for N ≥ 10⁷ the GPU computation was 35 to 46 times faster than NumPy, which uses a single CPU core for these operations.
Both processors are limited by memory bandwidth in these metrics, so the speedup of approximately 40 is roughly the ratio of their effective bandwidths (about 780 GB/s against about 18 GB/s), and float64 takes twice as long as float32 at large N.
The benefit is decided by the data transfers, since once they are included, the speedup falls to 1.4–2.8 at large N and about 95% of the time is spent copying. Therefore, any claim about GPU speed should say whether transfers are counted, and the data should stay on the GPU when several operations are chained. Finally, writing a metric as one CuPy expression does not remove the intermediate arrays. Reusing shared intermediate results was up to 1.6 times faster when computing the three metrics together, at the cost of using more GPU memory.

Since these results come from one machine and one run with 7 repetitions per point, the numbers for N ≤ 10⁶ have a noise of tens of percent, and the bandwidth figures are estimates.

---

## Appendix: complete results

Times in ms; S_comp = T_CPU / T_GPU, S_e2e = T_CPU / T_GPU,e2e. Source: `results/benchmark_metrics.csv`.

### float32

| N   | metric | CPU (ms) | GPU (ms) | GPU e2e (ms) | S_comp | S_e2e |
| ---:| ------ | --------:| --------:| ------------:| ------:| -----:|
| 10² | E_mean | 0.0035   | 0.0501   | 0.0976       | 0.07   | 0.04  |
| 10² | E_max  | 0.0015   | 0.0255   | 0.0952       | 0.06   | 0.02  |
| 10² | E_rel  | 0.0031   | 0.0749   | 0.1187       | 0.04   | 0.03  |
| 10³ | E_mean | 0.0038   | 0.0389   | 0.0961       | 0.10   | 0.04  |
| 10³ | E_max  | 0.0019   | 0.0286   | 0.0869       | 0.07   | 0.02  |
| 10³ | E_rel  | 0.0035   | 0.0766   | 0.1206       | 0.05   | 0.03  |
| 10⁴ | E_mean | 0.0057   | 0.0522   | 0.0982       | 0.11   | 0.06  |
| 10⁴ | E_max  | 0.0029   | 0.0307   | 0.0983       | 0.09   | 0.03  |
| 10⁴ | E_rel  | 0.0072   | 0.0890   | 0.1280       | 0.08   | 0.06  |
| 10⁵ | E_mean | 0.0314   | 0.0501   | 0.1535       | 0.63   | 0.20  |
| 10⁵ | E_max  | 0.0184   | 0.0337   | 0.1474       | 0.55   | 0.12  |
| 10⁵ | E_rel  | 0.0490   | 0.0850   | 0.1968       | 0.58   | 0.25  |
| 10⁶ | E_mean | 1.2286   | 0.1074   | 0.8035       | 11.44  | 1.53  |
| 10⁶ | E_max  | 0.9737   | 0.0328   | 0.7861       | 29.69  | 1.24  |
| 10⁶ | E_rel  | 1.9490   | 0.0941   | 0.7992       | 20.71  | 2.44  |
| 10⁷ | E_mean | 11.0826  | 0.2742   | 7.2903       | 40.42  | 1.52  |
| 10⁷ | E_max  | 10.2622  | 0.2711   | 7.3208       | 37.85  | 1.40  |
| 10⁷ | E_rel  | 17.5614  | 0.4023   | 7.4280       | 43.65  | 2.36  |
| 10⁸ | E_mean | 131.4538 | 3.0852   | 73.3734      | 42.61  | 1.79  |
| 10⁸ | E_max  | 108.0227 | 3.0595   | 73.0294      | 35.31  | 1.48  |
| 10⁸ | E_rel  | 209.2777 | 4.5840   | 74.8429      | 45.65  | 2.80  |

### float64

| N   | metric | CPU (ms) | GPU (ms) | GPU e2e (ms) | S_comp | S_e2e |
| ---:| ------ | --------:| --------:| ------------:| ------:| -----:|
| 10² | E_mean | 0.0022   | 0.0378   | 0.0975       | 0.06   | 0.02  |
| 10² | E_max  | 0.0014   | 0.0255   | 0.0874       | 0.05   | 0.02  |
| 10² | E_rel  | 0.0029   | 0.0696   | 0.1362       | 0.04   | 0.02  |
| 10³ | E_mean | 0.0028   | 0.0326   | 0.0967       | 0.09   | 0.03  |
| 10³ | E_max  | 0.0020   | 0.0283   | 0.0952       | 0.07   | 0.02  |
| 10³ | E_rel  | 0.0041   | 0.0758   | 0.1335       | 0.05   | 0.03  |
| 10⁴ | E_mean | 0.0054   | 0.0491   | 0.1002       | 0.11   | 0.05  |
| 10⁴ | E_max  | 0.0039   | 0.0337   | 0.1014       | 0.12   | 0.04  |
| 10⁴ | E_rel  | 0.0085   | 0.0685   | 0.1188       | 0.12   | 0.07  |
| 10⁵ | E_mean | 0.0497   | 0.0525   | 0.2140       | 0.95   | 0.23  |
| 10⁵ | E_max  | 0.0382   | 0.0327   | 0.2143       | 1.17   | 0.18  |
| 10⁵ | E_rel  | 0.0772   | 0.0880   | 0.2344       | 0.88   | 0.33  |
| 10⁶ | E_mean | 2.1652   | 0.0478   | 1.4919       | 45.30  | 1.45  |
| 10⁶ | E_max  | 2.0206   | 0.0516   | 1.5054       | 39.16  | 1.34  |
| 10⁶ | E_rel  | 3.5957   | 0.0904   | 1.5267       | 39.78  | 2.36  |
| 10⁷ | E_mean | 23.7496  | 0.6050   | 14.7317      | 39.26  | 1.61  |
| 10⁷ | E_max  | 21.5641  | 0.6220   | 14.9691      | 34.67  | 1.44  |
| 10⁷ | E_rel  | 37.9679  | 0.8935   | 15.1275      | 42.49  | 2.51  |
| 10⁸ | E_mean | 269.3081 | 6.1599   | 145.3930     | 43.72  | 1.85  |
| 10⁸ | E_max  | 219.4687 | 6.1670   | 145.4256     | 35.59  | 1.51  |
| 10⁸ | E_rel  | 414.0191 | 9.2077   | 148.6104     | 44.96  | 2.79  |
