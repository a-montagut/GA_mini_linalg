"""
Experimentation table: chunk size and number of workers vs. time and peak RAM.

Every configuration runs in a new Python process, so memory left over from one
run cannot affect the next one. A configuration is skipped when the free RAM is
lower than the lecture's estimate (M_python + W * 3 * chunk) plus a margin.

Run with:  python experiments.py          (all configurations -> results.csv)
           python experiments.py 25000 2  (one configuration)
"""

import csv
import re
import subprocess
import sys

# lab_starter must be imported first: it sets the BLAS threads before NumPy loads
import lab_starter as lab
import numpy as np
import psutil

from mem_guard import PeakMemoryMonitor

# Lecture values (1,000 / 100,000 / 2,500,000 rows of 20 columns) divided by 4,
# because our rows have 80 columns. This keeps the same chunk sizes in MB.
ROW_CHUNKS = [250, 25_000, 625_000]
WORKERS = [1, 2, 8]

MIB = 1024.0 * 1024.0
PYTHON_MB = 130.0  # M_python from the lecture
MARGIN_MB = 250.0  # free RAM left for the operating system


def run_one(row_chunk: int, num_workers: int) -> None:
    """Run the solver once and print its measurements."""
    w_true = lab.make_ground_truth_weights()
    with PeakMemoryMonitor(limit_mb=lab.MEM_LIMIT_MB) as monitor:
        w_hat = lab.solve_out_of_core_dask(w_true, row_chunk, num_workers)
    rel_err = np.linalg.norm(w_hat - w_true) / np.linalg.norm(w_true)
    print(f"RESULT {monitor.elapsed_s:.2f} {monitor.peak_mb:.1f} {rel_err:.3e}")


def run_all() -> None:
    rows = []
    for row_chunk in ROW_CHUNKS:
        for num_workers in WORKERS:
            chunk_mb = row_chunk * lab.N_FEATURES * 8 / MIB
            active = min(num_workers, lab.N_SAMPLES // row_chunk)
            needed_mb = PYTHON_MB + active * 3 * chunk_mb + MARGIN_MB
            free_mb = psutil.virtual_memory().available / MIB

            row = {
                "row_chunk": row_chunk,
                "workers": num_workers,
                "chunk_mb": f"{chunk_mb:.2f}",
                "free_ram_mb": f"{free_mb:.0f}",
                "time_s": "",
                "peak_rss_mb": "",
                "rel_l2_error": "",
                "mse": "",
            }
            if free_mb < needed_mb:
                row["status"] = f"SKIPPED (needs about {needed_mb:.0f} MB free)"
            else:
                proc = subprocess.run(
                    [sys.executable, __file__, str(row_chunk), str(num_workers)],
                    capture_output=True,
                    text=True,
                )
                result = re.search(r"RESULT (\S+) (\S+) (\S+)", proc.stdout)
                mse = re.search(r"MSE: (\S+)", proc.stdout)
                if proc.returncode != 0 or result is None:
                    print(proc.stderr)
                    row["status"] = "ERROR"
                else:
                    row["time_s"], row["peak_rss_mb"], row["rel_l2_error"] = result.groups()
                    row["mse"] = mse.group(1) if mse else ""
                    if float(row["peak_rss_mb"]) > lab.MEM_LIMIT_MB:
                        row["status"] = "FAIL (over memory limit)"
                    elif float(row["rel_l2_error"]) >= 1.0e-3:
                        row["status"] = "FAIL (accuracy)"
                    else:
                        row["status"] = "PASS"
            print(row, flush=True)
            rows.append(row)

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_one(int(sys.argv[1]), int(sys.argv[2]))
    else:
        run_all()
