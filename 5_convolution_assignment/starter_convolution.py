"""
Parallel 2D image convolution and synchronization.

Applies a 5x5 edge-detection kernel to a grayscale image in four ways
(sequential Python, threads, processes with shared memory, Numba prange)
and compares their run times. The bonus section builds a brightness
histogram to show a data race and two ways to fix it.

Needs utilities.py, small_image.png and large_image.png in the same folder.
Run with:  python starter_convolution.py
"""

from __future__ import annotations

import threading
import time
from multiprocessing import Lock, Process, shared_memory

import numpy as np

from utilities import (
    DEFAULT_LARGE_IMAGE,
    DEFAULT_SMALL_IMAGE,
    get_kernels,
    load_grayscale_image,
    plot_comparison,
)

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


# ==============================================================================
# MILESTONE 1: Sequential baseline and row chunking
# ==============================================================================
def convolve_sequential(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """5x5 convolution over the interior pixels.

    The 2-pixel border stays 0 because the kernel would reach outside the
    image there.
    """
    H, W = img.shape
    out = np.zeros((H, W), dtype=np.float64)

    for r in range(2, H - 2):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc

    return out


def make_row_chunks(
    num_workers: int, start_row: int = 2, end_row: int | None = None
) -> list[tuple[int, int]]:
    """Split rows [start_row, end_row) into one (start, end) pair per worker.

    Every chunk gets total_rows // num_workers rows, and the last chunk also
    takes whatever is left over. For convolution use start_row=2 and
    end_row=H - 2 (skipping the border); for the histogram use 0 and H.
    """
    if end_row is None:
        raise ValueError("Please pass end_row explicitly.")
    if num_workers <= 0:
        raise ValueError("num_workers must be positive")
    if end_row < start_row:
        raise ValueError("end_row must not be less than start_row")

    total_rows = end_row - start_row
    base_size = total_rows // num_workers
    chunks = []
    for worker_id in range(num_workers):
        chunk_start = start_row + worker_id * base_size
        chunk_end = end_row if worker_id == num_workers - 1 else chunk_start + base_size
        chunks.append((chunk_start, chunk_end))
    return chunks


def convolve_row_range(
    img: np.ndarray, kernel: np.ndarray, out: np.ndarray, r_start: int, r_end: int
) -> None:
    """Same as convolve_sequential, but only for rows [r_start, r_end).

    Each worker calls this on its own chunk, so it only ever writes to its
    own rows of `out`.
    """
    _, W = img.shape
    for r in range(r_start, r_end):
        for c in range(2, W - 2):
            acc = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
            out[r, c] = acc


# ==============================================================================
# MILESTONE 2: Threads (testing the GIL)
# ==============================================================================
def convolve_threads(
    img: np.ndarray, kernel: np.ndarray, num_workers: int = 4
) -> np.ndarray:
    """Split the rows across Python threads.

    All threads share `img` and `out`. No lock is needed because each thread
    writes to different rows. We don't expect a speedup: the GIL lets only
    one thread run Python code at a time.
    """
    out = np.zeros_like(img)
    H, _ = img.shape
    chunks = make_row_chunks(num_workers, start_row=2, end_row=H - 2)
    threads = []
    for r_start, r_end in chunks:
        thread = threading.Thread(
            target=convolve_row_range,
            args=(img, kernel, out, r_start, r_end),
        )
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
    return out


# ==============================================================================
# MILESTONE 3A: Processes with SharedMemory
# ==============================================================================
def _mp_shm_worker(
    shm_img_name: str,
    shm_out_name: str,
    shape: tuple[int, int],
    kernel: np.ndarray,
    r_start: int,
    r_end: int,
) -> None:
    """Runs in a child process: attach to the shared arrays by name and
    convolve one chunk of rows."""
    # Nested try/finally: if opening shm_out fails, shm_img still gets closed.
    # Workers only close(). The main process owns the memory and unlinks it.
    shm_img = shared_memory.SharedMemory(name=shm_img_name)
    try:
        shm_out = shared_memory.SharedMemory(name=shm_out_name)
        try:
            img_view = np.ndarray(shape, dtype=np.float64, buffer=shm_img.buf)
            out_view = np.ndarray(shape, dtype=np.float64, buffer=shm_out.buf)
            convolve_row_range(img_view, kernel, out_view, r_start, r_end)
        finally:
            shm_out.close()
    finally:
        shm_img.close()


def convolve_multiprocessing_shm(
    img: np.ndarray, kernel: np.ndarray, num_workers: int = 4
) -> np.ndarray:
    """Split the rows across separate processes.

    Each process has its own interpreter and its own GIL, so they really run
    in parallel. The input and output live in SharedMemory, so every worker
    reads and writes the same arrays instead of getting its own copy.
    """
    # SharedMemory is a flat block of bytes, so we need float64 values stored
    # in one contiguous piece to match the views the workers create.
    img = np.ascontiguousarray(img, dtype=np.float64)
    H, _ = img.shape
    shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)
    try:
        shm_out = shared_memory.SharedMemory(create=True, size=img.nbytes)
        try:
            img_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)
            out_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_out.buf)
            img_view[:] = img
            out_view.fill(0.0)

            processes = []
            try:
                for r_start, r_end in make_row_chunks(num_workers, 2, H - 2):
                    process = Process(
                        target=_mp_shm_worker,
                        args=(shm_img.name, shm_out.name, img.shape, kernel, r_start, r_end),
                    )
                    processes.append(process)
                    process.start()
                for process in processes:
                    process.join()
                # A crashed worker would leave its rows at 0, so fail loudly.
                if any(process.exitcode != 0 for process in processes):
                    raise RuntimeError("A convolution worker process failed")
                # Copy the result out before the shared memory is freed below.
                return out_view.copy()
            finally:
                # If something went wrong, don't leave workers running.
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join()
        finally:
            shm_out.close()
            shm_out.unlink()
    finally:
        shm_img.close()
        shm_img.unlink()


# ==============================================================================
# MILESTONE 3B: Numba prange (OpenMP-style parallel loops)
# ==============================================================================
if NUMBA_AVAILABLE:
    @njit(parallel=True)
    def convolve_numba(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Same loop as convolve_sequential, compiled to machine code by Numba.

        prange splits the row loop across CPU cores. That is safe because
        each row of `out` is written by exactly one iteration.
        """
        H, W = img.shape
        out = np.zeros((H, W), dtype=np.float64)
        for r in prange(2, H - 2):
            for c in range(2, W - 2):
                acc = 0.0
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        acc += img[r + dr, c + dc] * kernel[dr + 2, dc + 2]
                out[r, c] = acc
        return out

    @njit(parallel=True)
    def image_energy_numba(out: np.ndarray) -> float:
        """Sum of out[r, c] ** 2 over the whole image.

        Several cores add to `total` at the same time. Numba recognises the
        `+=` as a reduction: each core keeps its own partial sum and they are
        added together at the end.
        """
        H, W = out.shape
        total = 0.0
        for r in prange(H):
            for c in range(W):
                total += out[r, c] * out[r, c]
        return total


# ==============================================================================
# BONUS: 256-bin brightness histogram
# ==============================================================================
# Each pixel goes into bin b = int(value * 255), clamped to 0..255.
# Unlike convolution, we can't know in advance which bin a worker will write
# to, so two workers can update the same bin at the same time.
#   1. histogram_mp_broken:  one shared histogram, no lock -> loses updates
#   2. histogram_mp_locked:  one shared histogram, with a lock -> correct but slow
#   3. histogram_mp_private: one histogram per worker, summed at the end
#                            -> correct and fast

def histogram_sequential(img: np.ndarray) -> np.ndarray:
    """Single-process reference used to check the parallel versions."""
    hist = np.zeros(256, dtype=np.int64)
    H, W = img.shape
    for r in range(H):
        for c in range(W):
            b = max(0, min(255, int(img[r, c] * 255.0)))
            hist[b] += 1
    return hist


def _hist_broken_worker(
    shm_img_name: str,
    shm_hist_name: str,
    img_shape: tuple[int, int],
    r_start: int,
    r_end: int,
) -> None:
    """Count one chunk of rows straight into the shared histogram, no lock."""
    shm_img = shared_memory.SharedMemory(name=shm_img_name)
    try:
        shm_hist = shared_memory.SharedMemory(name=shm_hist_name)
        try:
            img_view = np.ndarray(img_shape, dtype=np.float64, buffer=shm_img.buf)
            hist_view = np.ndarray(256, dtype=np.int64, buffer=shm_hist.buf)

            for r in range(r_start, r_end):
                for c in range(img_shape[1]):
                    brightness = img_view[r, c]
                    bin_index = max(0, min(255, int(brightness * 255.0)))
                    # Race: += reads the bin, adds 1, then writes it back. If
                    # another worker writes the same bin in between, one of
                    # the two updates is lost.
                    hist_view[bin_index] += 1
        finally:
            shm_hist.close()
    finally:
        shm_img.close()


def histogram_mp_broken(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Shared histogram with no lock. Deliberately wrong.

    The total ends up below H * W, and by a different amount each run,
    because it depends on how the OS happens to schedule the workers.
    """
    img = np.ascontiguousarray(img, dtype=np.float64)
    H, _ = img.shape

    hist_size = 256 * np.dtype(np.int64).itemsize  # 256 bins x 8 bytes

    shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)
    try:
        shm_hist = shared_memory.SharedMemory(create=True, size=hist_size)
        try:
            img_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)
            img_view[:] = img

            hist_view = np.ndarray(256, dtype=np.int64, buffer=shm_hist.buf)
            hist_view[:] = 0

            # The histogram counts every pixel, border rows included.
            chunks = make_row_chunks(num_workers, start_row=0, end_row=H)

            processes = []
            try:
                for r_start, r_end in chunks:
                    process = Process(
                        target=_hist_broken_worker,
                        args=(shm_img.name, shm_hist.name, img.shape, r_start, r_end),
                    )
                    processes.append(process)
                    process.start()

                for process in processes:
                    process.join()

                # Copy the result out before the shared memory is freed below.
                result = hist_view.copy()
                return result
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join()
        finally:
            shm_hist.close()
            shm_hist.unlink()
    finally:
        shm_img.close()
        shm_img.unlink()


def _hist_locked_worker(
    shm_img_name: str,
    shm_hist_name: str,
    img_shape: tuple[int, int],
    lock,
    r_start: int,
    r_end: int,
) -> None:
    """Same as the broken worker, but every increment happens under a lock."""
    shm_img = shared_memory.SharedMemory(name=shm_img_name)
    try:
        shm_hist = shared_memory.SharedMemory(name=shm_hist_name)
        try:
            img_view = np.ndarray(img_shape, dtype=np.float64, buffer=shm_img.buf)
            hist_view = np.ndarray(256, dtype=np.int64, buffer=shm_hist.buf)

            for r in range(r_start, r_end):
                for c in range(img_shape[1]):
                    brightness = img_view[r, c]
                    bin_index = max(0, min(255, int(brightness * 255.0)))
                    # Only one process can hold the lock, so increments can't
                    # overlap. `with` also releases it if an error happens.
                    # We take the lock once per pixel, which is why this is slow.
                    with lock:
                        hist_view[bin_index] += 1
        finally:
            shm_hist.close()
    finally:
        shm_img.close()


def histogram_mp_locked(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Shared histogram protected by one multiprocessing.Lock.

    Correct, but the workers spend most of their time waiting for each other.
    """
    img = np.ascontiguousarray(img, dtype=np.float64)
    H, _ = img.shape

    hist_size = 256 * np.dtype(np.int64).itemsize

    # One lock, passed to every worker.
    lock = Lock()

    shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)
    try:
        shm_hist = shared_memory.SharedMemory(create=True, size=hist_size)
        try:
            img_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)
            img_view[:] = img
            hist_view = np.ndarray(256, dtype=np.int64, buffer=shm_hist.buf)
            hist_view[:] = 0

            chunks = make_row_chunks(num_workers, start_row=0, end_row=H)

            processes = []
            try:
                for r_start, r_end in chunks:
                    process = Process(
                        target=_hist_locked_worker,
                        args=(shm_img.name, shm_hist.name, img.shape, lock, r_start, r_end),
                    )
                    processes.append(process)
                    process.start()

                for process in processes:
                    process.join()

                return hist_view.copy()
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join()
        finally:
            shm_hist.close()
            shm_hist.unlink()
    finally:
        shm_img.close()
        shm_img.unlink()


def _hist_private_worker(
    shm_img_name: str,
    shm_all_hists_name: str,
    img_shape: tuple[int, int],
    num_workers: int,
    worker_id: int,
    r_start: int,
    r_end: int,
) -> None:
    """Count one chunk into a private histogram, then copy it into row
    `worker_id` of the shared table."""
    shm_img = shared_memory.SharedMemory(name=shm_img_name)
    try:
        shm_all_hists = shared_memory.SharedMemory(name=shm_all_hists_name)
        try:
            img_view = np.ndarray(img_shape, dtype=np.float64, buffer=shm_img.buf)

            # Only this worker touches local_hist, so no lock is needed.
            local_hist = np.zeros(256, dtype=np.int64)
            for r in range(r_start, r_end):
                for c in range(img_shape[1]):
                    brightness = img_view[r, c]
                    bin_index = max(0, min(255, int(brightness * 255.0)))
                    local_hist[bin_index] += 1

            # Each worker writes only its own row, so this needs no lock either.
            all_hists_view = np.ndarray((num_workers, 256), dtype=np.int64, buffer=shm_all_hists.buf)
            all_hists_view[worker_id, :] = local_hist[:]
        finally:
            shm_all_hists.close()
    finally:
        shm_img.close()


def histogram_mp_private(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    """Each worker counts into its own histogram; the main process adds them up.

    Nothing is shared while counting, so there is no lock and no race. The
    only shared write is each worker copying its 256 counts into its own row
    of a (num_workers, 256) table.
    """
    img = np.ascontiguousarray(img, dtype=np.float64)
    H, _ = img.shape

    # One row of 256 bins per worker.
    all_hists_size = num_workers * 256 * np.dtype(np.int64).itemsize

    shm_img = shared_memory.SharedMemory(create=True, size=img.nbytes)
    try:
        shm_all_hists = shared_memory.SharedMemory(create=True, size=all_hists_size)
        try:
            img_view = np.ndarray(img.shape, dtype=np.float64, buffer=shm_img.buf)
            img_view[:] = img

            all_hists_view = np.ndarray((num_workers, 256), dtype=np.int64, buffer=shm_all_hists.buf)
            all_hists_view[:] = 0

            chunks = make_row_chunks(num_workers, start_row=0, end_row=H)

            processes = []
            try:
                for worker_id, (r_start, r_end) in enumerate(chunks):
                    process = Process(
                        target=_hist_private_worker,
                        args=(shm_img.name, shm_all_hists.name, img.shape,
                              num_workers, worker_id, r_start, r_end),
                    )
                    processes.append(process)
                    process.start()

                for process in processes:
                    process.join()

                # Add up the workers' rows to get the final histogram.
                return all_hists_view.sum(axis=0)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join()
        finally:
            shm_all_hists.close()
            shm_all_hists.unlink()
    finally:
        shm_img.close()
        shm_img.unlink()


# ==============================================================================
# MAIN: benchmarks and correctness checks
# ==============================================================================
def main() -> None:
    kernels = get_kernels()
    edge_kernel = kernels["edges"]

    # The pure-Python versions are slow, so they use the small 600x800 image.
    img_small = load_grayscale_image(DEFAULT_SMALL_IMAGE)
    H, W = img_small.shape
    print(f"Loaded '{DEFAULT_SMALL_IMAGE}': shape={(H, W)}, dtype={img_small.dtype}\n")

    # --- Milestone 1 ---
    t0 = time.perf_counter()
    ref_out = convolve_sequential(img_small, edge_kernel)
    t_seq = time.perf_counter() - t0
    print(f"[M1] Sequential Python time       : {t_seq:.3f} s")

    chunks = make_row_chunks(num_workers=4, start_row=2, end_row=H - 2)
    chunked_out = np.zeros_like(img_small)
    for r0, r1 in chunks:
        convolve_row_range(img_small, edge_kernel, chunked_out, r0, r1)
    assert np.allclose(ref_out, chunked_out), "Milestone 1 chunking mismatch!"
    print("[M1] Chunked verification         : PASSED")

    # --- Milestone 2 ---
    t0 = time.perf_counter()
    thr_out = convolve_threads(img_small, edge_kernel, num_workers=4)
    t_thr = time.perf_counter() - t0
    assert np.allclose(ref_out, thr_out), "Milestone 2 threading mismatch!"
    print(f"[M2] 4-Thread Python time         : {t_thr:.3f} s (Speedup: {t_seq / t_thr:.2f}x)")

    t0 = time.perf_counter()
    thr_out_1 = convolve_threads(img_small, edge_kernel, num_workers=1)
    t_thr_1 = time.perf_counter() - t0
    assert np.allclose(ref_out, thr_out_1), "Milestone 2 one-thread mismatch!"
    print(f"[M2] 1-Thread Python time         : {t_thr_1:.3f} s (Speedup: {t_seq / t_thr_1:.2f}x)")

    # --- Milestone 3A ---
    t0 = time.perf_counter()
    mp_out = convolve_multiprocessing_shm(img_small, edge_kernel, num_workers=4)
    t_mp = time.perf_counter() - t0
    assert np.allclose(ref_out, mp_out), "Milestone 3A SharedMemory mismatch!"
    print(f"[M3A] 4-Process SharedMemory time : {t_mp:.3f} s (Speedup: {t_seq / t_mp:.2f}x)")

    t0 = time.perf_counter()
    mp_out_1 = convolve_multiprocessing_shm(img_small, edge_kernel, num_workers=1)
    t_mp_1 = time.perf_counter() - t0
    assert np.allclose(ref_out, mp_out_1), "Milestone 3A one-process mismatch!"
    print(f"[M3A] 1-Process SharedMemory time : {t_mp_1:.3f} s (Speedup: {t_seq / t_mp_1:.2f}x)")

    # --- Milestone 3B ---
    if NUMBA_AVAILABLE:
        # Warm-up: the first call compiles the function, so do it before timing.
        # Numba compiles a separate version for each array layout. A [:20, :20]
        # slice is not contiguous, so we copy it; otherwise the timed call
        # below would trigger a second compilation.
        warm_up = np.ascontiguousarray(img_small[:20, :20])
        _ = convolve_numba(warm_up, edge_kernel)
        _ = image_energy_numba(warm_up)

        t0 = time.perf_counter()
        nb_out = convolve_numba(img_small, edge_kernel)
        energy = image_energy_numba(nb_out)
        t_nb = time.perf_counter() - t0
        assert np.allclose(ref_out, nb_out), "Milestone 3B Numba mismatch!"
        print(
            f"[M3B] Numba prange SMP (600x800)  : {t_nb:.5f} s "
            f"(Speedup vs Seq: {t_seq / t_nb:.1f}x, Energy: {energy:.2f})"
        )

        # Only Numba is fast enough to run on the large 1600x2400 image.
        img_large = load_grayscale_image(DEFAULT_LARGE_IMAGE)
        t0 = time.perf_counter()
        nb_large_out = convolve_numba(img_large, edge_kernel)
        energy_large = image_energy_numba(nb_large_out)
        t_nb_large = time.perf_counter() - t0
        print(
            f"[M3B] Numba prange SMP (1600x2400): {t_nb_large:.5f} s "
            f"(Energy: {energy_large:.2f})"
        )

        plot_comparison(
            img_small,
            nb_out,
            title="5x5 Edge Detection (Numba SMP)",
            save_path="result.png",
        )
    else:
        print("Numba not installed — install with `pip install numba` for Milestone 3B.")

    # --- Bonus ---
    try:
        t0 = time.perf_counter()
        ref_hist = histogram_sequential(img_small)
        t_h_seq = time.perf_counter() - t0

        broken_hist = histogram_mp_broken(img_small, num_workers=4)

        t0 = time.perf_counter()
        locked_hist = histogram_mp_locked(img_small, num_workers=4)
        t_h_lock = time.perf_counter() - t0

        t0 = time.perf_counter()
        private_hist = histogram_mp_private(img_small, num_workers=4)
        t_h_priv = time.perf_counter() - t0

        assert np.array_equal(ref_hist, locked_hist), "Bonus locked histogram mismatch!"
        assert np.array_equal(ref_hist, private_hist), "Bonus private histogram mismatch!"
        print("\n[Bonus] 256-Bin Histogram Results:")
        print(f"  Expected pixel count : {H * W:,}")
        print(f"  Broken (no lock) sum : {broken_hist.sum():,} (lost {H * W - broken_hist.sum():,} updates!)")
        print(f"  Sequential time      : {t_h_seq:.4f} s")
        print(f"  Locked (4 procs)     : {t_h_lock:.4f} s")
        print(f"  Private (4 procs)    : {t_h_priv:.4f} s (Speedup vs Locked: {t_h_lock / t_h_priv:.2f}x)")
    except NotImplementedError:
        print("\n[Bonus] Optional histogram challenge not yet implemented (skipped).")


if __name__ == "__main__":
    main()
