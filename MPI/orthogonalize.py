
import numpy as np
from mpi4py import MPI


def make_test_vectors(comm):
    rank = comm.Get_rank()

    # Each process generates a different but repeatable local size
    rng = np.random.default_rng(seed=100 + rank)
    n_local = int(rng.integers(50, 200))

    # Determine where the local part starts in the global vectors
    my_n = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)

    comm.Exscan(my_n, offset, op=MPI.SUM)

    if rank == 0:
        offset[0] = 0

    # Create the global index values belonging to this process
    x = np.arange(
        offset[0],
        offset[0] + n_local,
        dtype=np.float64
    )

    # Define the four local vector portions
    v1 = np.ones(n_local, dtype=np.float64)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)
    v4 = 0.2 * v1 + 0.4 * v2 + np.sin(0.3 * x)

    return v1, v2, v3, v4


def global_dot(comm, u_loc, v_loc):
    # Calculate the contribution from the local entries
    local_result = np.array(
        [np.dot(u_loc, v_loc)],
        dtype=np.float64
    )

    # Add the contributions from all processes
    total_result = np.zeros(1, dtype=np.float64)
    comm.Allreduce(local_result, total_result, op=MPI.SUM)

    return float(total_result[0])


def global_norm(comm, u_loc):
    return float(np.sqrt(global_dot(comm, u_loc, u_loc)))


def orthonormalize(comm, vectors):
    # Make copies so we don't overwrite the original vectors
    w = [v.copy() for v in vectors]

    # Store the resulting orthonormal vectors
    q = []

    for j in range(len(w)):

        # Orthogonalize the current vector against
        # all previously calculated basis vectors
        for qi in q:
            projection = global_dot(comm, qi, w[j])
            w[j] -= projection * qi

        # Normalize the current vector
        norm = global_norm(comm, w[j])

        if norm < 1e-14:
            raise ValueError(
                f"Vector {j} is linearly dependent "
                "on the previous vectors."
            )

        qj = w[j] / norm

        # Add the new orthonormal vector to the basis
        q.append(qj)

    return q


def check_basis(comm, q):
    rank = comm.Get_rank()

    norms = [global_norm(comm, qi) for qi in q]

    if rank == 0:
        print("Norms:", norms)

    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            dot = global_dot(comm, q[i], q[j])

            if rank == 0:
                print(f"q{i+1} · q{j+1} = {dot:.2e}")


def gather_uneven(comm, local_vec):
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Gather the local vector sizes on the root process
    my_n = np.array([len(local_vec)], dtype=np.int64)
    counts = np.empty(size, dtype=np.int64) if rank == 0 else None

    comm.Gather(my_n, counts, root=0)

    # Prepare the final array and receiving positions on Rank 0
    if rank == 0:
        displs = np.zeros(size, dtype=np.int64)
        displs[1:] = np.cumsum(counts[:-1])

        full_vec = np.empty(np.sum(counts), dtype=np.float64)
        recv_box = [full_vec, counts, displs, MPI.DOUBLE]
    else:
        full_vec = None
        recv_box = None

    # Collect the local portions into one complete vector
    comm.Gatherv(local_vec, recv_box, root=0)

    return full_vec


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # Generate the four distributed input vectors
    v1, v2, v3, v4 = make_test_vectors(comm)

    # Apply the Modified Gram-Schmidt procedure
    vectors = [v1, v2, v3, v4]

    q = orthonormalize(comm, vectors)

    # Check that the vectors have unit length and are perpendicular
    check_basis(comm, q)

    # Reconstruct q1 on Rank 0 to obtain its global size
    q1_full = gather_uneven(comm, q[0])

    if rank == 0:
        print(
            f"Orthonormal basis created with global length "
            f"N = {len(q1_full)}!"
        )


if __name__ == "__main__":
    main()
