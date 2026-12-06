import os
from types import SimpleNamespace

import jax
import jax.experimental.sparse as jsp
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import jaxamg
from jaxamg.matrices import (
    poisson_matrix,
    poisson_matrix_distributed,
    rhs_linear,
    tridiagonal_matrix_distributed,
)
from jaxamg.mpi_utils import (
    gather_vector,
    get_partition_info,
    make_allgather_vector,
    partition_csr_matrix,
    partition_operator,
    partition_vector,
    validate_partition,
)


def test_a_batched_mpi_solve_maps_its_batched_operands_one_system_at_a_time(
    monkeypatch,
):
    """vmap over the MPI solve maps the batched operands through one solve each
    and passes the unbatched ones unchanged (traced with the extension mocked)."""
    import importlib

    solver = importlib.import_module("jaxamg.jaxamg")
    monkeypatch.setattr(solver, "_ensure_backend", lambda: None)
    n, batch = 4, 3

    def call(values, b):
        return solver._amgx_solve_mpi_impl(
            jnp.arange(n + 1, dtype=jnp.int32),
            jnp.arange(n, dtype=jnp.int32),
            values,
            b,
            None,
            jnp.zeros(2, jnp.int32),
            jnp.zeros(1, jnp.int32),
            ordered=False,
        )

    jaxpr = jax.make_jaxpr(jax.vmap(call, in_axes=(None, 1)))(
        jnp.ones(n), jnp.ones((n, batch))
    )
    assert [a.shape for a in jaxpr.out_avals] == [(batch, n), (batch, 3)]
    (scan,) = [e for e in jaxpr.eqns if e.primitive.name == "scan"]
    (inner,) = scan.params["jaxpr"].jaxpr.eqns
    assert [v.aval.shape for v in inner.invars[:5]] == [
        (n + 1,),
        (n,),
        (n,),
        (n,),
        (n,),
    ]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mpi_lowerings_construct_typed_results(dtype, monkeypatch):
    import importlib

    from jax.interpreters import mlir

    from jaxamg.transport import _lowering
    from jaxamg.utils import temp_enable_x64

    solver = importlib.import_module("jaxamg.jaxamg")
    monkeypatch.setattr(solver, "mpi_ordered_effect", lambda: None)
    arrays = (
        np.array([0, 2, 3], np.int32),
        np.array([0, 1, 1], np.int32),
        np.ones(3, dtype),
        np.ones(2, dtype),
        np.zeros(2, dtype),
    )
    output_avals = (
        jax.core.ShapedArray((2,), dtype),
        jax.core.ShapedArray((5,), dtype),
    )
    with temp_enable_x64(), mlir.make_ir_context(), mlir.ir.Location.unknown():
        module = mlir.ir.Module.create()
        with mlir.ir.InsertionPoint(module.body):
            context = SimpleNamespace(
                avals_in=[
                    jax.core.ShapedArray(value.shape, value.dtype) for value in arrays
                ],
                avals_out=output_avals,
            )
            outputs = solver._amgx_mpi_lowering(
                context,
                *(mlir.ir_constant(value) for value in arrays),
                res_history_len=2,
                ordered=False,
                config="{}",
                has_side_effect=True,
            )
            element = "f32" if dtype == np.float32 else "f64"
            assert [str(output.type) for output in outputs] == [
                f"tensor<2x{element}>",
                f"tensor<5x{element}>",
            ]

            keepalive = []
            plan = SimpleNamespace(plan_id=1)
            context = SimpleNamespace(
                avals_out=[jax.core.ShapedArray((4,), np.int64)],
                module_context=SimpleNamespace(add_keepalive=keepalive.append),
            )
            (output,) = _lowering(
                context,
                mlir.ir_constant(np.ones(3, np.int64)),
                plan=plan,
                reverse=False,
                out_size=4,
                ordered=False,
                device_buffers=False,
            )
            assert str(output.type) == "tensor<4xi64>"
            assert keepalive == [plan]
        assert module.operation.verify()


@pytest.fixture
def mpi_context():
    """Fixture providing MPI context (comm, rank, nranks)."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    nranks = comm.Get_size()

    yield comm, rank, nranks

    comm.Barrier()
    jaxamg.finalize()


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("communicator", ["MPI", "MPI_DIRECT"])
def test_mpi_communicator_selection(mpi_context, communicator):
    """Check the transport AmgX actually constructs, not just its JSON input."""
    from jaxamg.jaxamg import _ensure_backend

    comm, rank, nranks = mpi_context
    grid_size = 8
    A, start, end = poisson_matrix_distributed(grid_size, grid_size, rank, nranks)
    b = jnp.ones(end - start)
    other = "MPI" if communicator == "MPI_DIRECT" else "MPI_DIRECT"
    for i, mode in enumerate((communicator, other, communicator)):
        x, info = jaxamg.solve(
            A,
            b,
            comm=comm,
            nglobal=grid_size**2,
            partition_info=(start, end),
            communicator=mode,
            max_iters=100 + i,  # a new solver, sharing the resource cache
            save_stats_file=os.devnull,
        )
        jax.block_until_ready(x)
        assert info["status"] == jaxamg.AMGXStatus.SUCCESS
        if rank == 0:
            transport = (
                "CUDA-Aware MPI (GPU Direct)"
                if mode == "MPI_DIRECT"
                else "Normal MPI (Hostbuffer)"
            )
            assert (
                f"Using {transport} communicator"
                in _ensure_backend().get_stats_string()
            )


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_poisson(mpi_context):
    comm, rank, nranks = mpi_context

    grid_size = 16
    n = grid_size**2

    # Create local matrix for each process
    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )

    b_global = rhs_linear(n)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    # Solve the system on each process
    x_local, info = jaxamg.solve(
        A_local,
        b_local,
        comm=comm,
        nglobal=n,
        partition_info=(row_start, row_end),
        solver="PCG",
        preconditioner={"solver": "MULTICOLOR_DILU", "max_iters": 100},
    )

    # Gather the solution to the root process
    x = gather_vector(x_local, comm, root=0)

    # Check if the solve was successful
    assert info["status"] == jaxamg.AMGXStatus.SUCCESS

    # Check if the solution is correct
    if rank == 0:
        A_global = poisson_matrix(grid_size)
        b_global = rhs_linear(n)
        np.testing.assert_allclose(A_global @ x, b_global, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("enable_x64", [False, True])
def test_mpi_autodiff_jit(mpi_context, enable_x64):
    comm, rank, nranks = mpi_context

    # Test with both 32-bit and 64-bit precision
    jax.config.update("jax_enable_x64", enable_x64)

    n_global = 16

    b_global = jnp.ones(n_global)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    # Pre-cache MPI metadata
    config = {"solver": "CG"}
    dummy_A, row_start, row_end = tridiagonal_matrix_distributed(
        n_global, rank, nranks, 4.0
    )
    mpi_cache = jaxamg.cache_mpi_metadata(
        config, comm, n_global, (row_start, row_end), dummy_A, is_symmetric=True
    )

    def loss_fn(diag_val):
        # Create matrix
        A, _, _ = tridiagonal_matrix_distributed(
            n_global, rank, nranks, diagonal_value=diag_val
        )

        # Attach MPI cache
        A = jaxamg.with_cache(A, mpi=mpi_cache, is_symmetric=True)

        # Solve
        x_local, _ = jaxamg.solve(A, b_local)

        return jnp.sum(x_local**2)

    diag_val = 5.0

    # Compute gradient with JIT and make sure no warnings
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        grad = jax.jit(jax.grad(loss_fn))(diag_val)

        # Filter out mpi4jax warnings
        non_mpi4jax_warnings = [
            warning for warning in w if "mpi4jax" not in str(warning.filename)
        ]

        # Fail if there are any warnings
        if non_mpi4jax_warnings:
            raise AssertionError(
                f"Found {len(non_mpi4jax_warnings)} warning(s):\n"
                + "\n".join(
                    f"{w.filename}:{w.lineno}: {w.message}"
                    for w in non_mpi4jax_warnings
                )
            )

    # Compare with finite difference
    check_grads(loss_fn, (diag_val,), order=1, modes=["rev"])

    # Compare with non-JIT execution
    def loss_nojit(diag_val):
        A, _, _ = tridiagonal_matrix_distributed(
            n_global, rank, nranks, diagonal_value=diag_val
        )
        x_local, _ = jaxamg.solve(
            A,
            b_local,
            comm=comm,
            nglobal=n_global,
            partition_info=(row_start, row_end),
            config=config,
        )
        return jnp.sum(x_local**2)

    grad_nojit = jax.grad(loss_nojit)(diag_val)

    # Gradients should match. Distributed float32 AmgX solves are not bitwise
    # reproducible from run to run on four ranks (an ulp), so float32 allows
    # two ulps.
    np.testing.assert_allclose(grad, grad_nojit, rtol=1e-7 if enable_x64 else 2.5e-7)

    # Reset to default precision
    jax.config.update("jax_enable_x64", False)


@pytest.mark.mpi(min_size=2)
def test_mpi_partition(mpi_context):
    comm, rank, nranks = mpi_context

    grid_size = 4
    n = grid_size**2

    # Create local matrix based on predefined partition function
    # for 2D Poisson matrix
    A, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )
    validate_partition(A, n, row_start, row_end)

    # Create local matrix based on auto partition from global matrix
    A_global = poisson_matrix(grid_size)
    A_local, row_start_auto, row_end_auto = partition_csr_matrix(A_global, rank, nranks)
    validate_partition(A_local, n, row_start_auto, row_end_auto)

    # Check if the two partitions are the same
    np.testing.assert_array_equal(A.todense(), A_local.todense())
    np.testing.assert_array_equal(row_start, row_start_auto)
    np.testing.assert_array_equal(row_end, row_end_auto)


@pytest.mark.mpi(min_size=2)
def test_mpi_allgatherv(mpi_context):
    """Test variable-size allgatherv."""
    comm, rank, nranks = mpi_context
    from jaxamg.mpi_utils import _mpi4jax_allgatherv

    # Create variable sized arrays per rank: Rank r sends [r] * (r+1)
    # Rank 0: [0]
    # Rank 1: [1, 1]
    # Rank 2: [2, 2, 2]
    size_local = rank + 1
    sendbuf = jnp.ones(size_local, dtype=jnp.int32) * rank

    # Expected global array
    expected_parts = []
    recvcounts = []
    for r in range(nranks):
        count = r + 1
        expected_parts.append(np.ones(count, dtype=np.int32) * r)
        recvcounts.append(count)

    expected_global = np.concatenate(expected_parts)
    recvcounts_tuple = tuple(recvcounts)

    # Run allgatherv
    gathered = _mpi4jax_allgatherv(sendbuf, recvcounts_tuple, comm)

    # Check result
    np.testing.assert_array_equal(gathered, expected_global)

    # Check JIT compatibility
    @jax.jit
    def gathered_jit_fn(sendbuf):
        return _mpi4jax_allgatherv(sendbuf, recvcounts_tuple, comm)

    gathered_jit = gathered_jit_fn(sendbuf)
    np.testing.assert_array_equal(gathered_jit, expected_global)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_transpose(mpi_context):
    """Test distributed transpose on a non-symmetric matri."""
    comm, rank, nranks = mpi_context
    from jaxamg.mpi_utils import build_transpose_plan, transpose_values

    grid_size = 4
    n_global = grid_size**2

    # 1. Poisson matrix as base matrix
    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )

    # 2. Make it non-symmetric by using global index to generate unique values
    nnz_local = A_local.data.shape[0]

    # Compute row indices for each element
    row_counts = A_local.indptr[1:] - A_local.indptr[:-1]
    row_indices_local = jnp.repeat(
        jnp.arange(A_local.shape[0], dtype=jnp.int32),
        row_counts,
        total_repeat_length=nnz_local,
    )
    row_indices_global = row_indices_local + row_start

    # Generate unique non-symmetric values
    # Cast to float to match matrix dtype
    new_data = (row_indices_global * n_global + A_local.indices).astype(
        A_local.data.dtype
    )

    # Gather row counts (needed by transpose)
    n_local = row_end - row_start
    row_counts_global = comm.allgather(n_local)
    recvcounts_tuple = tuple(row_counts_global)

    plan = build_transpose_plan(
        A_local.indices,
        A_local.indptr,
        recvcounts_tuple,
        (row_start, row_end),
        comm,
    )

    # 3. Compute A^T
    routing = tuple(
        jnp.asarray(a)
        for a in (
            plan.local_source_ids,
            plan.local_target_ids,
            plan.send_ids,
            plan.recv_target_ids,
        )
    )
    data_T = transpose_values(new_data, routing, plan.exchange, plan.nnz)
    indices_T = plan.indices
    indptr_T = plan.indptr

    # Verify A^T is different from A (sanity check)
    assert not np.allclose(data_T, new_data)

    # 4. Compute (A^T)^T -> should be A
    data_TT = transpose_values(
        data_T, routing, plan.exchange, len(A_local.data), reverse=True
    )
    indices_TT = A_local.indices
    indptr_TT = A_local.indptr

    # 5. Verify (A^T)^T == A
    np.testing.assert_array_equal(indptr_TT, A_local.indptr)
    np.testing.assert_array_equal(indices_TT, A_local.indices)
    np.testing.assert_array_equal(data_TT, new_data)

    # 6. Verify JIT compatibility
    @jax.jit
    def transpose_jit_fn(data):
        return transpose_values(data, routing, plan.exchange, plan.nnz)

    # Run JIT-compiled transpose
    data_T_jit = transpose_jit_fn(new_data)

    # Verify JIT output matches non-JIT output
    np.testing.assert_allclose(data_T_jit, data_T)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_transpose_nonsymmetric_nnz(mpi_context):
    """Distributed transpose of a structurally nonsymmetric matrix whose row
    ownership gives different local nnz for A and A^T.

    A has a dense first column plus a diagonal, so global column 0 is nonzero in
    every row. The rank owning global row 0 therefore holds a dense A^T row (n
    entries) while its A rows hold ~2 -- exactly the unequal-count case an
    nnz(A)-sized output would truncate (dropping the off-diagonal transpose
    entries). Sizing the output by local nnz(A^T) must recover the full A^T.
    """
    comm, rank, nranks = mpi_context
    import scipy.sparse as sp
    from mpi4py import MPI

    from jaxamg.mpi_utils import build_transpose_plan, transpose_values

    n = 4 * nranks
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)  # dense first column: A[i, 0] != 0 for every row i
        cols.append(0)
        vals.append(2.0 + i)
        if i > 0:  # diagonal (i == 0 already covered by the column-0 entry)
            rows.append(i)
            cols.append(i)
            vals.append(3.0 + i)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    A.sort_indices()

    A_local, row_start, row_end = partition_csr_matrix(A, rank, nranks)
    n_local = row_end - row_start
    recvcounts_tuple = tuple(comm.allgather(n_local))
    plan = build_transpose_plan(
        A_local.indices,
        A_local.indptr,
        recvcounts_tuple,
        (row_start, row_end),
        comm,
    )
    data_T = transpose_values(
        A_local.data,
        tuple(
            jnp.asarray(a)
            for a in (
                plan.local_source_ids,
                plan.local_target_ids,
                plan.send_ids,
                plan.recv_target_ids,
            )
        ),
        plan.exchange,
        plan.nnz,
    )
    data_T = np.asarray(data_T)
    indices_T = plan.indices
    indptr_T = plan.indptr

    # Ground truth: this rank's rows of the true global transpose.
    at_true = A.T.tocsr()[row_start:row_end].toarray()

    got = np.zeros((n_local, n), dtype=np.float64)
    for r in range(n_local):
        for k in range(int(indptr_T[r]), int(indptr_T[r + 1])):
            got[r, int(indices_T[k])] += data_T[k]

    np.testing.assert_allclose(got, at_true, atol=1e-6)

    # The scenario must exercise unequal local counts on some rank.
    grew = comm.allreduce(int(plan.nnz != int(A_local.data.shape[0])), op=MPI.SUM)
    assert grew > 0, "test matrix should give unequal local nnz across transpose"


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_autodiff_nonsymmetric(mpi_context):
    """End-to-end distributed reverse-mode AD through a structurally nonsymmetric
    matrix (is_symmetric=False), driving the distributed-transpose backward path
    with unequal local nnz between A and A^T.

    A has a dense first column plus a diagonal (diagonally dominant), so global
    column 0 is nonzero in every row and local nnz(A^T) != nnz(A). The
    distributed VJP returns each rank's contribution to the gradient of the total
    loss L(theta) = sum_r sum(x_local_r ** 2) (the collective backward solve
    combines all ranks' cotangents), so the summed gradient is checked against a
    central finite difference of L.
    """
    import jax.experimental.sparse as jsp
    from mpi4py import MPI

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        n_global = 4 * nranks
        row_start, row_end, n_local = get_partition_info(n_global, rank, nranks)
        b_local, _, _ = partition_vector(
            jnp.ones(n_global, dtype=jnp.float64), rank, nranks
        )

        # Static pattern for this rank's rows: dense first column + diagonal.
        loc_indices, is_diag, ptr, k = [], [], [0], 0
        for gi in range(row_start, row_end):
            if gi == 0:  # global row 0: diagonal only (it sits in column 0)
                loc_indices.append(0)
                is_diag.append(1.0)
                k += 1
            else:  # (i, 0) off-diagonal and (i, i) diagonal
                loc_indices.extend([0, gi])
                is_diag.extend([0.0, 1.0])
                k += 2
            ptr.append(k)
        indices = jnp.asarray(loc_indices, dtype=jnp.int32)
        indptr = jnp.asarray(ptr, dtype=jnp.int32)
        diag_mask = jnp.asarray(is_diag, dtype=jnp.float64)

        def loss_fn(theta):
            data = jnp.where(diag_mask > 0, 4.0 + theta, -1.0)
            A_local = jsp.BCSR((data, indices, indptr), shape=(n_local, n_global))
            x_local, _ = jaxamg.solve(
                A_local,
                b_local,
                comm=comm,
                nglobal=n_global,
                partition_info=(row_start, row_end),
                solver="GMRES",
                preconditioner="JACOBI_L1",
                max_iters=200,
                tolerance=1e-12,
            )
            return jnp.sum(x_local**2)

        theta = 5.0
        g_total = comm.allreduce(float(jax.grad(loss_fn)(theta)), op=MPI.SUM)

        def total_loss(t):
            return comm.allreduce(float(loss_fn(t)), op=MPI.SUM)

        eps = 1e-5
        g_fd = (total_loss(theta + eps) - total_loss(theta - eps)) / (2 * eps)
        np.testing.assert_allclose(g_total, g_fd, rtol=1e-4, atol=1e-8)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_cache_decisions_agree(mpi_context):
    """The native cache takes the same branch on every rank. With ``(1, 0)``
    removed from a tridiagonal matrix, ``A`` and ``Aᵀ`` differ only in rank 0's
    rows, so a per-rank structure key hits on the other ranks and misses on
    rank 0 (its setup and resetup collectives then mismatch and hang).
    Alternating ``A`` and ``Aᵀ`` also exercises returning to an evicted entry."""
    import scipy.sparse as sp

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        n = 8 * nranks
        lo, hi, _ = get_partition_info(n, rank, nranks)
        A = sp.diags(
            [-0.2 * np.ones(n - 1), 2 * np.ones(n), -0.2 * np.ones(n - 1)],
            [-1, 0, 1],
            format="lil",
        )
        A[1, 0] = 0.0
        A = A.tocsr()
        A.eliminate_zeros()
        rows = A[lo:hi]
        A_local = jsp.BCSR(
            (
                jnp.asarray(rows.data),
                jnp.asarray(rows.indices, jnp.int64),
                jnp.asarray(rows.indptr, jnp.int32),
            ),
            shape=(hi - lo, n),
        )
        b = jnp.arange(lo + 1, hi + 1, dtype=jnp.float64)
        kwargs = dict(
            comm=comm,
            nglobal=n,
            partition_info=(lo, hi),
            solver="PBICGSTAB",
            preconditioner="JACOBI_L1",
            tolerance=1e-12,
            max_iters=200,
        )
        grad = jax.jit(
            jax.grad(lambda rhs: jnp.sum(jaxamg.solve(A_local, rhs, **kwargs)[0]))
        )
        dense = A.toarray()
        expected_x = np.linalg.solve(dense, np.arange(1, n + 1, dtype=float))[lo:hi]
        expected_grad = np.linalg.solve(dense.T, np.ones(n))[lo:hi]
        for _ in range(2):
            x = jaxamg.solve(A_local, b, **kwargs)[0]
            np.testing.assert_allclose(np.asarray(x), expected_x, rtol=1e-9)
            np.testing.assert_allclose(np.asarray(grad(b)), expected_grad, rtol=1e-9)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_diverged_caches_are_refused_on_every_rank(mpi_context):
    """A cache cleared on one rank only (so one rank misses where the others
    hit) makes every rank refuse the solve alike, instead of some ranks
    resetting up while others set up; clearing on every rank recovers the
    caches."""
    comm, rank, nranks = mpi_context
    grid = 16
    n = grid * grid
    A, lo, hi = poisson_matrix_distributed(grid, grid, rank, nranks)
    b = jnp.ones(hi - lo)
    kwargs = dict(comm=comm, nglobal=n, partition_info=(lo, hi), solver="PCG")
    jaxamg.solve(A, b, **kwargs)[0].block_until_ready()
    if rank == 0:
        jaxamg.clear_solver_cache()
    with pytest.raises(Exception, match="caches differ across ranks"):
        jaxamg.solve(A, b, **kwargs)[0].block_until_ready()
    comm.Barrier()
    jaxamg.clear_solver_cache()
    # The failed execution's ordered-effect token re-raises in every later
    # ordered call of this process (JAX's behaviour for any failed ordered
    # execution); reset it so the remaining tests start clean. Private API,
    # test only.
    from jax._src import dispatch

    dispatch.runtime_tokens.clear()
    x = jaxamg.solve(A, b, **kwargs)[0]
    assert np.all(np.isfinite(np.asarray(x)))


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_mixed_derivative_activity(mpi_context):
    """A parameter entering ``A`` on rank 0 and ``b`` on the other ranks: every
    rank differentiates the solve, with a symbolic-zero tangent for a
    different operand. The rule must not skip the SpMV (and its halo
    exchange) on the ranks where it is locally zero."""
    import scipy.sparse as sp

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        n = 8 * nranks
        lo, hi, _ = get_partition_info(n, rank, nranks)
        A = sp.diags(
            [-0.2 * np.ones(n - 1), 2 * np.ones(n), -0.2 * np.ones(n - 1)],
            [-1, 0, 1],
            format="csr",
        )
        rows = A[lo:hi]
        values = jnp.asarray(rows.data)
        indices = jnp.asarray(rows.indices, jnp.int64)
        indptr = jnp.asarray(rows.indptr, jnp.int32)
        b = jnp.arange(lo + 1, hi + 1, dtype=jnp.float64)
        kwargs = dict(
            comm=comm,
            nglobal=n,
            partition_info=(lo, hi),
            solver="PBICGSTAB",
            preconditioner="JACOBI_L1",
            tolerance=1e-12,
            max_iters=200,
        )

        def solve(t):
            vals = values * t if rank == 0 else values
            rhs = b if rank == 0 else b * t
            A_local = jsp.BCSR((vals, indices, indptr), shape=(hi - lo, n))
            return jaxamg.solve(A_local, rhs, **kwargs)[0]

        dense = A.toarray()
        b_global = np.arange(1, n + 1, dtype=float)
        x = np.linalg.solve(dense, b_global)
        owner0 = np.arange(n) < get_partition_info(n, 0, nranks)[1]
        dA = np.where(owner0[:, None], dense, 0.0)
        db = np.where(owner0, 0.0, b_global)
        dx = np.linalg.solve(dense, db - dA @ x)
        _, tangent = jax.jit(lambda t: jax.jvp(solve, (t,), (jnp.ones_like(t),)))(
            jnp.array(1.0)
        )
        np.testing.assert_allclose(np.asarray(tangent), dx[lo:hi], rtol=1e-9)
        grad = jax.jit(jax.grad(lambda t: jnp.sum(solve(t))))(jnp.array(1.0))
        np.testing.assert_allclose(comm.allreduce(float(grad)), np.sum(dx), rtol=1e-9)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("backend", ["host", "mpi4jax"])
def test_make_allgather_vector(mpi_context, backend):
    """Differentiable all-gather: forward equals a plain allgather, and the
    VJP is the adjoint slice (each rank keeps its own segment)."""
    comm, rank, nranks = mpi_context

    jax.config.update("jax_enable_x64", True)

    # n_global not divisible by nranks -> exercise uneven partitions.
    n_global = 23
    row_start, row_end, n_local = get_partition_info(n_global, rank, nranks)

    # Distinct local data on each rank.
    x_local = jnp.asarray(np.arange(row_start, row_end, dtype=np.float64) + 0.5 * rank)

    allgather = make_allgather_vector(
        comm, (row_start, row_end), n_global, backend=backend
    )

    # Forward equals a plain MPI allgather + concatenate.
    x_global = allgather(x_local)
    x_global_ref = np.concatenate(comm.allgather(np.asarray(x_local)))
    np.testing.assert_allclose(np.asarray(x_global), x_global_ref, rtol=1e-12)

    # Backward: the adjoint of an all-gather is this rank's slice of the global
    # cotangent.
    g_global = jnp.asarray(np.arange(n_global, dtype=np.float64) + 1.0)
    _, vjp_fn = jax.vjp(allgather, x_local)
    (g_local,) = vjp_fn(g_global)
    np.testing.assert_allclose(
        np.asarray(g_local), np.asarray(g_global)[row_start:row_end], rtol=1e-12
    )

    # Must work under jit(grad) of a scalar loss defined on the global vector --
    # the distributed-optimization use case. The loss is replicated on every
    # rank, so the VJP yields this rank's local contribution.
    target = jnp.asarray(np.arange(n_global, dtype=np.float64))

    def loss(x_loc):
        return jnp.sum((allgather(x_loc) - target) ** 2)

    g = jax.jit(jax.grad(loss))(x_local)
    expected = 2.0 * (np.asarray(x_global) - np.asarray(target))[row_start:row_end]
    np.testing.assert_allclose(np.asarray(g), expected, rtol=1e-10)

    jax.config.update("jax_enable_x64", False)


@pytest.mark.mpi(min_size=2)
def test_partition_operator(mpi_context):
    """partition_operator turns a global operator into this rank's row-local one,
    and materializing it reproduces exactly this rank's rows of the global matrix
    -- only the local (n_local, n_global) block is ever formed."""
    comm, rank, nranks = mpi_context

    jax.config.update("jax_enable_x64", True)

    # n_global not divisible by nranks -> exercise uneven partitions.
    n_global = 23
    rng = np.random.default_rng(0)

    # A concrete non-symmetric sparse global matrix and its matvec operator.
    A = rng.standard_normal((n_global, n_global))
    A[np.abs(A) < 1.0] = 0.0  # induce sparsity
    A[np.diag_indices(n_global)] = 5.0  # nonzero diagonal
    A_j = jnp.asarray(A)
    global_op = lambda x: A_j @ x

    local_op, row_start, row_end = partition_operator(global_op, n_global, rank, nranks)

    # Partition bounds agree with get_partition_info.
    rs_ref, re_ref, n_local = get_partition_info(n_global, rank, nranks)
    assert (row_start, row_end) == (rs_ref, re_ref)

    # The local operator is exactly the global operator sliced to this rank's rows.
    x = jnp.asarray(rng.standard_normal(n_global))
    np.testing.assert_allclose(
        np.asarray(local_op(x)),
        np.asarray(global_op(x))[row_start:row_end],
        rtol=1e-12,
    )

    # Materializing the local operator reproduces this rank's rows of A.
    from jaxamg.sparsity import (
        get_column_coloring,
        materialize_sparse_matrix,
        probe_sparsity_pattern,
    )

    shape = (n_local, n_global)
    rows, cols = probe_sparsity_pattern(local_op, shape)
    colors, n_colors = get_column_coloring(rows, cols, shape)
    A_local = materialize_sparse_matrix(local_op, shape, rows, cols, colors, n_colors)
    np.testing.assert_allclose(
        np.asarray(A_local.todense()), A[row_start:row_end, :], atol=1e-10
    )

    jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=3)
def test_mpi_subcommunicator(mpi_context):
    """The differentiable solve must run its backward collectives on the user's
    communicator, not MPI.COMM_WORLD.

    The solve runs on a subcommunicator without the last rank, which stays
    idle: a backward pass on COMM_WORLD would deadlock. The gradient matches
    finite differences.
    """
    from mpi4py import MPI

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)

    color = 0 if rank < nranks - 1 else MPI.UNDEFINED
    sub = comm.Split(color, key=rank)
    try:
        if sub != MPI.COMM_NULL:
            sub_rank, sub_size = sub.Get_rank(), sub.Get_size()
            n_global = 4 * sub_size
            b_local, _, _ = partition_vector(
                jnp.ones(n_global, jnp.float64), sub_rank, sub_size
            )

            def loss(theta):
                A, rs, re = tridiagonal_matrix_distributed(
                    n_global, sub_rank, sub_size, diagonal_value=theta
                )
                x, _ = jaxamg.solve(
                    A,
                    b_local,
                    comm=sub,
                    nglobal=n_global,
                    partition_info=(rs, re),
                    solver="CG",
                )
                return jnp.sum(x**2)

            theta = 5.0
            g_total = sub.allreduce(float(jax.grad(loss)(theta)), op=MPI.SUM)

            def total_loss(t):
                return sub.allreduce(float(loss(t)), op=MPI.SUM)

            eps = 1e-5
            g_fd = (total_loss(theta + eps) - total_loss(theta - eps)) / (2 * eps)
            np.testing.assert_allclose(g_total, g_fd, rtol=1e-4, atol=1e-8)
    finally:
        if sub != MPI.COMM_NULL:
            sub.Free()
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=3)
def test_mpi_multiple_communicators(mpi_context):
    """A process may perform AmgX solves on more than one communicator in the
    same run, and each must receive its own AmgX resources (keyed per
    communicator) rather than sharing the first communicator's. A COMM_WORLD
    solve is followed by a proper-subset subcommunicator solve (the last rank
    idle), with no finalize in between; both must succeed.
    """
    from mpi4py import MPI

    comm, rank, nranks = mpi_context
    config = {
        "solver": "PCG",
        "preconditioner": {"solver": "MULTICOLOR_DILU", "max_iters": 100},
    }

    def dist_solve(c, c_rank, c_size):
        n = 4 * c_size
        A, rs, re = tridiagonal_matrix_distributed(n, c_rank, c_size, 4.0)
        b, _, _ = partition_vector(jnp.ones(n), c_rank, c_size)
        _, info = jaxamg.solve(
            A, b, comm=c, nglobal=n, partition_info=(rs, re), config=config
        )
        return info

    # 1. Solve on COMM_WORLD -- creates the world communicator's resources.
    info_world = dist_solve(comm, rank, nranks)
    assert info_world["status"] == jaxamg.AMGXStatus.SUCCESS

    # 2. Solve on a proper-subset subcommunicator (last rank idle) -- must get its
    #    own resources rather than reusing the COMM_WORLD ones.
    color = 0 if rank < nranks - 1 else MPI.UNDEFINED
    sub = comm.Split(color, key=rank)
    try:
        if sub != MPI.COMM_NULL:
            info_sub = dist_solve(sub, sub.Get_rank(), sub.Get_size())
            assert info_sub["status"] == jaxamg.AMGXStatus.SUCCESS
    finally:
        if sub != MPI.COMM_NULL:
            sub.Free()


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("grid_size", [16, 17])
def test_mpi_amg_preconditioner(mpi_context, grid_size):
    """Distributed solve with the classical-AMG preconditioner.

    Exercises contiguous partition offsets, 32-bit global columns and the
    two-ring halo needed by classical AMG, with equal (16) and unequal (17)
    row partitions. Each case is one cold solve.
    """
    comm, rank, nranks = mpi_context

    n = grid_size**2

    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )
    b_global = rhs_linear(n)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    x_local, info = jaxamg.solve(
        A_local,
        b_local,
        comm=comm,
        nglobal=n,
        partition_info=(row_start, row_end),
        solver="PCG",
        preconditioner={"solver": "AMG"},
        tolerance=1e-8,
        max_iters=200,
    )
    x = gather_vector(x_local, comm, root=0)

    assert info["status"] == jaxamg.AMGXStatus.SUCCESS
    if rank == 0:
        A_global = poisson_matrix(grid_size)
        # float32 AMG: residual plateaus near single precision, so 1e-4.
        np.testing.assert_allclose(A_global @ x, b_global, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_repeated_solve_warm_cache(mpi_context):
    """Repeated distributed solves of the same sparsity pattern reuse the cached
    per-communicator matrix structure and solver (the warm path:
    ``AMGX_matrix_replace_coefficients`` + ``AMGX_solver_resetup`` over cache-owned
    structure buffers). Two invariants:

    1. Solving the identical system three times returns the same correct solution
       every time (the warm path must be deterministic; no cross-solve drift).
    2. Solving a value-scaled system with the same pattern (a cache hit) must
       install the new coefficients, so 2A x = b gives x scaled by 1/2 -- not a
       silent reuse of the previous matrix.

    Uses a non-AMG preconditioner and a small matrix, so it exercises the JAX
    warm-path logic without depending on any AmgX-internal behavior.
    """
    import jax.experimental.sparse as jsp

    comm, rank, nranks = mpi_context

    grid_size = 16
    n = grid_size**2
    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )
    b_global = rhs_linear(n)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    solve_kwargs = dict(
        comm=comm,
        nglobal=n,
        partition_info=(row_start, row_end),
        solver="PCG",
        preconditioner={"solver": "MULTICOLOR_DILU", "max_iters": 50},
        tolerance=1e-8,
        max_iters=300,
    )

    # (1) Identical system solved three times -> warm-path (cache-hit) reuse must
    #     be correct and deterministic across repeats.
    solutions = []
    for _ in range(3):
        x_local, info = jaxamg.solve(A_local, b_local, **solve_kwargs)
        assert info["status"] == jaxamg.AMGXStatus.SUCCESS
        solutions.append(gather_vector(x_local, comm, root=0))

    # (2) Same pattern, scaled values (still a cache hit) -> replace_coefficients
    #     must install the new values, so the solution scales by 1/2.
    A_scaled = jsp.BCSR(
        (A_local.data * 2.0, A_local.indices, A_local.indptr), shape=A_local.shape
    )
    x_local, info = jaxamg.solve(A_scaled, b_local, **solve_kwargs)
    assert info["status"] == jaxamg.AMGXStatus.SUCCESS
    x_scaled = gather_vector(x_local, comm, root=0)

    if rank == 0:
        A_global = poisson_matrix(grid_size)
        # float32 residuals plateau near single precision, so 1e-4.
        for x in solutions:
            np.testing.assert_allclose(A_global @ x, b_global, atol=1e-4)
        # No warm-path drift: repeats agree far tighter than any real drift
        # (the corruption this guards against changes the solution by O(1)).
        np.testing.assert_allclose(solutions[1], solutions[0], atol=1e-5)
        np.testing.assert_allclose(solutions[2], solutions[0], atol=1e-5)
        # New coefficients really took effect: (2A) x = b  =>  A x = b / 2, and
        # x = x0 / 2 rather than a silent reuse of the first matrix.
        np.testing.assert_allclose(A_global @ x_scaled, 0.5 * b_global, atol=1e-4)
        np.testing.assert_allclose(x_scaled, 0.5 * solutions[0], atol=1e-4)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_residual_history(mpi_context):
    """The residual history is the global convergence curve on every rank."""
    comm, rank, nranks = mpi_context

    grid_size = 16
    n = grid_size**2
    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )
    b_global = rhs_linear(n)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    _, info = jaxamg.solve(
        A_local,
        b_local,
        comm=comm,
        nglobal=n,
        partition_info=(row_start, row_end),
    )

    assert info["status"] == jaxamg.AMGXStatus.SUCCESS
    history = np.asarray(info["residual_history"])
    assert history.shape == (info["iterations"] + 1,)
    assert np.isfinite(history).all()
    np.testing.assert_allclose(history[-1], info["residual"], rtol=1e-6)

    # Entry 0 is the initial GLOBAL residual norm, and the monitored norm is a
    # global reduction, so every rank must see the identical curve.
    np.testing.assert_allclose(
        history[0], np.linalg.norm(np.asarray(b_global)), rtol=1e-5
    )
    all_hist = comm.allgather(history)
    for other in all_hist[1:]:
        np.testing.assert_array_equal(other, all_hist[0])


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_initial_guess(mpi_context):
    """Warm-starting from a previous solution cuts iterations in MPI mode."""
    comm, rank, nranks = mpi_context

    grid_size = 16
    n = grid_size**2
    A_local, row_start, row_end = poisson_matrix_distributed(
        grid_size, grid_size, rank, nranks
    )
    b_global = rhs_linear(n)
    b_local, _, _ = partition_vector(b_global, rank, nranks)

    solve_kwargs = dict(comm=comm, nglobal=n, partition_info=(row_start, row_end))
    x_star, info_ref = jaxamg.solve(A_local, b_local, **solve_kwargs)
    assert info_ref["status"] == jaxamg.AMGXStatus.SUCCESS

    # ABSOLUTE convergence so the warm start lowers the bar instead of
    # tightening it (RELATIVE_INI is relative to the initial residual).
    abs_kwargs = dict(solve_kwargs, convergence="ABSOLUTE", tolerance=1e-4)
    _, cold = jaxamg.solve(A_local, b_local, **abs_kwargs)
    x_warm, warm = jaxamg.solve(A_local, b_local, x0=x_star, **abs_kwargs)

    assert warm["status"] == jaxamg.AMGXStatus.SUCCESS
    assert warm["iterations"] < cold["iterations"]

    # The warm-started solve still lands on the reference solution.
    x_warm_g = gather_vector(x_warm, comm, root=0)
    x_star_g = gather_vector(x_star, comm, root=0)
    if rank == 0:
        np.testing.assert_allclose(
            np.asarray(x_warm_g), np.asarray(x_star_g), atol=1e-3
        )


def _partition_block_aligned(A_sp, b_global, rank, nranks, block_dim):
    """Row-partition a scipy CSR system on block boundaries.

    The naive row partition can split a block across two ranks (e.g. 512 rows
    over 3 ranks -> 171/171/170), which the block solver cannot handle;
    partition whole blocks instead.
    """
    import jax.experimental.sparse as jsp

    n_blocks = A_sp.shape[0] // block_dim
    blk_start, blk_end, _ = get_partition_info(n_blocks, rank, nranks)
    row_start, row_end = blk_start * block_dim, blk_end * block_dim
    A_loc = A_sp[row_start:row_end, :]
    A_local = jsp.BCSR(
        (
            jnp.asarray(A_loc.data.astype(np.float32)),
            jnp.asarray(A_loc.indices),
            jnp.asarray(A_loc.indptr),
        ),
        shape=A_loc.shape,
    )
    b_local = jnp.asarray(b_global[row_start:row_end])
    return A_local, b_local, row_start, row_end


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_block_solve(mpi_context):
    """Distributed block solve (block_dim=2) of a coupled kron system."""
    import scipy.sparse
    import scipy.sparse.linalg as spla

    comm, rank, nranks = mpi_context

    from jaxamg.utils import to_scipy

    M = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    A_sp = scipy.sparse.kron(to_scipy(poisson_matrix(16)), M).tocsr()
    n = A_sp.shape[0]
    b_global = np.linspace(0.5, 1.5, n).astype(np.float32)

    A_local, b_local, row_start, row_end = _partition_block_aligned(
        A_sp, b_global, rank, nranks, block_dim=2
    )

    # Default block config (aggregation AMG) on the distributed system.
    x_local, info = jaxamg.solve(
        A_local,
        b_local,
        comm=comm,
        nglobal=n,
        partition_info=(row_start, row_end),
        block_dim=2,
    )
    x = gather_vector(x_local, comm, root=0)

    assert info["status"] == jaxamg.AMGXStatus.SUCCESS
    if rank == 0:
        x_ref = spla.spsolve(A_sp.tocsc().astype(np.float64), b_global)
        np.testing.assert_allclose(np.asarray(x), x_ref, rtol=1e-4, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_block_gradients(mpi_context):
    """Distributed block VJP (incl. distributed transpose) vs scipy adjoint."""
    import jax.experimental.sparse as jsp
    import scipy.sparse
    import scipy.sparse.linalg as spla

    comm, rank, nranks = mpi_context

    from jaxamg.utils import to_scipy

    M = np.array([[3.0, 1.0], [0.5, 2.0]], dtype=np.float32)  # nonsymmetric
    A_sp = scipy.sparse.kron(to_scipy(poisson_matrix(12, skew=0.7)), M).tocsr()
    n = A_sp.shape[0]
    b_global = np.linspace(0.5, 1.5, n).astype(np.float32)

    A_local, b_local, row_start, row_end = _partition_block_aligned(
        A_sp, b_global, rank, nranks, block_dim=2
    )

    def loss(vals, rhs):
        A_i = jsp.BCSR((vals, A_local.indices, A_local.indptr), shape=A_local.shape)
        x_l, _ = jaxamg.solve(
            A_i,
            rhs,
            comm=comm,
            nglobal=n,
            partition_info=(row_start, row_end),
            block_dim=2,
            solver="FGMRES",
            tolerance=1e-8,
            max_iters=300,
        )
        return jnp.sum(x_l * x_l)

    g_vals, g_b = jax.grad(loss, argnums=(0, 1))(A_local.data, b_local)

    # Reference: global loss is sum over ranks; each rank's cotangent is its
    # local 2x, so lambda solves A^T lambda = 2x (globally).
    A64 = A_sp.tocsc().astype(np.float64)
    x_ref = spla.spsolve(A64, b_global)
    lam = spla.spsolve(A64.T, 2.0 * x_ref)
    rows_l = np.repeat(
        np.arange(row_start, row_end), np.diff(np.asarray(A_local.indptr))
    )
    g_vals_ref = -lam[rows_l] * x_ref[np.asarray(A_local.indices)]
    g_b_ref = lam[row_start:row_end]

    np.testing.assert_allclose(
        np.asarray(g_vals), g_vals_ref, atol=1e-3 * np.max(np.abs(g_vals_ref))
    )
    np.testing.assert_allclose(
        np.asarray(g_b), g_b_ref, atol=1e-3 * np.max(np.abs(g_b_ref))
    )


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_nullspace(mpi_context):
    """Singular nonsymmetric matrix (volume-normalized finite-volume Poisson on
    a stretched grid) in MPI mode: `nullspace`/`transpose_nullspace` with
    global reductions, eager and jitted (cached metadata + bases attached to A).
    """
    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        from jaxamg.matrices import poisson_matrix_stretched
        from jaxamg.utils import to_scipy

        A_global, V_global = poisson_matrix_stretched(24, 16, 1.08, dtype=jnp.float64)
        n = A_global.shape[0]
        V_np = np.asarray(V_global)
        rng = np.random.default_rng(0)
        b_global = rng.standard_normal(n)
        b_global -= (V_np @ b_global) / V_np.sum()  # Σ V_i b_i = 0
        w_global = rng.standard_normal(n) + 0.5  # Σ w ≠ 0

        A_local, row_start, row_end = partition_csr_matrix(A_global, rank, nranks)
        rows = slice(row_start, row_end)
        V_local = jnp.asarray(V_np[rows])
        b_local = jnp.asarray(b_global[rows])
        w_local = jnp.asarray(w_global[rows])
        cfg = {"tolerance": 1e-10, "max_iters": 300}

        def solve_local(b_):
            return jaxamg.solve(
                A_local,
                b_,
                comm=comm,
                nglobal=n,
                partition_info=(row_start, row_end),
                nullspace="constant",
                transpose_nullspace=V_local,
                **cfg,
            )

        x_local, info = solve_local(b_local)
        assert info["status"] == jaxamg.AMGXStatus.SUCCESS
        assert info["rhs_inconsistency"] < 1e-12
        # Local loss w_local·x_local: summed over ranks it is the global w·x,
        # so each rank's gradient is its slice of the global one.
        g_local = jax.grad(lambda b_: jnp.dot(w_local, solve_local(b_)[0]))(b_local)

        # Jitted path: cached MPI metadata and null-space bases attached to A.
        mpi_cache = jaxamg.cache_mpi_metadata(
            cfg, comm, n, (row_start, row_end), A_local, singular=True
        )
        A_cached = jaxamg.with_cache(
            A_local, mpi=mpi_cache, nullspace="constant", transpose_nullspace=V_local
        )
        g_jit = jax.jit(
            jax.grad(lambda b_: jnp.dot(w_local, jaxamg.solve(A_cached, b_)[0]))
        )(b_local)

        x = gather_vector(x_local, comm)
        g = gather_vector(g_local, comm)
        g2 = gather_vector(g_jit, comm)
        if rank == 0:
            A_dense = to_scipy(A_global).toarray().astype(np.float64)
            x = np.asarray(x)
            assert abs(x.mean()) < 1e-10 * np.linalg.norm(x)
            assert np.linalg.norm(A_dense @ x - b_global) < 1e-7 * np.linalg.norm(
                b_global
            )
            g_ref = np.linalg.pinv(A_dense).T @ w_global
            atol = 1e-8 * np.linalg.norm(g_ref)
            np.testing.assert_allclose(np.asarray(g), g_ref, rtol=1e-6, atol=atol)
            np.testing.assert_allclose(np.asarray(g2), g_ref, rtol=1e-6, atol=atol)
    finally:
        jax.config.update("jax_enable_x64", False)


def _disconnected_system(normalize):
    """Three stretched grids of unequal size as one singular matrix (the
    first spans both ranks of a two-rank row partition): its labels, and the
    volume vectors V (null(Aᵀ) of the normalized form) per part."""
    import scipy.sparse as sp

    from jaxamg.matrices import poisson_matrix_stretched
    from jaxamg.utils import to_scipy

    parts = [
        poisson_matrix_stretched(nx, ny, r, normalize=normalize, dtype=jnp.float64)
        for nx, ny, r in ((14, 10, 1.06), (10, 8, 1.10), (6, 5, 1.0))
    ]
    A = sp.block_diag([to_scipy(a) for a, _ in parts], format="csr")
    labels = np.concatenate([np.full(v.shape[0], i) for i, (_, v) in enumerate(parts)])
    V = np.concatenate([np.asarray(v) for _, v in parts])
    return A, labels, V


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("reduction", ["all-reduce", "caller"])
def test_mpi_labels(mpi_context, reduction):
    """Constants and V per component (nonsymmetric A = D⁻¹L) on a domain
    whose components span ranks: global labels with the all-reduce, or each
    rank's own numbering with the caller's reduction, against the
    pseudoinverse (the forward, and the gradient eager and jitted)."""
    from jaxamg.nullspace import make_mpi_reduce_sum

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        A_global, labels_global, V_global = _disconnected_system(normalize=True)
        n, count = A_global.shape[0], 3
        rng = np.random.default_rng(0)
        b_global = rng.standard_normal(n)
        w_global = rng.standard_normal(n) + 0.5
        A_local, row_start, row_end = partition_csr_matrix(A_global, rank, nranks)
        rows = slice(row_start, row_end)
        labels = labels_global[rows]
        declared = dict(
            nullspace="constant", transpose_nullspace=jnp.asarray(V_global[rows])
        )
        if reduction == "all-reduce":
            declared["labels"] = (count, labels)
        else:
            # This rank numbers the components its own way (a rotation by its
            # rank); the caller's reduction maps them to the global ones, sums
            # over the ranks (a LinearMap), and maps the totals back.
            local_of = (np.arange(count) + rank) % count  # global label -> slot
            global_of = np.argsort(local_of)  # slot -> global label
            reduce_sum = make_mpi_reduce_sum(comm)

            def label_sum(sums):
                return reduce_sum(sums[local_of])[global_of]

            declared["labels"] = (count, local_of[labels])
            declared["label_sum"] = label_sum
        b_local = jnp.asarray(b_global[rows])
        w_local = jnp.asarray(w_global[rows])
        cfg = {"tolerance": 1e-10, "max_iters": 300}

        def solve_local(b_):
            return jaxamg.solve(
                A_local,
                b_,
                comm=comm,
                nglobal=n,
                partition_info=(row_start, row_end),
                **declared,
                **cfg,
            )

        x_local, info = solve_local(b_local)
        assert info["status"] == jaxamg.AMGXStatus.SUCCESS
        g_local = jax.grad(lambda b_: jnp.dot(w_local, solve_local(b_)[0]))(b_local)
        mpi_cache = jaxamg.cache_mpi_metadata(
            cfg, comm, n, (row_start, row_end), A_local, singular=True
        )
        A_cached = jaxamg.with_cache(A_local, mpi=mpi_cache, **declared)
        g_jit = jax.jit(
            jax.grad(lambda b_: jnp.dot(w_local, jaxamg.solve(A_cached, b_)[0]))
        )(b_local)

        x = np.asarray(gather_vector(x_local, comm))
        g = np.asarray(gather_vector(g_local, comm))
        g2 = np.asarray(gather_vector(g_jit, comm))
        if rank == 0:
            pinv = np.linalg.pinv(A_global.toarray())
            consistent = b_global.copy()
            for label in range(count):
                on = labels_global == label
                V = V_global[on]
                consistent[on] -= V * (V @ b_global[on]) / (V @ V)
            np.testing.assert_allclose(
                x, pinv @ consistent, rtol=1e-6, atol=1e-8 * np.linalg.norm(x)
            )
            g_ref = pinv.T @ w_global
            atol = 1e-8 * np.linalg.norm(g_ref)
            np.testing.assert_allclose(g, g_ref, rtol=1e-6, atol=atol)
            np.testing.assert_allclose(g2, g_ref, rtol=1e-6, atol=atol)
    finally:
        jax.config.update("jax_enable_x64", False)


def _variable_coefficient_operator(grid, seed=0):
    """A float64-sensitive 2D diffusion operator whose arithmetic follows its
    input dtype, and its dense float64 matrix."""
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    k = jnp.asarray(np.exp(0.3 * rng.standard_normal((grid, grid))))
    kx, ky = 0.5 * (k[1:, :] + k[:-1, :]), 0.5 * (k[:, 1:] + k[:, :-1])

    def op(x):
        u = x.reshape(grid, grid)
        fx = kx.astype(x.dtype) * (u[1:, :] - u[:-1, :])
        fy = ky.astype(x.dtype) * (u[:, 1:] - u[:, :-1])
        y = jnp.zeros((grid, grid), x.dtype)
        y = (
            y.at[1:, :]
            .add(-fx)
            .at[:-1, :]
            .add(fx)
            .at[:, 1:]
            .add(-fy)
            .at[:, :-1]
            .add(fy)
        )
        return (0.37 * u - y).reshape(-1)

    n = grid * grid
    dense = np.asarray(
        jax.vmap(op, in_axes=1, out_axes=1)(jnp.eye(n, dtype=jnp.float64))
    )
    return op, dense


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_operator_float64_precision(mpi_context):
    """A float64 MPI solve through a rank-local operator is as accurate as the
    float64 matrix."""
    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        grid = 16
        n = grid * grid
        op, dense = _variable_coefficient_operator(grid)
        local_op, start, end = partition_operator(op, n, rank, nranks)
        shape = (end - start, n)
        local_op = jaxamg.with_cache(
            local_op, coloring=jaxamg.cache_coloring(local_op, shape)
        )
        b = np.random.default_rng(1).standard_normal(n)
        reference = np.linalg.solve(dense, b)
        config = {
            "solver": "PCG",
            "preconditioner": {"solver": "AMG", "max_iters": 1},
            "tolerance": 1e-13,
            "max_iters": 400,
        }
        x_local, _ = jaxamg.solve(
            local_op,
            jnp.asarray(b[start:end]),
            comm=comm,
            nglobal=n,
            partition_info=(start, end),
            config=config,
        )
        x = np.concatenate(comm.allgather(np.asarray(x_local)))
        assert np.linalg.norm(x - reference) / np.linalg.norm(reference) < 1e-10
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_implicit_derivatives_all_orders(mpi_context):
    """Pure MPI on the implicit core: forward, reverse and second-order
    derivatives match a dense float64 reference. The objective is the sum of the
    ranks' local terms, so a replicated scalar's derivative is the sum over ranks
    of each rank's result (the pure-MPI ownership convention)."""
    import jax.experimental.sparse as jsp
    import scipy.sparse
    from mpi4py import MPI

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        grid = 10
        n = grid * grid
        A_global = scipy.sparse.csr_matrix(
            np.asarray(poisson_matrix(grid, skew=2.0).todense(), dtype=np.float64)
        )
        start, end, _ = get_partition_info(n, rank, nranks)
        rows = A_global[start:end]
        rows.sort_indices()
        indices = jnp.asarray(rows.indices, jnp.int64)
        indptr = jnp.asarray(rows.indptr, jnp.int32)
        data = jnp.asarray(rows.data)
        g = np.random.default_rng(3).standard_normal(rows.nnz)
        b_local = jnp.asarray(np.random.default_rng(1).standard_normal(n)[start:end])
        w_local = jnp.asarray(np.random.default_rng(2).standard_normal(n)[start:end])
        config = {
            # A tiny distributed system: an AMG hierarchy here fails inside
            # AmgX ("CUDA kernel launch error"), so a Jacobi-preconditioned
            # BiCGSTAB, as in the other sharded tests.
            "solver": "PBICGSTAB",
            "preconditioner": {"solver": "JACOBI_L1"},
            "tolerance": 1e-14,
            "max_iters": 1000,
            "communicator": "MPI_DIRECT",
        }

        def local(t):
            values = data * (1 + 0.1 * t * jnp.asarray(g))
            A = jsp.BCSR((values, indices, indptr), shape=rows.shape)
            x, _ = jaxamg.solve(
                A,
                b_local * (1 + t),
                comm=comm,
                nglobal=n,
                partition_info=(start, end),
                config=config,
            )
            return w_local @ x

        # Dense reference: the same perturbation on every rank's rows.
        all_g = comm.allgather(g)
        g_global = np.concatenate(all_g)
        b_global = np.concatenate(comm.allgather(np.asarray(b_local)))
        w_global = np.concatenate(comm.allgather(np.asarray(w_local)))

        def dense(t):
            A = A_global.copy()
            A.data = A.data * (1 + 0.1 * t * g_global)
            return w_global @ np.linalg.solve(A.toarray(), b_global * (1 + t))

        t0, h = 0.3, 1e-4
        reference = {
            "first": (dense(t0 + h) - dense(t0 - h)) / (2 * h),
            "second": (dense(t0 + h) - 2 * dense(t0) + dense(t0 - h)) / h**2,
        }
        total = lambda value: comm.allreduce(float(value), op=MPI.SUM)
        results = {
            "reverse": total(jax.grad(local)(t0)),
            "forward": total(jax.jacfwd(local)(t0)),
            "RR": total(jax.grad(jax.grad(local))(t0)),
            "FR": total(jax.jacfwd(jax.grad(local))(t0)),
            "jit reverse": total(jax.jit(jax.grad(local))(t0)),
        }
        for name, value in results.items():
            key = "second" if name in ("RR", "FR") else "first"
            np.testing.assert_allclose(value, reference[key], rtol=1e-5, err_msg=name)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_singular_solve_forward_mode(mpi_context):
    """Forward mode (and its composition with reverse) through a singular MPI
    solve with a declared null space: the projections' global sums are linear
    maps with summed transposes, not reverse-only rules."""
    import scipy.sparse as sp
    from mpi4py import MPI

    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        n = 8 * nranks
        lo, hi, n_local = get_partition_info(n, rank, nranks)
        L = sp.diags(
            [-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="lil"
        )
        L[0, n - 1] = L[n - 1, 0] = -1.0
        rows = L.tocsr()[lo:hi]
        values = jnp.asarray(rows.data)
        structure = (
            jnp.asarray(rows.indices, jnp.int64),
            jnp.asarray(rows.indptr, jnp.int32),
        )
        b0 = jnp.asarray(np.cos(2 * np.pi * np.arange(lo, hi) / n))
        kwargs = dict(
            comm=comm,
            nglobal=n,
            partition_info=(lo, hi),
            nullspace="constant",
            transpose_nullspace="constant",
            solver="PCG",
            preconditioner="JACOBI_L1",
            tolerance=1e-13,
            max_iters=500,
        )

        def local_loss(t):
            A = jsp.BCSR((values * (1 + t), *structure), shape=(n_local, n))
            x = jaxamg.solve(A, b0 * (1 + t**2), **kwargs)[0]
            return jnp.sum(x * jnp.arange(lo, hi))

        def total(t):
            return comm.allreduce(float(local_loss(t)), op=MPI.SUM)

        t = 0.3
        forward = comm.allreduce(
            float(jax.jvp(local_loss, (t,), (1.0,))[1]), op=MPI.SUM
        )
        reverse = comm.allreduce(float(jax.grad(local_loss)(t)), op=MPI.SUM)
        eps = 1e-5
        fd = (total(t + eps) - total(t - eps)) / (2 * eps)
        np.testing.assert_allclose(forward, fd, rtol=1e-6)
        np.testing.assert_allclose(reverse, forward, rtol=1e-9)
        second = comm.allreduce(float(jax.jacfwd(jax.grad(local_loss))(t)), op=MPI.SUM)
        fd2 = (total(t + 1e-3) - 2 * total(t) + total(t - 1e-3)) / 1e-6
        np.testing.assert_allclose(second, fd2, rtol=1e-4)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_basis_aliasing_differs_across_ranks(mpi_context):
    """Rank 0 passes one array as both null spaces, the others a copy: the
    ranks make the same collective calls (eagerly and jitted)."""
    comm, rank, nranks = mpi_context
    grid = 16
    n = grid * grid
    L, lo, hi = poisson_matrix_distributed(grid, grid, rank, nranks)
    b = jnp.asarray(np.cos(np.arange(lo, hi)))
    ones = jnp.ones(hi - lo)
    left = ones if rank == 0 else jnp.array(ones)
    kwargs = dict(
        comm=comm,
        nglobal=n,
        partition_info=(lo, hi),
        solver="PCG",
        nullspace=ones,
        transpose_nullspace=left,
    )
    x = jaxamg.solve(L, b, **kwargs)[0]
    # Inside jit a pure-MPI solve takes its metadata from the cache.
    cached = jaxamg.with_cache(
        L,
        mpi=jaxamg.cache_mpi_metadata({"solver": "PCG"}, comm, n, (lo, hi), L),
    )
    bases = dict(nullspace=ones, transpose_nullspace=left)
    y = jax.jit(lambda r: jaxamg.solve(cached, r, **bases)[0])(b)
    assert np.all(np.isfinite(np.asarray(x))) and np.all(np.isfinite(np.asarray(y)))
    # The two call paths agree to the solver's tolerance.
    np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=1e-3, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.mpi(min_size=2)
def test_mpi_halo_operator(mpi_context):
    """A halo-form operator fn(x_local, x_ghost), materialized per rank over
    its owned plus ghost columns, gives the solution and parameter gradient of
    the same local matrix assembled directly."""
    comm, rank, nranks = mpi_context
    jax.config.update("jax_enable_x64", True)
    try:
        g = 12
        n = g * g
        r0, r1, n_local = get_partition_info(n, rank, nranks)
        lo, hi = max(0, r0 - g), min(n, r1 + g)
        ghost_ids = np.array(
            [c for c in range(lo, hi) if c < r0 or c >= r1], dtype=np.int64
        )
        n_below = int(np.sum(ghost_ids < r0))
        cells = np.arange(r0, r1)
        config = {
            "solver": "PBICGSTAB",
            "preconditioner": {"solver": "JACOBI_L1"},
            "tolerance": 1e-13,
            "max_iters": 1000,
        }

        def fn(theta):
            def apply(x_local, x_ghost):
                ext = jnp.concatenate(
                    [x_ghost[:n_below], x_local, x_ghost[n_below:]]
                )  # global cells lo .. hi-1
                at = lambda c: ext[c - lo]  # noqa: E731
                y = (4.0 + theta) * x_local
                col = cells % g
                y = y - jnp.where(col > 0, at(np.maximum(cells - 1, lo)), 0.0)
                y = y - jnp.where(col < g - 1, at(np.minimum(cells + 1, hi - 1)), 0.0)
                y = y - jnp.where(cells >= g, at(np.maximum(cells - g, lo)), 0.0)
                y = y - jnp.where(cells < n - g, at(np.minimum(cells + g, hi - 1)), 0.0)
                return y

            return apply

        def direct(theta):
            rows, cols, vals = [], [], []
            for k, c in enumerate(cells):
                entries = [(c, None)]
                if c % g > 0:
                    entries.append((c - 1, -1.0))
                if c % g < g - 1:
                    entries.append((c + 1, -1.0))
                if c >= g:
                    entries.append((c - g, -1.0))
                if c < n - g:
                    entries.append((c + g, -1.0))
                for col, v in sorted(entries):
                    rows.append(k)
                    cols.append(col)
                    vals.append(v)
            rows, cols = np.asarray(rows), np.asarray(cols)
            is_diag = cols == cells[rows]
            data = jnp.where(
                jnp.asarray(is_diag),
                4.0 + theta[rows],
                jnp.asarray([0.0 if v is None else v for v in vals]),
            )
            indptr = np.concatenate(
                ([0], np.cumsum(np.bincount(rows, minlength=n_local)))
            )
            return jsp.BCSR(
                (data, jnp.asarray(cols, jnp.int64), jnp.asarray(indptr, jnp.int32)),
                shape=(n_local, n),
            )

        b = jnp.asarray(np.random.default_rng(rank).standard_normal(n_local))
        theta0 = jnp.asarray(0.1 + 0.01 * np.arange(r0, r1, dtype=np.float64))
        kw = dict(comm=comm, nglobal=n, partition_info=(r0, r1), config=config)

        def loss(theta, make):
            A = make(theta)
            return jnp.sum(jaxamg.solve(A, b, **kw)[0] ** 2)

        # Discovered once, eagerly; per-step operators reuse the colouring.
        base = jaxamg.halo_operator(fn(theta0), n_local=n_local, ghost_ids=ghost_ids)
        x_halo = jaxamg.solve(base, b, **kw)[0]
        halo = lambda t: base.with_fn(fn(t))  # noqa: E731
        x_direct = jaxamg.solve(direct(theta0), b, **kw)[0]
        np.testing.assert_allclose(x_halo, x_direct, rtol=1e-12, atol=1e-14)
        g_halo = jax.grad(loss)(theta0, halo)
        g_direct = jax.grad(loss)(theta0, direct)
        np.testing.assert_allclose(g_halo, g_direct, rtol=1e-10, atol=1e-14)
    finally:
        jax.config.update("jax_enable_x64", False)
