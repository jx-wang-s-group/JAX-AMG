"""Peer discovery (``jaxamg.transport.sparse_exchange``), host-only under MPI:
``mpirun -n 4 pytest --only-mpi tests/test_sparse_exchange_mpi.py``."""

import time

import numpy as np
import pytest

# Fewer ranks do not expose a straggler taking the next exchange's messages.
pytestmark = pytest.mark.mpi(min_size=4)


class _LateBarrier:
    """A barrier request whose tests come late on odd ranks, as on a preempted
    rank: its peers have then left the exchange and begun the next one."""

    def __init__(self, request, rank):
        self.request, self.rank = request, rank

    def Test(self):
        if self.rank % 2:
            time.sleep(2e-4)
        return self.request.Test()


class _LateComm:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def Ibarrier(self):
        return _LateBarrier(self.inner.Ibarrier(), self.inner.Get_rank())


def test_back_to_back_exchanges_keep_their_messages(monkeypatch):
    """Each of many consecutive exchanges, over a graph that changes every
    round, returns exactly that round's messages, while odd ranks still probe
    an exchange their peers have left."""
    from mpi4py import MPI

    from jaxamg import transport

    real = transport.transport_comm
    monkeypatch.setattr(transport, "transport_comm", lambda c: _LateComm(real(c)))
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    for r in range(50):
        links = np.random.default_rng(r).random((size, size)) < 0.6
        np.fill_diagonal(links, False)  # links[s, d]: s sends to d this round
        got = transport.sparse_exchange(
            comm, {int(d): np.array([r, rank]) for d in np.flatnonzero(links[rank])}
        )
        assert set(got) == set(np.flatnonzero(links[:, rank]).tolist())
        assert all(v.tolist() == [r, s] for s, v in got.items())
