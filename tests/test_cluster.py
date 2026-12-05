import numpy as np
import pytest

from src.cluster import GPUS_PER_SERVER, new_calendar, release, reserve, server_places


def test_a_server_that_does_not_exist_is_always_busy():
    busy = new_calendar([2, 1], n_hours=4)
    assert busy.shape == (2, 2, GPUS_PER_SERVER, 4)
    assert not busy[0].any() and not busy[1, 0].any()
    assert busy[1, 1].all()  # site 1 has only one server


def test_a_gpu_is_never_reserved_twice():
    busy = new_calendar([1], n_hours=10)
    reserve(busy, 0, 0, first_gpu=2, size=2, start=3, end=6)
    assert busy[0, 0, 2:4, 3:6].all() and busy.sum() == 6
    with pytest.raises(RuntimeError):
        reserve(busy, 0, 0, first_gpu=3, size=2, start=5, end=7)
    release(busy, 0, 0, first_gpu=2, size=2, start=3, end=6)
    assert not busy.any()


def test_a_unit_gets_gpus_next_to_each_other_on_one_server():
    busy = new_calendar([2], n_hours=10)
    reserve(busy, 0, 0, first_gpu=0, size=3, start=0, end=10)  # server 0: GPUs 3 to 7 are free
    reserve(busy, 0, 0, first_gpu=5, size=1, start=0, end=10)  # now 3, 4 and 6, 7 are free: 4 GPUs, but not in a row
    ok, first_gpu, joins, server_on, free = server_places(busy[0], start=2, reserve_h=3, run_h=2, size=4)
    assert list(ok) == [False, True]  # 4 GPUs are free on server 0, but they are not next to each other
    assert first_gpu[1] == 0 and not joins.any()
    assert list(free) == [4, 8]
    assert server_on[0].all() and not server_on[1].any()

    ok, first_gpu, *_ = server_places(busy[0], start=2, reserve_h=3, run_h=2, size=2)
    assert ok.all() and first_gpu[0] == 3  # the first gap of 2 GPUs on server 0


def test_a_gpu_must_be_free_for_all_reserved_hours():
    busy = new_calendar([1], n_hours=10)
    reserve(busy, 0, 0, first_gpu=0, size=8, start=5, end=6)
    assert server_places(busy[0], start=2, reserve_h=3, run_h=3, size=1)[0][0]       # hours 2, 3, 4
    assert not server_places(busy[0], start=2, reserve_h=4, run_h=3, size=1)[0][0]   # hour 5 is taken


def test_a_job_joins_a_batch_only_directly_next_to_it():
    busy = new_calendar([3], n_hours=10)
    reserve(busy, 0, 0, first_gpu=0, size=2, start=4, end=8)  # server 0: a batch on GPUs 0 and 1
    reserve(busy, 0, 1, first_gpu=2, size=2, start=4, end=8)  # server 1: a batch on GPUs 2 and 3 ...
    reserve(busy, 0, 1, first_gpu=4, size=4, start=0, end=8)  # ... and another job directly on its right
    batch_first, batch_end = np.array([0, 2, -1]), np.array([2, 4, -1])  # server 2 has no batch

    ok, first_gpu, joins, _, _ = server_places(busy[0], 4, 4, 4, 2, batch_first, batch_end)
    assert list(ok) == [True, True, True]
    assert list(joins) == [True, True, False]
    assert list(first_gpu) == [2, 0, 0]  # right of the batch; left of the batch; the first free place

    ok, _, joins, _, _ = server_places(busy[0], 4, 4, 4, 4, batch_first, batch_end)
    assert list(ok) == [True, False, True]  # server 1: no room for 4 GPUs next to the batch
