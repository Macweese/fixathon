"""The GPU servers of all sites: a calendar that says which GPU is reserved in which hour.

    busy[site, server, gpu, hour] = True   means: this GPU is reserved in this hour.

A site with fewer servers than the largest site gets extra servers in the table that are always busy.
They do not exist.

A unit (a batch of small jobs, or one multi-GPU job) always gets GPUs that are next to each other
on ONE server. `server_places` finds the servers that can take it. `best_place` in src/scheduler.py
then picks the server with Best-Fit.

ASSUMPTION: every server has 8 GPUs. The number of servers of a site comes from config/sites.csv.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GPUS_PER_SERVER = 8


def new_calendar(servers, n_hours: int) -> np.ndarray:
    """Return an empty calendar. `servers` is the number of servers at each site."""
    servers = np.asarray(servers, dtype=int)
    busy = np.zeros((len(servers), servers.max(), GPUS_PER_SERVER, n_hours), dtype=bool)
    busy[np.arange(servers.max()) >= servers[:, None]] = True  # servers that do not exist
    return busy


def server_places(busy_site: np.ndarray, start: int, reserve_h: int, run_h: int, size: int,
                  batch_first: np.ndarray | None = None, batch_end: np.ndarray | None = None):
    """Look at every server of one site: can it take a unit of `size` GPUs next to each other?

    The GPUs must be free from hour `start` for `reserve_h` hours. The unit runs for `run_h` hours.

    batch_first, batch_end: for each server, the GPUs of the batch of small jobs that starts on this
    server in the same hour (-1 = no such batch). A server has one batch for each start hour at most.
    So the unit must then sit directly next to that batch, and it joins it.

    Return five arrays with one value (or one row) for each server:
    ok          the unit fits on this server
    first_gpu   the first GPU that it gets
    joins       it joins the batch that starts there in the same hour
    server_on   [server, hour of the run]: another job keeps the server on in that hour
    free_gpus   number of GPUs that are free for the unit
    """
    free = ~busy_site[:, :, start:start + reserve_h].any(axis=2)   # [server, gpu]
    fits = sliding_window_view(free, size, axis=1).all(axis=2)     # [server, first gpu]
    ok, first_gpu = fits.any(axis=1), fits.argmax(axis=1)
    joins = np.zeros(len(free), dtype=bool)
    if batch_first is not None:
        has_batch, rows, last_place = batch_first >= 0, np.arange(len(free)), fits.shape[1] - 1
        right, left = batch_end, batch_first - size                # the place after the batch, and before it
        right_ok = has_batch & (right <= last_place) & fits[rows, np.clip(right, 0, last_place)]
        left_ok = has_batch & (left >= 0) & fits[rows, np.clip(left, 0, last_place)]
        joins = right_ok | left_ok
        first_gpu = np.where(right_ok, right, np.where(left_ok, left, first_gpu))
        ok = np.where(has_batch, joins, ok)
    server_on = busy_site[:, :, start:start + run_h].any(axis=1)   # [server, hour of the run]
    return ok, first_gpu, joins, server_on, free.sum(axis=1)


def reserve(busy: np.ndarray, site: int, server: int, first_gpu: int, size: int, start: int, end: int) -> None:
    """Reserve `size` GPUs in a row on one server, from hour `start` up to hour `end`. Never book a GPU twice."""
    block = busy[site, server, first_gpu:first_gpu + size, start:end]
    if block.any():
        raise RuntimeError(f"A GPU of server {server} at site {site} is already reserved in hours {start} to {end}")
    block[:] = True


def release(busy: np.ndarray, site: int, server: int, first_gpu: int, size: int, start: int, end: int) -> None:
    """Make `size` GPUs in a row free again, from hour `start` up to hour `end`."""
    busy[site, server, first_gpu:first_gpu + size, start:end] = False
