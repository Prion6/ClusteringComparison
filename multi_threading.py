"""Distribute independent hosts across processes and limit native threads."""

from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits


def map_hosts(function, jobs, workers):
    with threadpool_limits(limits=1):
        if workers == 1:
            yield from map(function, jobs)
        else:
            with ProcessPoolExecutor(workers, initializer=limit_threads) as pool:
                yield from pool.map(function, jobs, chunksize=4)


def limit_threads():
    threadpool_limits(limits=1)
