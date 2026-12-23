"""Parallelize independent hosts while limiting native numerical thread pools."""

from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits


def map_hosts(function, jobs, workers):
    """Apply a fitting function to host jobs in input order.

    Parameters
    ----------
    function : callable
        Accepts a single job. Parallel workers require a picklable callable.
    jobs : iterable
        One job per host, including all its repetitions.
    workers : int
        Positive process count. One executes in the calling process.

    Yields
    ------
    result : object
        One result per job in submission order.

    Notes
    -----
    Ordering preserves the alignment of concatenated labels with galaxy IDs. Chunks
    contain four host jobs. Native thread limits prevent each process from
    independently using all cores.
    """
    # Parallelism is across hosts. Keep native linear algebra single-threaded per worker.
    with threadpool_limits(limits=1):
        if workers == 1:
            yield from map(function, jobs)
        else:
            with ProcessPoolExecutor(workers, initializer=limit_threads) as pool:
                yield from pool.map(function, jobs, chunksize=4)


def limit_threads():
    """Limit supported native thread pools to one thread per worker.

    Returns
    -------
    None
        Changes the numerical libraries in the current process.
    """
    threadpool_limits(limits=1)
