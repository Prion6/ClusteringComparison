"""Fit one host at a time and restore integer predictions to catalogue order."""

import random
from time import perf_counter
from contextlib import redirect_stdout
from io import StringIO

import hdbscan
import numpy as np
from astro_utils import los_vel
from astropy.stats import biweight_location
from kneed import KneeLocator
from my_data_manager import CENTRAL, NOISE
from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AffinityPropagation,
    AgglomerativeClustering,
    KMeans,
)
from sklearn.mixture import BayesianGaussianMixture
from sklearn.neighbors import NearestNeighbors

METHODS = (
    "BGMM",
    "DBSCAN",
    "HDBSCAN",
    "OPTICS",
    "K-means",
    "Agglomerative Clustering",
    "Affinity Propagation",
    "DS+",
    "CALSAGOS",
)
SHORT = dict(
    zip(
        METHODS,
        [
            "BGMM",
            "DBSCAN",
            "HDBSCAN",
            "OPTICS",
            "K-means",
            "AC",
            "AP",
            "DS+",
            "CALSAGOS",
        ],
    )
)


def partition(xy, method, seed):
    """Choose a cluster count by the elbow criterion and refit the partition.

    Parameters
    ----------
    xy : ndarray, shape (N, 2)
        Right ascension and declination in degrees.
    method : str
        K-means or Agglomerative Clustering.
    seed : int
        Random state for every K-means candidate and the final fit.

    Returns
    -------
    labels : ndarray, shape (N,)
        Cluster numbers in input order.

    Notes
    -----
    Search from one through floor(N / 10). K-means uses inertia. Ward uses the sum
    of unsquared distances to the fitted centroids. A missing knee selects one
    group.
    """
    ks = range(1, len(xy) // 10 + 1)
    scores = []

    for k in ks:
        if method == "K-means":
            model = KMeans(n_clusters=k, n_init="auto", random_state=seed).fit(xy)
            labels = model.labels_
            scores.append(model.inertia_)
        else:
            labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
                xy
            )
            # The original Ward selector sums unsquared centroid distances.
            groups = [xy[labels == i] for i in range(k)]
            scores.append(
                sum(np.linalg.norm(g - g.mean(axis=0), axis=1).sum() for g in groups)
            )

    k = KneeLocator(list(ks), scores, curve="convex", direction="decreasing").knee
    # Refit after selection so elapsed time includes both stages.
    if method == "K-means":
        return KMeans(n_clusters=k or 1, n_init="auto", random_state=seed).fit_predict(
            xy
        )
    return AgglomerativeClustering(n_clusters=k or 1, linkage="ward").fit_predict(xy)


def restore(ids, labels, n):
    """Undo a permutation returned by an astronomical algorithm.

    Parameters
    ----------
    ids : array_like, shape (N,)
        Original zero-based row numbers in returned order.
    labels : array_like, shape (N,)
        Group assignments paired with ids.
    n : int
        Expected number of galaxies.

    Returns
    -------
    ordered : ndarray, shape (N,)
        Integer labels indexed by original row number.

    Raises
    ------
    ValueError
        If the returned indices are not a permutation of range(n).
    """
    ids = np.asarray(ids, dtype=float)
    if not np.array_equal(np.sort(ids), np.arange(n)):
        raise ValueError("Invalid returned galaxy indices")
    result = np.empty(n, dtype=int)
    result[ids.astype(int)] = labels
    return result


def astronomical(host, method, seed, nsims):
    """Prepare physical inputs for DS+ or run the two CALSAGOS stages.

    Parameters
    ----------
    host : dict
        Record from host_arrays with degrees, redshifts, Mpc per degree and R200 in Mpc.
    method : str
        DS+ or CALSAGOS.
    seed : int
        Seed applied to both Python and NumPy process-wide random generators.
    nsims : int
        Number of Monte Carlo simulations per DS+ candidate.

    Returns
    -------
    labels : ndarray, shape (N,)
        Reordered native predictions. Noise is −1 and a designated central is −2.

    Notes
    -----
    DS+ uses projected kpc and rest-frame km/s. CLUMBERI members determine the
    CALSAGOS neighbour scale. LAGASU receives the full host and an angular R200. Its
    mixture fits use internal fixed random states.
    """
    from calsagos import clumberi, lagasu, utils
    from ds_plus.milaDS import DSp_groups

    ra, dec = host["xy"].T
    z = host["redshifts"]
    n = len(z)
    # DS+ draws normal velocities with NumPy and samples indices with Python.
    random.seed(seed)
    np.random.seed(seed)
    if method == "DS+":
        x, y = ((host["xy"] - host["center"]) * host["scale"] * 1000).T
        v = los_vel(z, host["z"])
        _, allocation, _ = DSp_groups(
            x, y, v, host["z"], nsims=nsims, Plim_P=1, Ng_jump=3, overlapping_groups=False
        )
        return restore(allocation[:, 0], allocation[:, 8], n)
    ids = np.arange(n)
    # Both mixture stages use this value as an exclusive component bound.
    cuts = n // 10
    members = clumberi.clumberi(ids, ra, dec, z, host["z"], *host["center"], cuts)
    distances = utils.calc_knn_galaxy_distance(members[1], members[2], 4)[0]
    eps = utils.best_eps_dbscan(np.arange(len(distances)), np.asarray(distances, float))
    # Only the neighbour scale comes from the member subset. Keep the full host here.
    output = lagasu.lagasu(
        ids,
        ra,
        dec,
        z,
        cuts,
        eps,
        4,
        "euclidean",
        "dbscan",
        *host["center"],
        host["z"],
        host["r200"] / host["scale"],
        "zspec",
    )
    # Corrected -1 includes both the central structure and DBSCAN noise.
    labels = np.where(
        output[5] == -1, NOISE, np.where(output[6] == -1, CENTRAL, output[6])
    )
    return restore(output[0], labels, n)


def fit(host, method, seed, nsims=1000):
    """Dispatch one host and one repetition to a supported method.

    Parameters
    ----------
    host : dict
        Host record from host_arrays. General methods use only xy in degrees.
    method : str
        One of the names in METHODS.
    seed : int
        Random state for methods accepting a seed.
    nsims : int, optional
        DS+ simulations per candidate. Other methods ignore this count.

    Returns
    -------
    labels : ndarray, shape (N,)
        Native group IDs aligned with the input galaxies.

    Raises
    ------
    ValueError
        If the method is unknown.
    """
    x = host["xy"]
    if method in ("DS+", "CALSAGOS"):
        with redirect_stdout(StringIO()):
            return astronomical(host, method, seed, nsims)
    if method in ("K-means", "Agglomerative Clustering"):
        return partition(x, method, seed)
    if method == "DBSCAN":
        # Query the training array explicitly to include self, matching min_samples.
        d = NearestNeighbors(n_neighbors=4).fit(x).kneighbors(x)[0][:, -1]
        model = DBSCAN(eps=float(biweight_location(d)), min_samples=4)
    elif method == "HDBSCAN":
        model = hdbscan.HDBSCAN(min_cluster_size=4, core_dist_n_jobs=1)
    elif method == "OPTICS":
        model = OPTICS(min_samples=4)
    elif method == "BGMM":
        model = BayesianGaussianMixture(
            n_components=len(x) // 10, max_iter=1000, random_state=seed
        )
    elif method == "Affinity Propagation":
        model = AffinityPropagation(random_state=seed)
    else:
        raise ValueError(method)
    return model.fit_predict(x)


def fit_host(job):
    """Run all repetitions for a host and record elapsed seconds.

    Parameters
    ----------
    job : tuple
        Host record, method name, repetition count, base seed and DS+ simulation count,
        in that order.

    Returns
    -------
    predictions : ndarray, shape (R, N)
        One row per repetition and one column per galaxy.
    seconds : list of float
        Wall time for each call to fit, including parameter selection.

    Notes
    -----
    The seed coordinates include the method position in METHODS. Reordering that
    tuple changes the streams. Worker scheduling does not enter seed derivation.
    Repeated partitions can be identical.
    """
    host, method, runs, seed, nsims = job
    predictions = []
    seconds = []
    for i in range(runs):
        # Use host identity rather than queue position to keep jobs reproducible.
        state = int(
            np.random.SeedSequence(
                [seed, host["id"], METHODS.index(method), i]
            ).generate_state(1)[0]
        )
        start = perf_counter()
        labels = fit(host, method, state, nsims)
        seconds.append(perf_counter() - start)
        if labels.shape != (len(host["xy"]),):
            raise ValueError((host["id"], method, i))
        predictions.append(labels)
    return np.stack(predictions), seconds
