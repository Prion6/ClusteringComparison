"""Direct fits. All methods return one integer label per input row."""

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
    """Compute the knee on actual k values, including the upper bound."""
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
    """Both astronomical implementations can return rows in group order."""
    ids = np.asarray(ids, dtype=float)
    if not np.array_equal(np.sort(ids), np.arange(n)):
        raise ValueError("Invalid returned galaxy indices")
    result = np.empty(n, dtype=int)
    result[ids.astype(int)] = labels
    return result


def astronomical(host, method, seed, nsims):
    from calsagos import clumberi, lagasu, utils
    from ds_plus.milaDS import DSp_groups

    ra, dec = host["xy"].T
    z = host["redshifts"]
    n = len(z)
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
    cuts = n // 10
    members = clumberi.clumberi(ids, ra, dec, z, host["z"], *host["center"], cuts)
    distances = utils.calc_knn_galaxy_distance(members[1], members[2], 4)[0]
    eps = utils.best_eps_dbscan(np.arange(len(distances)), np.asarray(distances, float))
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
    """Only DS+ and CALSAGOS receive redshift information."""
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
    host, method, runs, seed, nsims = job
    predictions = []
    seconds = []
    for i in range(runs):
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
