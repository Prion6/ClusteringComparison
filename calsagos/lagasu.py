#!/usr/bin/env python
# version: 1.0 (D. E. Olave-Rojas 05/07/2021)
# LAGASU: LAbeller of GAlaxies within SUbstructures is a python scripts
# that assign galaxies to different substructures in and around a galaxy
# cluster based on their density
# LAGASU uses the Gaussian Mixture Module (GMM) and Density-Based Spatial
# Clustering of Application with Noise (DBSCAN), both availables from
# python, to assign galaxies to different substructures found in and
# around galaxy clusters
# -------------------------------------------------------------------
# created by    : D. E. Olave-Rojas & D. A. Olave-Rojas
# email         : daniela.olave@utalca.cl
# version       : 0.1.4
# update        : June 17, 2024
# maintainer    : D. E. Olave-Rojas
# -------------------------------------------------------------------

# -- Import preexisting python modules
"""CALSAGOS substructure identification in redshift components."""

import numpy as np
from sklearn import mixture
from sklearn.cluster import DBSCAN
from sklearn.cluster import HDBSCAN

from calsagos import utils

__author__ = "D. E. Olave-Rojas & D. A. Olave-Rojas"
__email__ = "daniela.olave@utalca.cl"
__version__ = "0.1.4"
__maintainer__ = "D. E. Olave-Rojas"


#####################################################################################################################################################################################
#####################################################################################################################################################################################


def lagasu(
    id_galaxy,
    ra_galaxy,
    dec_galaxy,
    redshift_galaxy,
    range_cuts,
    galaxy_separation,
    n_galaxies,
    metric_distance,
    method,
    ra_cluster,
    dec_cluster,
    redshift_cluster,
    r200,
    flag,
):
    """Fit redshift components and identify spatial density groups.

    Parameters
    ----------
    id_galaxy : ndarray, shape (N,)
        Input row identifiers, carried through the selection.
    ra_galaxy : ndarray, shape (N,)
        Right ascension in degrees.
    dec_galaxy : ndarray, shape (N,)
        Declination in degrees.
    redshift_galaxy : ndarray, shape (N,)
        Galaxy redshifts.
    range_cuts : int
        Exclusive upper limit for mixture component counts starting at one.
    galaxy_separation : float
        DBSCAN neighbourhood scale in the spatial metric, degrees for the benchmark.
    n_galaxies : int
        Minimum samples for the spatial density estimator.
    metric_distance : str
        Spatial metric, euclidean in the benchmark.
    method : str
        Spatial clustering option, dbscan or hdbscan.
    ra_cluster : float
        Cluster right ascension in degrees.
    dec_cluster : float
        Cluster declination in degrees.
    redshift_cluster : float
        Cluster redshift.
    r200 : float
        Angular R200 in degrees.
    flag : str
        Central selection convention, zspec or zphot.

    Returns
    -------
    lagasu_parameters : ndarray
        Seven rows containing IDs, RA, Dec, redshifts, mixture component, corrected
        spatial label and final group ID.

    Notes
    -----
    The Gaussian mixture uses random_state=4. Preserve both label rows because the
    final central code can also denote spatial noise.
    """
    print("-- starting LAGASU --")
    print("--- input parameters ---")
    print("Number of members    :", n_galaxies)
    print("metric               :", metric_distance)
    print("method               :", method)

    # -- Gaussian Mixture Models (GMM) divides the sample in ranges of redshift in order to consider the volume of the cluster
    # -- The divissión is perform without an arbitrary number of cuts in the redshift distribution and the number of cuts are in a range
    # -- The divissión in the redshift space is perform without an arbitrary number of cuts by using the Bayesian Information Criterion (BIC),
    # which selects the better number of cuts according to the data
    # -- The number of cuts found by BIC are in a range given in the input as "range_cuts"

    # -- creating a transposed array with the redshift_galaxy to be used as input in the GMM implementation
    candidate_galaxies = np.array([redshift_galaxy]).T

    # -- defining the lowest bic parameter
    lowest_bic = np.inf

    # -- initializing the variable
    bic = []

    # -- defining the number of possible cuts in the redshift space
    n_components_range = range(1, range_cuts)

    # -- defining a list with the types of covariances used in the implementation of GMM-BIC
    cv_types = ["spherical", "tied", "diag", "full"]

    # --- START OF LOOP ---

    for cv_type in cv_types:
        for n_components in n_components_range:
            # -- Fit a mixture of Gaussians with Expectation Maximization (EM)
            gmm = mixture.GaussianMixture(
                n_components=n_components, covariance_type=cv_type, random_state=4
            )

            # -- Fit the Gaussian over the data
            gmm.fit(candidate_galaxies)

            bic.append(gmm.bic(candidate_galaxies))

            # -- selecting the best fit
            if bic[-1] < lowest_bic:
                lowest_bic = bic[-1]

                best_gmm = gmm

    # -- END OF LOOP --
    bic = np.array(bic)
    clf = best_gmm
    print("Best model GMM       :", best_gmm)
    #    bars = []

    # -- defining the parameters of the best fit
    n_cuts_bic = clf.n_components  # number of cuts do by the algorithms
    print("Number of GMM cuts  :", n_cuts_bic)
    # -- putting a label to each galaxy. This label allows us to separe and assign each galaxy to a redshift cut
    labels_bic = clf.predict(
        candidate_galaxies
    )  # using this label we can separate galaxies into n groups that correspond to redshifts cuts

    # -- To assign galaxies to different substructures we use Density-Based Spatial Clustering of Applications with Noise (DBSCAN, Ester et al. 1996)
    # -- To identify groups using DBSCAN we must define a minimum number of neighbouring objects separated by a specific distance.
    # -- DBSCAN does not assign all objects in the sample to one group (Ester et al. 1996) and we can remove the galaxies that are not spatially grouped with others

    # -- sorting the output labels given by GMM-BIC implementation
    sorted_labels_bic = np.sort(labels_bic)

    # --- START OF LOOP ---
    for ii in range(
        0, n_cuts_bic
    ):  # n_cuts_bic are the number of cuts given by the GMM implementation
        # -- defining a single redshift cut in which DBSCAN will be apply
        n_redshift_groups = np.where(labels_bic == ii)[0]

        # -- selecting galaxies that are part of a signle cut in redshift
        ra = ra_galaxy[n_redshift_groups]
        dec = dec_galaxy[n_redshift_groups]
        id = id_galaxy[n_redshift_groups]

        # -- generate sample data
        # -- creating a transposed array with the poition of galaxies to be used as input in the DBSCAN implementation
        # -- metric implementation was added an June 17, 2024

        #        X = np.array([ra, dec]).T
        if metric_distance == "euclidean":
            X = np.array([ra, dec]).T
        if metric_distance == "haversine":
            ra_rad = np.radians(ra)
            dec_rad = np.radians(dec)
            X = np.array([ra_rad, dec_rad]).T

        # -- Performing the clustering algothims DBSCAN or HDBSCAN
        if method == "dbscan":
            cluster = DBSCAN(
                eps=galaxy_separation,
                min_samples=n_galaxies,
                metric=metric_distance,
                algorithm="ball_tree",
            ).fit(X)
        elif method == "hdbscan":
            cluster = HDBSCAN(
                min_samples=n_galaxies, metric=metric_distance, algorithm="ball_tree"
            ).fit(X)

        # -- Performing the DBSCAN
        #    cluster = DBSCAN(eps=galaxy_separation, min_samples=n_galaxies, metric=metric_distance, algorithm='ball_tree').fit(X)
        #    core_samples_mask = np.zeros_like(db.labels_, dtype=bool)
        #    core_samples_mask[db.core_sample_indices_] = True

        # -- putting a label to each galaxy. This label allows us to assign each galaxy to a substructure
        label_cluster_bic = cluster.labels_  # the label_dbscan_bic is the label of each odentified substructure. This parameter is a numpy.ndarray

        # -- selecting the labels of the groups found by DBSCAN in each redshift cut
        groups = np.unique(label_cluster_bic)  # number of groups in each redshift cut

        if ii == 0:  # Initialize before appending subsequent groups.
            p = groups  # array with the unique labels that could be assign to a single galaxy
            tam_groups = len(groups)  # size of the each idenfied substructure
            labels_dbscan_bic = (
                label_cluster_bic  # label used to identified each substructure
            )
            first_element_groups = groups[
                0
            ]  # first element in the array with the labels of the substructures
        else:
            p = np.append(p, groups, axis=0)
            tam_groups = np.append(tam_groups, len(groups))
            labels_dbscan_bic = np.append(labels_dbscan_bic, label_cluster_bic)
            first_element_groups = np.append(first_element_groups, groups[0])

    # -- Finally, we need to label the substructures from 0 to n
    # -- Initialization of variables
    groups_pos = []
    p_pos = 0

    # -- Position of the first element in each group is searched here
    # -- This implementation allows us to consider the case of a little sample in which all galaxies are assign to a single substructure
    if type(tam_groups) == int:
        tam_groups = np.array([tam_groups])

    else:
        tam_groups = tam_groups

    # --- START OF LOOP ---
    for ii in range(0, len(tam_groups)):
        if len(tam_groups) == 1:
            groups_pos = 0

        else:
            for e in range(0, tam_groups[ii]):
                if p[p_pos + e] == first_element_groups[ii] and ii == 0:
                    groups_pos = 0

                if p[p_pos + e] == first_element_groups[ii] and ii != 0:
                    groups_pos = np.append(groups_pos, (p_pos + e))

            p_pos = p_pos + tam_groups[ii]
    # -- END OF LOOP --

    # -- Here the correlative is assembled eliminating -1
    p3 = []  # p3 is an array with the label of all idenitified substructures

    # --- START OF LOOP ---
    for j in range(0, len(p)):
        if p[j] != -1:
            p3 = np.append(p3, j)

    for l in range(0, len(p3)):
        p3[l] = l
    # -- END OF LOOP --

    # -- printing the total number of substructures in the cluster
    #    print("number of substructures =", len(p3))

    # -- initializing the variables
    p_pos = 0
    correlative = 0

    # -- Here the array p2 is assembled, which is an array with the label of all identified substructures plus noise
    # --- START OF LOOP ---
    for ii in range(0, len(tam_groups)):
        for e in range(0, tam_groups[ii]):
            if e == 0 and ii == 0:
                p2 = p[0]

                if p[0] != -1:
                    correlative += 1

            elif p[p_pos + e] == -1:
                p2 = np.append(p2, -1)

            else:
                p2 = np.append(p2, correlative)
                correlative += 1

        p_pos = p_pos + tam_groups[ii]
    # -- END OF LOOP --

    # -- This implementation allows us to consider the case of a little sample in which all galaxies are assign to a single substructure
    if type(groups_pos) == int:
        groups_pos = np.array([groups_pos])

    else:
        groups_pos = groups_pos
    # ========================================================
    # -- This loop allows us to assign a label from 0 to n lo each substructures plus noise which is labelled with -1
    # --- START OF LOOP ---

    # -- selecting the labels of the groups found by DBSCAN
    final_groups = np.unique(labels_dbscan_bic)

    if len(final_groups) == 1:  # in this case none of galaxies are part of a subhalo
        labels_dbscan_corr = labels_dbscan_bic

    else:
        for k in range(0, len(labels_dbscan_bic)):
            aux = 0

            if k == 0:
                while labels_dbscan_bic[k] != p[groups_pos[sorted_labels_bic[k]] + aux]:
                    aux += 1
                labels_dbscan_corr = p2[groups_pos[sorted_labels_bic[k]] + aux]

            else:
                while labels_dbscan_bic[k] != p[groups_pos[sorted_labels_bic[k]] + aux]:
                    aux += 1
                labels_dbscan_corr = np.append(
                    labels_dbscan_corr, p2[groups_pos[sorted_labels_bic[k]] + aux]
                )
    # -- END OF LOOP --

    for ii in range(0, n_cuts_bic):
        n_redshift_groups = np.where(labels_bic == ii)[0]

        id_gal_out = id_galaxy[n_redshift_groups]
        ra_out = ra_galaxy[n_redshift_groups]
        dec_out = dec_galaxy[n_redshift_groups]
        redshift_gal_out = redshift_galaxy[n_redshift_groups]
        gmm_labels = labels_bic[n_redshift_groups]

        if ii == 0:  # Initialize before appending subsequent groups.
            id_substructures = id_gal_out
            ra_substructures = ra_out
            dec_substructures = dec_out
            redshift_substructures = redshift_gal_out
            gmm_substructures = gmm_labels
        else:
            id_substructures = np.append(id_substructures, id_gal_out)
            ra_substructures = np.append(ra_substructures, ra_out)
            dec_substructures = np.append(dec_substructures, dec_out)
            redshift_substructures = np.append(redshift_substructures, redshift_gal_out)
            gmm_substructures = np.append(gmm_substructures, gmm_labels)

    # -- renaming the substructures identified by using lagasu in order to identify the principal halo and separate it from the substructures
    # if label == -1 the galaxy is only part of the principal halo. If galaxy is != -1 the galaxy is in a substructure
    id_final = utils.rename_substructures(
        ra_substructures,
        dec_substructures,
        redshift_substructures,
        labels_dbscan_corr,
        ra_cluster,
        dec_cluster,
        redshift_cluster,
        r200,
        flag,
    )
    # -- building matrix with output quantities
    lagasu_parameters = np.array(
        [
            id_substructures,
            ra_substructures,
            dec_substructures,
            redshift_substructures,
            gmm_substructures,
            labels_dbscan_corr,
            id_final,
        ],
        dtype=object,
    )

    print("-- ending LAGASU --")

    # -- returning output quantity
    return lagasu_parameters
