#!/usr/bin/env python
# (D. Olave-Rojas 03/08/2021)
# CLUMBERI: CLUster MemBER Identifier is a Python script that allows to identify cluster members using Gaussian Mixture Modules (GMM)

# Section dedicated to import python modules
"""CALSAGOS membership selection from sky positions and redshift."""

import numpy as np
from astropy.stats import biweight_scale
from astropy.stats import biweight_location
from sklearn import mixture

# Section dedicated to importing the modules from CALSAGOS
from calsagos import cluster_kinematics
from calsagos import utils

# define speed of light in km/s
c = 299792.458

__author__ = "Pierluigi Cerulo & Daniela Olave-Rojas"
__email__ = "pcerulo@inf.udec.cl - daniela.olave@utalca.cl "

VERSION = "0.1"

#####################################################################################################################################################################################
#####################################################################################################################################################################################


def clumberi(
    id_galaxy,
    ra_galaxy,
    dec_galaxy,
    redshift_galaxy,
    cluster_initial_redshift,
    ra_cluster,
    dec_cluster,
    range_cuts,
):
    """Select cluster members using Gaussian mixtures and redshift clipping.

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
    cluster_initial_redshift : float
        Starting redshift of the cluster.
    ra_cluster : float
        Cluster right ascension in degrees.
    dec_cluster : float
        Cluster declination in degrees.
    range_cuts : int
        Exclusive upper limit for mixture component counts starting at one.

    Returns
    -------
    cluster_array : ndarray, shape (7,)
        Object array of member IDs, RA, Dec, redshift, revised cluster redshift,
        velocity dispersion and bootstrap uncertainty. Velocities are in km/s.

    Notes
    -----
    The Gaussian mixture uses random_state=6. Bootstrap resampling estimates the
    dispersion uncertainty after membership selection.
    """

    print("..starting CLUMBERI..")

    # -- creating a transposed array with the redshift_galaxy to be used as input in the GMM implementation
    candidate_galaxies = np.array(
        [ra_galaxy, dec_galaxy, redshift_galaxy]
    ).T  # -- This is a 3D-array, which considers the position and redshifts of the galaxies

    # -- defining the lowest bic parameter
    lowest_bic = np.inf

    # -- initializing the variable
    bic = []

    # -- defining the number of possible cuts in the redshift space
    n_components_range = range(1, range_cuts)

    # -- defining a list with the types of covariances used in the implementation of GMM-BIC
    cv_types = ["spherical", "tied", "diag", "full"]

    # -- START OF LOOP --

    for cv_type in cv_types:
        for n_components in n_components_range:
            # -- Fit a mixture of Gaussians with Expectation Maximization (EM)
            gmm = mixture.GaussianMixture(
                n_components=n_components,
                covariance_type=cv_type,
                tol=1e-2,
                reg_covar=1e-10,
                max_iter=1000,
                n_init=10,
                random_state=6,
            )

            # -- Fit the Gaussian over the data
            gmm.fit(candidate_galaxies)

            bic.append(gmm.bic(candidate_galaxies))

            # -- selecting the best fit
            if bic[-1] < lowest_bic:
                lowest_bic = bic[-1]

                best_gmm = gmm

    # -- END OF LOOP --

    # -- OTPUT OF THE LOOP
    bic = np.array(bic)

    # -- best fit of the sample
    clf = best_gmm

    # -- defining the parameters of the best fit
    n_cuts_bic = clf.n_components  # number of cuts do by the algorithms
    cov_type = clf.covariance_type  # best covariance type
    means_bic = (
        clf.means_
    )  # center of each cut in our case represent the central redshift of the cut

    # -- selecting the central values for each gaussian fitted in the whole sample
    ra_bic = means_bic[:, 0]
    dec_bic = means_bic[:, 1]
    redshift_bic = means_bic[:, 2]

    # -- putting a label to each galaxy. This label allows us to separe and assign each galaxy to a redshift cut
    labels_bic = clf.predict(
        candidate_galaxies
    )  # using this label we can separate galaxies into n groups that correspond to redshifts cuts

    # -- estimating the euclidean angular distance for each identified gaussian with respect to the central position of the cluster
    angular_distance = utils.calc_angular_distance(
        ra_bic, dec_bic, ra_cluster, dec_cluster, "degrees"
    )

    # -- estimating the distance between the redshift of each identified Gaussian with respect to the central redshift of the cluster
    distance_redshift = abs(redshift_bic - cluster_initial_redshift)

    # -- selecting the minimum angular distance
    min_angular_distance = min(angular_distance)

    # -- selecting the minimum redshift distance
    min_redshift = min(distance_redshift)

    # -- estimating the combined distance of redshift and position
    delta = np.sqrt(angular_distance**2.0 + distance_redshift**2.0)

    # -- selecting the closest Gaussian, in redshift and position to the center of the cluster
    dim = angular_distance.size

    for ii in range(dim):
        if (angular_distance[ii] == min_angular_distance) and (
            distance_redshift[ii] == min_redshift
        ):
            good_sample = np.where(
                (angular_distance == min(angular_distance))
                & (distance_redshift == min(distance_redshift))
            )[0]

        else:
            good_sample = np.where((delta == min(delta)))[0]

    # -- selecting the labels of the multiple Gaussians found by GMM
    unique_labels = np.unique(labels_bic)

    # -- selecting the label of the closest Gaussian
    label_good = unique_labels[good_sample]

    # -- selecting all galaxies within the closest Gaussian to the center of the cluster
    final_sample = np.where(labels_bic == label_good)[0]

    # -- selecting the redshift of the galaxies within the closest Gaussian to the center of the cluster
    redshift_initial = redshift_galaxy[final_sample]

    # -- estimating the dispersion of the redshift distribution of the closest Gaussian to the center of the cluster
    sigma = biweight_scale(redshift_initial)

    # -- estimating the central redshift of the redshift distribution of the closest Gaussian to the center of the cluster
    redshift = biweight_location(redshift_initial)

    # -- removing all galaxies at more than 3 x sigma from the cluster redshift distribution of galaxies
    cluster_sample = np.where(
        (redshift_galaxy > (redshift - 3 * sigma))
        & (redshift_galaxy < +(redshift + 3 * sigma))
    )[0]

    # -- re-defining sample of cluster members
    id_member = id_galaxy[cluster_sample]
    ra_member = ra_galaxy[cluster_sample]
    dec_member = dec_galaxy[cluster_sample]
    redshift_member = redshift_galaxy[cluster_sample]

    # --computing the cluster redshift
    new_cluster_redshift = biweight_location(redshift_member)

    while True:
        # -- estimating the velocity dispersion for cleaned cluster sample
        sigma_clean_sample = biweight_scale(redshift_member)

        # --computing the cluster redshift
        new_cluster_redshift = biweight_location(redshift_member)

        # -- removing all gaaxies at more than 3 x sigma from the cluster redshift
        cluster_sample = np.where(
            (redshift_member > new_cluster_redshift - 3 * sigma_clean_sample)
            & (redshift_member < new_cluster_redshift + 3 * sigma_clean_sample)
        )[0]
        outliers = np.where(
            (redshift_member <= new_cluster_redshift - 3 * sigma_clean_sample)
            | (redshift_member >= new_cluster_redshift + 3 * sigma_clean_sample)
        )[0]

        # -- re-defining sample of redshifts and computing cluster redshift
        redshift_member = redshift_member[cluster_sample]

        # -- until there are no longer outliers
        if outliers.size == 0:
            break

    # -- removing all galaxies at more than 3 x sigma from the cluster redshift distribution of galaxies
    final_cluster_sample = np.where(
        (redshift_galaxy > (new_cluster_redshift - 3 * sigma_clean_sample))
        & (redshift_galaxy < +(new_cluster_redshift + 3 * sigma_clean_sample))
    )[0]

    # -- re-defining sample of cluster members
    id_member = id_galaxy[final_cluster_sample]
    ra_member = ra_galaxy[final_cluster_sample]
    dec_member = dec_galaxy[final_cluster_sample]
    redshift_member = redshift_galaxy[final_cluster_sample]

    # -- print the size of the cluster members
    print("cluster members:", len(redshift_member))

    # -- print the uncertainty on member selection
    print("sigma members:", round(len(redshift_member) / 100.0))

    # -- print the central redshift of the cluster estimated using galaxy members selected with GMM
    print("new_cluster_redshift:", new_cluster_redshift)

    # -- calculating the peculiar velocity of the galaxies
    peculiar_velocity = cluster_kinematics.calc_peculiar_velocity(
        redshift_member, new_cluster_redshift
    )

    # -- estimating the velocity dispersion of the sample of cluster members selected with GMM
    velocity_dispersion = biweight_scale(peculiar_velocity)
    print("velocity dispersion =", velocity_dispersion, "[km/s]")

    # -- calculating uncertainty on velocity dispersion
    n_iter = 100
    sigma_uncertainty = (
        cluster_kinematics.calc_clumberi_cluster_velocity_dispersion_error(
            redshift_member, new_cluster_redshift, n_iter
        )
    )
    print("delta_sigma = ", sigma_uncertainty)

    # -- building matrix with output quantities
    cluster_array = np.array(
        [
            id_member,
            ra_member,
            dec_member,
            redshift_member,
            new_cluster_redshift,
            velocity_dispersion,
            sigma_uncertainty,
        ],
        dtype=object,
    )

    # -- returning output quantity
    return cluster_array
