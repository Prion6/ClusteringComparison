# Filename: cluster_kinematics.py
# Here we found a serie of scripts develop to estimate
# the kinemactic properties of the cluster

# - section dedicated to importing python modules
import numpy as np

# Section dedicated to importing the modules from astropy
from astropy.stats import biweight_scale
from astropy import constants as const

# Section dedicated to importing the modules from CALSAGOS
from . import utils

# define speed of light in km/s
# c = 299792.458
speed_of_light = const.c
c_value = speed_of_light.value
c = c_value / 1000.0

#####################################################################################################################################################################################
#####################################################################################################################################################################################


def calc_peculiar_velocity(redshift_array, cluster_redshift):
    """calsagos.cluster_kinematics.calc_peculiar_velocity(redshift_array, cluster_redshift)

    This function was developed by P. Cerulo (28/11/2015)

        Function that estimates peculiar velocities from
    redshift (as in Harrison 1974)

        :param redshift_array: array with redshift of
        galaxies in the region of a cluster
    :param cluster_redshift: central redshift of
        a galaxy cluster

        :type redshift_array: array
    :type cluster_redshift: int, float

    :returns: peculiar velocity of galaxies
        :rtype: array

    .. note::

        The returned velocity is in km/s

    """

    # -- define output quantities
    dim = redshift_array.size

    peculiar_velocity = np.zeros(dim)

    # -- compute peculiar velocity
    for ii in range(dim):
        if redshift_array[ii] <= 0.0:
            peculiar_velocity[ii] = -99.9

        elif redshift_array[ii] > 0.0:
            peculiar_velocity[ii] = (
                c * (redshift_array[ii] - cluster_redshift) / (1.0 + cluster_redshift)
            )

    # -- END OF LOOP

    # -- return cluster velocity dispersion
    return peculiar_velocity


def calc_clumberi_cluster_velocity_dispersion_error(
    input_redshift_array, starting_redshift, n_bootstrap
):
    """cluster_kinematics.calc_clumberi_cluster_velocity_dispersion_error(input_redshift_array, starting_redshift, n_bootstrap)

    This function was developed by D. Olave-Rojas (03/07/2021)

    Funcion that estimates the uncertainty on
    cluster velocity dispersion using a
    boostrap technique

    We recomend the user use this function
    when cluster members are selected by
    using CLUMBERI

        :param input_redshift_array: array with redshift
        of spectroscopic members of a cluster
    :param escape_velocity: escape velocity of
        the cluster
    :param starting_redshift: central redshift
        of the galaxy cluster
    :param n_boostrap: number of bootstrap
        simulations

        :type input_redshift_array: array
    :type escape_velocity: int, float
    :type starting_redshift: int, float
    :type n_bootstrap: int

    :returns: uncertainty on the cluster
        velocity dispersion
    :rtype: array

    .. note::

        The returned uncertainty on the velocity
        dispersion is in km/s

    """

    # -- removing all bad values in redshift array
    good_values = np.where(input_redshift_array > 0.0)[0]
    redshift_array = input_redshift_array[good_values]

    dim = redshift_array.size

    # -- defining arrays with output quantities and quantities useful for calculations
    bootstrap_sigma = np.zeros(n_bootstrap)
    peculiar_velocity = np.zeros(n_bootstrap)

    print("starting boostrap estimation of uncertainty on velocity dispersion")

    for ii in range(n_bootstrap):
        # -- select random indices within redshift array

        R = np.random.randint(0, dim, size=dim)

        redshift_array_sim = redshift_array[R]

        # -- estimate velocity dispersion for bootstrap sample
        peculiar_velocity = calc_peculiar_velocity(
            redshift_array_sim, starting_redshift
        )
        bootstrap_sigma[ii] = biweight_scale(peculiar_velocity)

    # -- computing symmetric width of the 68% confidence interval of the bootstrap distribution of velocity dispersion
    delta_sigma = utils.calc_result(bootstrap_sigma, "symmetric")[1]

    # -- return output array
    return delta_sigma
