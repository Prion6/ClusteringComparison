# Filename: utils.py
# Here we found a serie of utilitaries functions which can be used
# to select cluster members, identify substructures or estimate
# some interesting physical properties of galaxy clusters
# -------------------------------------------------------------------
# created by    : D. E. Olave-Rojas & P. Cerulo
# email         : daniela.olave@utalca.cl - pcerulo@inf.udec.cl
# version       : 0.1.3
# update        : June 12, 2024
# maintainer    : D. E. Olave-Rojas
# -------------------------------------------------------------------

from scipy import stats
import numpy as np
import math
from kneebow.rotor import Rotor

__author__ = "D. E. Olave-Rojas & P. Cerulo"
__email__ = "daniela.olave@utalca.cl - pcerulo@inf.udec.cl"
__version__ = "0.1.3"
__maintainer__ = "D. E. Olave-Rojas"

#####################################################################################################################################################################################
#####################################################################################################################################################################################


def calc_result(value_array, flag):
    """delta_sigma = calsagos.utils.calc_result(value_array, flag)

    This function was developed by P. Cerulo (05/09/2014)

        Function that estimates the median and 1 sigma width of a sample

        :param value_array: array with different measurements
    of a physical quantity which is used to compute the
    median value and the uncertainty of this physical
    quantity
        :param flag: parameter that allows the user to choose
    between symmetric and asymmetric confidence intervals

    :type value_array: array
        :type flag: string

    :returns: The median value of the physical quantity
    and its symetric or asymmetric error
        :rtype: numpy

    .. note::

        The returned variables are numpy arrays. The first
    element corresponds to the median value of the
    physical quantity

    The parameter flag must be between quotes, i.e.
    "symmetric" or "asymmetric"

    :Example:
    >>> from calsagos import *
    >>> import numpy
    >>> a = numpy.array([1.5, 1.0, 1.4, 1.6, 1.5])
    >>> utils.calc_result(a, "symmetric")
    array([1.5 , 0.14])
    >>>
    >>> utils.calc_result(a, "asymmetric")
    array([1.5  , 0.244, 0.036])
    >>>
    >>> mean = utils.calc_result(a, "symmetric")[0]
    >>> error = utils.calc_result(a, "symmetric")[1]
    >>> print("mean:", mean)
    mean: 1.5
    >>> print("error:", error)
    error: 0.14000000000000012
    >>>
    >>> mean = utils.calc_result(a, "asymmetric")[0]
    >>> error_low = utils.calc_result(a, "asymmetric")[1]
    >>> error_high = utils.calc_result(a, "asymmetric")[2]
    >>> print("mean:", mean)
    mean: 1.5
    >>> print("error_low:", error_low)
    error_low: 0.24400000000000022
    >>> print("error_high:", error_high)
    error_high: 0.03600000000000003

    """

    # -- estimate median and error of the median by using the "asymetric" flag
    value_median = stats.scoreatpercentile(value_array, 50)
    value_low = stats.scoreatpercentile(value_array, 16)
    value_high = stats.scoreatpercentile(value_array, 84)

    # -- estimate median and error of the median by using the "symetric" flag
    delta_value = 0.5 * (value_high - value_low)
    delta_value_low = value_median - value_low
    delta_value_high = value_high - value_median

    # -- create output array
    result_value = np.array([value_median, delta_value_low, delta_value_high])
    result_value_symmetric = np.array([value_median, delta_value])

    # -- selecting output
    if flag == "symmetric":
        # -- returning output quantity
        return result_value_symmetric

    if flag == "asymmetric":
        # -- returning output quantity
        return result_value


def calc_angular_distance(RA, DEC, RA_cen, DEC_cen, unit_flag):
    """angular_distance = calc_angular_distance(RA, DEC, RA_cen, DEC_cen, unit_flag)

    Function that computes the projected angular
    distance from a fixed position, for example
    with respect to the central position of a
    cluster

    The angular distance between galaxies is estimated
    as the euclidean distance

    This funcion was develop by P. Cerulo (13/12/2015)

        :param RA: Right Ascention of the galaxy
    :param DEC: Declination fo the galaxy
    :param RA_cen: Right Ascention of the
        fixed position
    :param DEC_cen: Declination of the
        fixed position
    :param unit_flag: set the units for
        the angular distance (deg, arcmin or arsec)

        :type RA        : float, array
        :type DEC       : float, array
    :type RA_cen    : float
    :type DEC_cen   : float
    :type unit_flag : string ("degrees",
        "arcminutes" or "arcseconds")

        :returns: angular distance from a fixed position
        :rtype: array

        :Example:
        >>> import numpy as np
        >>> ra = np.array([64.197184, 64.197281, 64.197996])
        >>> dec = np.array([-24.223233, -23.885687, -23.954148])
        >>> ra0 =  64.0349
        >>> dec0 = -24.0724
        >>> from calsagos import utils
        >>> utils.calc_angular_distance(ra, dec, ra0, dec0, "degrees")
        array([0.22155516, 0.24744562, 0.20145431])

    """

    # -- defining useful quantities
    dim = RA.size
    angular_distance = np.zeros(dim)

    # -- calculating angular distance in decimal degrees
    for ii in range(dim):
        if (
            RA[ii] < 0.0
            or RA[ii] > 360.0
            or RA_cen < 0.0
            or RA_cen > 360.0
            or DEC[ii] < -90.0
            or DEC[ii] > 90.0
            or DEC_cen < -90.0
            or DEC_cen > 90.0
        ):
            angular_distance[ii] = -99.9

        elif (
            RA[ii] >= 0.0
            and RA[ii] <= 360.0
            and RA_cen >= 0.0
            and RA_cen <= 360.0
            and DEC[ii] >= -90.0
            and DEC[ii] <= 90.0
            and DEC_cen >= -90.0
            and DEC_cen <= 90.0
        ):
            angular_distance[ii] = math.sqrt(
                (RA[ii] - RA_cen) ** 2 + (DEC[ii] - DEC_cen) ** 2
            )

    # -- selecting units of output
    if unit_flag == "degrees":
        # -- returning output quantity
        output_quantity = angular_distance

    if unit_flag == "arcminutes":
        # -- returning output quantity
        output_quantity = angular_distance * 60.0

    if unit_flag == "arcseconds":
        # -- returning output quantity
        output_quantity = angular_distance * 3600.0

    # -- returning output quantity
    return output_quantity


def calc_knn_galaxy_distance(RA, DEC, knn):
    """calsagos.utils.calc_knn_galaxy_distance(RA, DEC, knn)

        Function that computes the angular
    distance between one galaxy and their
    k-nearest neighbors

    This funcion was develop by D. Olave-Rojas
    (23/07/2021)

        :param RA: Right Ascension of the galaxies
        in degree units
    :param DEC: Declination of the galaxies
        in degree units
    :param knn: k nearest neighbors

    :type RA    : array
    :type DEC   : array
    :type knn   : int

        :returns: the distance between one galaxy
        and its K-Nearest Neighbors and the
        mean distance between one galaxy and
        their k-nearest neighbors
    :rtype: numpy array

    .. note::

    The angular galaxy distance is estimated as
    the euclidian distance between one galaxy and
    the all galaxies in the sample, then this
    function selects the K-Nearest Neighbors to a
    each galaxies.

    The output of this module is:

    calc_knn_galaxy_distance(RA, DEC, knn)[0] corresponds to the
        distance from a galaxy to its K-Nearest Neighbor

    calc_knn_galaxy_distance(RA, DEC, knn)[1] corresponds to the
        mean distance between a galaxy and its K-Nearest Neighbors

        :Example:
        >>> import numpy as np
        >>> ra = np.array([64.197184, 64.197281, 64.197996,
        63.966533, 64.024977, 64.033479, 63.968247, 64.028488,
        64.027309, 63.972432])
        >>> dec = np.array([-24.223233, -23.885687, -23.954148,
        -23.922035, -24.072083, -24.150164, -23.944553,
        -24.084211, -24.145245, -23.940725])
        >>> from calsagos import utils
        >>> distance = utils.calc_knn_galaxy_distance(ra, dec, 3)
        >>> print("knn_distance: ", distance[0])
        knn_distance:  [0.18692149092332042 0.2314870498429722
        0.20939015876109987 0.022583137957332477 0.07319915619732219
        0.06614157761952831 0.022583137957332477 0.06104538636948666
        0.06104538636948666 0.019598834174510787]
        >>> print("mean_knn_distance: ", distance[1])
        mean_knn_distance:  [0.12206445588416259 0.09998392781208672
        0.0926182974514626 0.014060657377281087 0.028608380501801842
        0.024677474759596574 0.009418268390844512 0.024557123892523333
        0.022978744342916024 0.008423500463237282]

    """

    # -- defining output quantities
    dim = RA.size  # -- number of elements in the input arrays
    distance = np.zeros(dim)  # -- distance between K-Nearest Neighbors
    mean_distance = np.zeros(dim)  # -- mean distance between the K-Nearest Neighbors
    d_knn = np.zeros(dim)

    # -- START OF LOOP --
    for ii in range(dim):
        for jj in range(dim):
            # -- estimating the distance between galaxies in the sample
            distance[jj] = np.sqrt(
                (RA[ii] - RA[jj]) ** 2.0 + (DEC[ii] - DEC[jj]) ** 2.0
            )

            # -- sorting the distance between galaxies with the aim to select the nearest neighbors
            sorted_indices = np.argsort(distance)

            # --synchronise the distance array with the sorted distance
            d_of_d_sorted = distance[sorted_indices]

            # -- select the distance of the K-Nearest Neighbours in the synchronised distance array
            d_nearest_k = d_of_d_sorted[0:knn]

            # -- estimating the mean distance between the K-Nearest Neighbors
            mean_distance[ii] = np.mean(d_nearest_k)

            # -- estimating the distance from a point to its K-Nearest Neighbor
            d_knn[ii] = d_nearest_k[knn - 1]

    # -- END OF LOOP --

    # -- defining the distance between a galaxy from its K-Nearest Neighbor
    knn_distance = d_knn

    # -- defining the mean distance between a galaxy from a its K-Nearest Neighbors
    angular_distance = mean_distance

    # -- building matrix with output quantities
    distance_array = np.array([knn_distance, angular_distance], dtype=object)

    # -- returning output quantity
    return distance_array


def best_eps_dbscan(id, distance):
    """calsagos.utils.best_eps_dbscan(id_galaxy, galaxy_distance)

        Function that finding the elbow distance between
    galaxies. This distance is used as eps in the
    LAGASU implementation.

    This implementation is based on the approach
    suggest by Ester 1996 to selec the best value
    to eps

    This funcion was develop by D. Olave-Rojas
    (07/09/2021)

        :param id: ID of each galaxy in the sample
    :param distance: distance between
        galaxies

    :type id_galaxy: array
    :type galaxy_distance: array

        :returns: elbow distance between galaxies
        :rtype: float

    .. note::

    The distance between galaxies can be determine
    as the projected euclidean distance between
    galaxies or between a galaxy and its K-Nearest
    Neighbor.

    To determine the projected euclidean distance
    between galaxies the user can used the function
    calc_mean_angular_galaxy_distance(RA, DEC) or
    the function calc_knn_galaxy_distance(RA, DEC, knn)
    both are available in utils module as part
    of CALSAGOS package

        :Example:
    >>> import numpy as np
    >>> id = np.array([341000117030202.0, 341000117029276.0,
    341000117029404.0, 341000117029483.0, 341000117029983.0,
    341000117029614.0, 341000117029149.0, 341000117030088.0])
    >>> ra = np.array([96.4737786539, 96.5948071255,
    96.4413750785, 96.5698475786, 96.4802179965, 96.56326854,
    96.5878971202, 96.4808231266])
    >>> dec = np.array([-7.78071524633, -7.82582696523,
    -7.78138696923, -7.77668028787, -7.84946684319,
    -7.82657346754, -7.80012448146, -7.79229815527])
    >>> from calsagos import utils
    >>> knn_distance = utils.calc_knn_angular_galaxy_distance(ra, dec, 3)[0]
    >>> utils.best_eps_dbscan(id, knn_distance)
    0.04092923746784588

    """

    # -- sorting the distances from a galaxy to it k-nearest neighbor
    galaxy_distance = np.sort(distance, axis=0)

    # -- defining output quantities
    dim = len(id)
    number_galaxy = np.zeros(dim)

    # -- creating a list of indices to be used in the estimation of eps
    for ii in range(dim):
        number_galaxy[ii] = ii

    # -- creating an correlative ID to each galaxy
    number = number_galaxy

    # -- creating an array with index and the distances to the k-nearest neighbor
    array_id_distance = np.array([number, galaxy_distance]).T

    # -- finding the knee of a curve or the elbow of a curve.
    rotor = Rotor()
    rotor.fit_rotate(array_id_distance)
    elbow_idx = rotor.get_elbow_index()

    # -- selecting the elbow distance in the distribution
    best = np.where(number == elbow_idx)[0]
    best_eps = galaxy_distance[best]

    # -- defining the elbow distance
    elbow_distance = np.asarray(best_eps).item()

    # -- returning output quantity
    return elbow_distance


def estimate_central_parameters(ra, dec, redshift, label):
    """calsagos.utils.estimate_central_parameters(ra, dec, redshift, label)

    Function that estimates the central coordinates,
    central redshift and total members of each
    identified substructures by using LAGASU.

    This funcion was develop by D. Olave-Rojas
    (01/06/2022)

        :param ra: Right Ascention (R.A.) of each
        galaxy in the catalogue with substructures
        :param dec: Declination (Dec.) of each
        galaxy in the catalogue with substructures
    :param redshift: redshift of each galaxy in
        the catalogue with substructures
    param label: label to identify each
        substructure

    :type ra: array
    :type dec: array
    :type redshift: array
    :type label: array

        :returns: central coordinates and redshift
        of each substructure
        :rtype: array

    """

    # -- removing galaxies that are part of the principal halo
    good = np.where(label >= 0)[0]

    good_ra = ra[good]
    good_dec = dec[good]
    good_redshift = redshift[good]
    good_label = label[good]

    # -- defining unique label to each groups
    groups = np.unique(good_label)

    # -- defining the number of groups
    dim_groups = len(groups)

    # -- defining output quantities
    center_ra = np.zeros(dim_groups)
    center_dec = np.zeros(dim_groups)
    center_redshift = np.zeros(dim_groups)

    # -- START OF LOOP --
    for ii in range(0, dim_groups):
        # -- selecting a single substructure
        n_groups = np.where(good_label == ii)[0]

        ra_group = good_ra[n_groups]
        dec_group = good_dec[n_groups]
        redshift_group = good_redshift[n_groups]

        # -- determining central position and redshift of the each identified substructure
        center_ra = np.median(ra_group)
        center_dec = np.median(dec_group)
        center_redshift = np.median(redshift_group)

        if ii == 0:  # Initialize before appending subsequent groups.
            central_ra = center_ra  # array with the unique labels that could be assign to a single galaxy
            central_dec = center_dec
            central_redshift = center_redshift
            n_members = len(ra_group)
        else:
            central_ra = np.append(central_ra, center_ra)
            central_dec = np.append(central_dec, center_dec)
            central_redshift = np.append(central_redshift, center_redshift)
            n_members = np.append(n_members, len(ra_group))

    # -- building matrix with output quantities
    central_values = np.array(
        [groups, central_ra, central_dec, central_redshift, n_members], dtype=object
    )

    # -- returning output quantity
    return central_values


def rename_substructures(
    ra_galaxy,
    dec_galaxy,
    redshift_galaxy,
    id_galaxy,
    ra_cluster,
    dec_cluster,
    redshift_cluster,
    r200,
    flag,
):
    """calsagos.utils.rename_substructures(ra_galaxy, dec_galaxy, redshift_galaxy, id_galaxy, ra_cluster, dec_cluster, redshift_cluster, r200, flag)

    Function that renames the substructures depending
    of the type of the sample

    This funcion was develop by D. E. Olave-Rojas
    (02/06/2022) and was updated by D. E. Olave-Rojas
    (30/01/2025)

        :param ra_galaxy: Right Ascention (R.A.) of each
        galaxy in the catalogue with substructures
        :param dec_galaxy: Declination (Dec.) of each
        galaxy in the catalogue with substructures
    :param redshift_galaxy: redshift of each galaxy in
        the catalogue with substructures
    :param id_galaxy: label to identify each
        substructure
    :param ra_cluster: central Right Ascention (R.A.)
        of the cluster
    :param dec_cluster: central Declination (Dec.)
        of the cluster
    :param redshift_cluster: central redshift of the
        cluster
    :param r200: is the typical radius of a sphere
        with a mean density equal to 200 times the
        critical density. This parameter must be
        in degrees
    :param flag:  parameter that allows the user to
        choose between photometric of spectroscopic
        sample. If flag == 'zphot' the input must be
        photometric sample. If flag == 'zspec" the
        input must be spectroscopic sample

    :type ra_galaxy         : array
    :type dec_galaxy        : array
    :type redshift_galaxy   : array
    :type id_galaxy         : array
    :type ra_cluster        : float
    :type dec_cluster       : float
    :type redshift_cluster  : float
    :type r200              : float
    :type flag              : string

    :returns: array with the new label of substructures
        :rtype: array

    .. note::

    Due to the uncertainties in z-phot estimation, when
    the user set the parameter "flag" as "zphot" all
    substructures within r200 are considered as part of
    the principal halo. On the other hand, when the user
    set the parameter "flag" as "zspec" the nearest
    substructure to the center of the cluster is considered
    as the principal halo. Galaxies on the principal halo
    have an id = -1

    """
    label = np.unique(id_galaxy)
    dim_sample_all = len(id_galaxy)
    new_id_zero = np.zeros(dim_sample_all)

    if label.size == 1 and label[0] == -1:
        for ii in range(dim_sample_all):
            new_id_zero[ii] = -1
        final_id = new_id_zero
    else:
        # -- estimating central position, central redshift and number of members of each substructures
        central_substructure_values = estimate_central_parameters(
            ra_galaxy, dec_galaxy, redshift_galaxy, id_galaxy
        )

        # -- defining central parameters to each susbtructure
        label_central_substructure = central_substructure_values[0]
        ra_central_substructure = central_substructure_values[1]
        dec_central_substructure = central_substructure_values[2]
        redshift_central_substructure = central_substructure_values[3]
        n_members_substructure = central_substructure_values[4]

        # -- estimating the size of the array with substructures
        dim_substructures = len(label_central_substructure)

        # -- defining output quantities
        new_label = np.zeros(
            dim_substructures
        )  # new_label is the array with the id of substructures that must be treat as part of the principal halo

        # -- redefining labels of substructures
        if label_central_substructure.size == 1:
            dim_sample = id_galaxy.size
            new_id = np.zeros(
                dim_sample
            )  # new_id is the final id for each galaxy in each substructure

            for ii in range(0, dim_sample):
                new_id[ii] = -1

        else:
            # -- estimating the distance of each substructure from the central position of the principal halo
            angular_distance_to_center_substructure = calc_angular_distance(
                ra_central_substructure,
                dec_central_substructure,
                ra_cluster,
                dec_cluster,
                "degrees",
            )

            # -- estimating the distance between the redshift of each substructure from the central redshift of the principal halo
            redshift_distance_to_center_substructure = abs(
                redshift_central_substructure - redshift_cluster
            )

            # -- estimating the combined distance of redshift and position
            # -- defining output quantities
            delta_sqrt = np.zeros(dim_substructures)

            for ii in range(0, dim_substructures):
                delta_sqrt[ii] = np.sqrt(
                    angular_distance_to_center_substructure[ii] ** 2.0
                    + redshift_distance_to_center_substructure[ii] ** 2.0
                )

            delta = delta_sqrt

            # -- establishing the criteria to assign galaxies to the principal halo
            # Galaxies on the principal halo have an id = -1

            if flag == "zphot":
                # all substructures within r200 are considered as part of the principal halo.
                for ii in range(0, dim_substructures):
                    if angular_distance_to_center_substructure[ii] < r200:
                        new_label[ii] = -1

                    # in the case that there are not substructures within r200 of the cluster the nearest substructure to the center of the cluster is considered as the principal halo.
                    elif (
                        angular_distance_to_center_substructure[ii]
                        == min(angular_distance_to_center_substructure)
                        and (
                            redshift_distance_to_center_substructure[ii]
                            == min(abs(redshift_distance_to_center_substructure))
                        )
                        and (n_members_substructure[ii] == max(n_members_substructure))
                    ):
                        new_label[ii] = -1

                    # in the case that there are not substructures with min(angular_distance) and min(redshift_distance) the nearest substructure to the center of the cluster, using delta, is considered as the principal halo.
                    elif (delta[ii] == min(delta)) and (
                        n_members_substructure[ii] == max(n_members_substructure)
                    ):
                        new_label[ii] = -1

                    elif n_members_substructure[ii] == max(n_members_substructure):
                        new_label[ii] = -1

                    else:
                        new_label[ii] = label_central_substructure[ii]

            if flag == "zspec":
                for ii in range(0, dim_substructures):
                    # The substructure closest to the center of the cluster and with the most members is considered the main halo.
                    if (
                        (
                            angular_distance_to_center_substructure[ii]
                            == min(angular_distance_to_center_substructure)
                        )
                        and (
                            redshift_distance_to_center_substructure[ii]
                            == min(abs(redshift_distance_to_center_substructure))
                        )
                        and (n_members_substructure[ii] == max(n_members_substructure))
                    ):
                        new_label[ii] = -1

                    # The substructure closest to the center of the cluster, using delta. and with the most members is considered the main halo.
                    elif (delta[ii] == min(delta)) and (
                        n_members_substructure[ii] == max(n_members_substructure)
                    ):
                        new_label[ii] = -1

                    # In the case where the substructure closest to the center of the group is not the one with the largest number of members, the substructure with the largest number of members is considered the main halo.
                    elif n_members_substructure[ii] == max(n_members_substructure):
                        new_label[ii] = -1

                    else:
                        new_label[ii] = label_central_substructure[ii]

            # -- Here the correlative is assembled eliminating -1
            label_real = []  # label_real is an array with the label of all idenitified substructures once we idenfied the substructures that are part of the principal halo

            # -- START OF LOOP --
            for j in range(0, len(new_label)):
                if new_label[j] != -1:
                    label_real = np.append(label_real, j)

            for l in range(0, len(label_real)):
                label_real[l] = l
            # -- END OF LOOP --

            # -- defining output quantities
            dim = len(new_label)
            p = []  # p is the array with the substructures that will be accepted as such

            # -- START OF LOOP --
            for ii in range(0, dim):
                if ii == 0:  # Initialize before appending subsequent groups.
                    if new_label[ii] != -1:
                        p = new_label[ii]
                else:
                    if new_label[ii] != -1:
                        p1 = new_label[ii]
                        p = np.append(p, p1)
            # -- END OF LOOP --

            # -- defining output quantities
            dim_real = len(label_real)
            p2 = []  # p2 is the array with the final label of the substructures

            # -- START OF LOOP --
            for ii in range(0, dim):
                if ii == 0:  # Initialize before appending subsequent groups.
                    if new_label[ii] == -1:
                        p2 = -1
                    if new_label[ii] == 0:
                        p2 = 0
                else:
                    if new_label[ii] == -1:
                        p22 = -1
                    else:
                        for jj in range(0, dim_real):
                            if p[jj] == new_label[ii]:
                                p22 = label_real[jj]

                    p2 = np.append(p2, p22)
            # -- END OF LOOP --

            # -- defining output quantities
            dim_halos = label_central_substructure.size
            dim_sample = id_galaxy.size
            new_id = np.zeros(
                dim_sample
            )  # new_id is the final id for each galaxy in each substructure

            # -- changing the id of each galaxy in each substructure
            # -- START OF LOOP --
            for ii in range(dim_sample):
                for jj in range(dim_halos):
                    if id_galaxy[ii] == -1:
                        new_id[ii] = -1

                    if id_galaxy[ii] == label_central_substructure[jj]:
                        new_id[ii] = p2[jj]
            # -- END OF LOOP --

        # -- defining the final substructure id
        final_id = new_id

    # -- returning output quantity
    return final_id
