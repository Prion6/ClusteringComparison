"""Physical scales for a flat cosmology with H0 = 67.3 km/s/Mpc and Ωm = 0.315."""

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.stats import biweight_location

COSMOLOGY = FlatLambdaCDM(H0=67.3, Om0=0.315)


def host_scales(redshifts, mass):
    """Convert host mass and galaxy redshifts to physical scales.

    Parameters
    ----------
    redshifts : array_like, shape (N,)
        Apparent redshifts of all host galaxies.
    mass : float
        Base-10 logarithm of M200 in solar masses.

    Returns
    -------
    z : float
        Biweight location of the redshifts.
    scale : float
        Angular diameter distance converted to Mpc per degree.
    r200 : float
        Radius in Mpc enclosing 200 times the critical density at z.
    """
    z = biweight_location(redshifts)
    scale = np.deg2rad(COSMOLOGY.angular_diameter_distance(z).value)
    # Use the critical density at the host redshift for the spherical mass definition.
    rho = COSMOLOGY.critical_density(z).to_value("Msun/Mpc3")
    r200 = (3 * 10**mass / (800 * np.pi * rho)) ** (1 / 3)
    return z, scale, r200


def los_vel(redshift_gal, redshift_clus):
    """Convert redshift differences to rest-frame line-of-sight velocities.

    Parameters
    ----------
    redshift_gal : array_like, shape (N,)
        Galaxy redshifts supporting elementwise subtraction.
    redshift_clus : float
        Host redshift used in both the offset and the factor 1 + z.

    Returns
    -------
    velocity : ndarray, shape (N,)
        Signed velocity offsets in km/s.
    """
    return 299792.458 * (redshift_gal - redshift_clus) / (1 + redshift_clus)
