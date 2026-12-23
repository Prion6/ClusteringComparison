"""Physical scales and rest-frame velocities for a galaxy cluster."""

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.stats import biweight_location

COSMOLOGY = FlatLambdaCDM(H0=67.3, Om0=0.315)


def host_scales(redshifts, mass):
    """Return centre redshift, Mpc per degree and R200 in Mpc for log10 mass."""
    z = biweight_location(redshifts)
    scale = np.deg2rad(COSMOLOGY.angular_diameter_distance(z).value)
    rho = COSMOLOGY.critical_density(z).to_value("Msun/Mpc3")
    r200 = (3 * 10**mass / (800 * np.pi * rho)) ** (1 / 3)
    return z, scale, r200


def los_vel(redshift_gal, redshift_clus):
    """Rest-frame line-of-sight velocity in km/s."""
    return 299792.458 * (redshift_gal - redshift_clus) / (1 + redshift_clus)
