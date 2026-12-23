"""Read mock catalogues, select hosts and align saved labels with galaxy rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.stats import biweight_location

from astro_utils import host_scales

NOISE, CENTRAL = -1, -2
DEFAULT_FLAGS = dict(central=CENTRAL, noise=NOISE)
DEFAULT = Path("Data/galaxies_subhalos_zphot.cat")
HOST = "firstHaloInFOFGroupId"
MIN_SATELLITE = 4


def check_flags(flags):
    """Validate the reserved labels for one classification.

    Parameters
    ----------
    flags : dict
        Keys central and noise with distinct negative Python integers.

    Returns
    -------
    validated : dict
        Copy of the mapping after checking the signed 64-bit range.

    Raises
    ------
    ValueError
        If the keys, types or values violate the label convention.
    """
    if (set(flags) != {"central", "noise"}
            or any(type(v) is not int or not -(2**63) <= v < 0 for v in flags.values())
            or flags["central"] == flags["noise"]):
        raise ValueError("Use distinct negative int64 values for central and noise")
    return flags.copy()


def encode_predictions(labels, flags):
    """Translate native labels to the experiment's stored convention.

    Parameters
    ----------
    labels : ndarray, shape (R, G)
        Native integer labels for R runs and G concatenated galaxies.
    flags : dict
        Output codes for central and noise.

    Returns
    -------
    encoded : ndarray, shape (R, G)
        Original array for default codes, otherwise a recoded int64 copy.

    Notes
    -----
    Both masks use the original labels so exchanging the two codes is safe.
    """
    flags = check_flags(flags)
    if flags == DEFAULT_FLAGS:
        return labels
    encoded = labels.astype(np.int64)
    encoded[labels == CENTRAL] = flags["central"]
    encoded[labels == NOISE] = flags["noise"]
    return encoded


def load_catalogue(path=DEFAULT, *, photometry=False):
    """Read the whitespace-delimited catalogue in its original row order.

    Parameters
    ----------
    path : str or pathlib.Path
        Catalogue with a header and the columns listed in the README.
    photometry : bool, optional
        Also read mag_g and mag_r for the evaluation notebook.

    Returns
    -------
    catalogue : pandas.DataFrame
        One row per galaxy. IDs are int64 and measurements are float64.
    """
    ids = ["galaxyId", "haloId", HOST]
    columns = ids + ["RA", "DEC", "z_app", "log(m_200)"]
    if photometry:
        columns += ["mag_g", "mag_r"]
    return pd.read_csv(
        path,
        sep=r"\s+",
        usecols=columns,
        dtype={c: "int64" if c in ids else "float64" for c in columns},
    )


def select_hosts(catalogue, min_members=50, min_mass=14):
    """Apply the central richness and mass cuts before subsampling.

    Parameters
    ----------
    catalogue : pandas.DataFrame
        Full galaxy table from load_catalogue.
    min_members : int, optional
        Minimum number of rows belonging to the central halo.
    min_mass : float, optional
        Inclusive lower bound on log10(M200 / solar mass).

    Returns
    -------
    selected : pandas.DataFrame
        Host-indexed mass, total richness, satellite count and bin labels.

    Raises
    ------
    ValueError
        If no host passes or a selected central halo has inconsistent mass.

    Notes
    -----
    Central rows have haloId equal to firstHaloInFOFGroupId. Richness includes every
    galaxy in the host. Mass terciles come from the selected sample. Richness
    classes use fixed boundaries.
    """
    central = catalogue.haloId.eq(catalogue[HOST])
    stats = catalogue[central].groupby("haloId")["log(m_200)"].agg(
        ["size", "first", "nunique"]
    )
    selected = stats[(stats["size"] >= min_members) & (stats["first"] >= min_mass)]
    if selected.empty:
        raise ValueError("No hosts pass the sample cuts")
    if (selected["nunique"] != 1).any():
        raise ValueError("Inconsistent host mass")
    table = selected[["first"]].rename(columns={"first": "log_mass"})
    table.index.name = "host"
    table["richness"] = catalogue.groupby(HOST).size()
    # This count is metadata only. No reference labels enter the fit.
    sizes = catalogue[~central].groupby([HOST, "haloId"]).size()
    counts = sizes.ge(MIN_SATELLITE).groupby(level=0).sum()
    table["satellites"] = counts.reindex(table.index, fill_value=0)
    # Use the full eligible sample so a short run keeps the same mass bins.
    table["mass_bin"] = (
        pd.qcut(table.log_mass, 3, labels=["low", "intermediate", "high"])
        if table.log_mass.nunique() >= 3
        else "unbinned"
    )
    table["quintile"] = np.searchsorted([141, 177, 228, 317], table.richness) + 1
    return table


def reference_labels(group, flags=DEFAULT_FLAGS):
    """Label a single host using its halo identifiers.

    Parameters
    ----------
    group : pandas.DataFrame
        Galaxy rows from exactly one host.
    flags : dict, optional
        Reserved central and noise codes.

    Returns
    -------
    truth : ndarray, shape (N,)
        Central code, satellite halo ID for at least four members, or noise.
    """
    sizes = group.groupby("haloId").haloId.transform("size")
    return np.where(
        group.haloId == group[HOST],
        flags["central"],
        np.where(sizes >= MIN_SATELLITE, group.haloId, flags["noise"]),
    )


def host_arrays(catalogue, selected, *, evaluation=False,
                reference_flags=DEFAULT_FLAGS, prediction_flags=DEFAULT_FLAGS):
    """Prepare NumPy arrays without changing within-host galaxy order.

    Parameters
    ----------
    catalogue : pandas.DataFrame
        Full catalogue including magnitudes when evaluation is enabled.
    selected : pandas.DataFrame
        Host properties indexed by the desired host IDs.
    evaluation : bool, optional
        Include reference labels, flag mappings and photometry.
    reference_flags : dict, optional
        Codes used to create the reference labels.
    prediction_flags : dict, optional
        Codes used to interpret predictions during evaluation.

    Returns
    -------
    hosts : dict
        Host ID to record with galaxy_ids and redshifts of length N, xy of shape (N, 2)
        in degrees, centre coordinates in degrees, redshift z, scale in Mpc per degree
        and r200 in Mpc.

    Raises
    ------
    ValueError
        If a position or redshift is nonfinite or a flag mapping is invalid.
    """
    reference_flags = check_flags(reference_flags)
    prediction_flags = check_flags(prediction_flags)
    hosts = {}
    subset = catalogue[catalogue[HOST].isin(selected.index)]
    for key, group in subset.groupby(HOST, sort=False):
        xy = group[["RA", "DEC"]].to_numpy()
        redshifts = group.z_app.to_numpy()
        if not np.isfinite(xy).all() or not np.isfinite(redshifts).all():
            raise ValueError(f"Nonfinite coordinates or redshifts in host {key}")
        z, scale, r200 = host_scales(redshifts, selected.at[key, "log_mass"])
        arrays = {
            "id": key,
            "galaxy_ids": group.galaxyId.to_numpy(),
            "xy": xy,
            "redshifts": redshifts,
            "center": biweight_location(xy, axis=0),
            "z": z,
            "scale": scale,
            "r200": r200,
        }
        if evaluation:
            arrays.update(
                truth=reference_labels(group, reference_flags),
                reference_flags=reference_flags,
                prediction_flags=prediction_flags,
                mag_g=group.mag_g.to_numpy(),
                mag_r=group.mag_r.to_numpy(),
            )
        hosts[key] = arrays
    return hosts


def prediction_for_host(folder, method, host, repetition=0):
    """Extract one repetition for one host from a saved method archive.

    Parameters
    ----------
    folder : pathlib.Path or str
        Run directory containing hosts.csv and the method NPZ.
    method : str
        Exact saved method name without the file extension.
    host : dict
        Host record containing id and ordered galaxy_ids.
    repetition : int, optional
        Zero-based repetition index.

    Returns
    -------
    labels : ndarray, shape (N,)
        Copy of the stored labels in catalogue order.

    Raises
    ------
    ValueError
        If the repetition, host occurrence count or dimensions are invalid.
    AssertionError
        If the stored galaxy IDs differ from the host record.
    """
    with np.load(Path(folder) / (method + ".npz"), allow_pickle=False) as saved:
        ids = saved["hosts"]
        galaxies = saved["galaxies"]
        labels = saved["labels"]
        if not 0 <= repetition < len(labels):
            raise ValueError(f"{method} has repetitions 0 to {len(labels) - 1}")
        if np.count_nonzero(ids == host["id"]) != 1:
            raise ValueError("Expected one occurrence of the selected host")
        props = pd.read_csv(Path(folder) / "hosts.csv").set_index("host")
        sizes = props.loc[ids, "richness"].to_numpy()
        if sizes.sum() != len(galaxies) or labels.shape[1] != len(galaxies):
            raise ValueError("Inconsistent lengths in prediction archive")
        # An NPZ column is a galaxy, so host boundaries follow cumulative richness.
        start = sizes[:np.flatnonzero(ids == host["id"])[0]].sum()
        section = slice(start, start + len(host["galaxy_ids"]))
        np.testing.assert_array_equal(galaxies[section], host["galaxy_ids"])
        return labels[repetition, section].copy()
