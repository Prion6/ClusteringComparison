"""Catalogue selection, host properties and evaluation labels."""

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
    """Reserve two negative integers outside the range of ordinary group IDs."""
    if (set(flags) != {"central", "noise"}
            or any(type(v) is not int or not -(2**63) <= v < 0 for v in flags.values())
            or flags["central"] == flags["noise"]):
        raise ValueError("Use distinct negative int64 values for central and noise")
    return flags.copy()


def encode_predictions(labels, flags):
    """Translate native estimator flags simultaneously, including swapped values."""
    flags = check_flags(flags)
    if flags == DEFAULT_FLAGS:
        return labels
    encoded = labels.astype(np.int64)
    encoded[labels == CENTRAL] = flags["central"]
    encoded[labels == NOISE] = flags["noise"]
    return encoded


def load_catalogue(path=DEFAULT, *, photometry=False):
    """Read the original rows. Only evaluation needs g and r magnitudes."""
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
    """Select by central membership and mass before any optional subsampling."""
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
    table["mass_bin"] = (
        pd.qcut(table.log_mass, 3, labels=["low", "intermediate", "high"])
        if table.log_mass.nunique() >= 3
        else "unbinned"
    )
    table["quintile"] = np.searchsorted([141, 177, 228, 317], table.richness) + 1
    return table


def reference_labels(group, flags=DEFAULT_FLAGS):
    """Mark central rows and small subhaloes within a single host."""
    sizes = group.groupby("haloId").haloId.transform("size")
    return np.where(
        group.haloId == group[HOST],
        flags["central"],
        np.where(sizes >= MIN_SATELLITE, group.haloId, flags["noise"]),
    )


def host_arrays(catalogue, selected, *, evaluation=False,
                reference_flags=DEFAULT_FLAGS, prediction_flags=DEFAULT_FLAGS):
    """Keep catalogue order within groups and materialize only selected hosts."""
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
    """Extract a saved host slice and verify its row order before plotting."""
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
        start = sizes[:np.flatnonzero(ids == host["id"])[0]].sum()
        section = slice(start, start + len(host["galaxy_ids"]))
        np.testing.assert_array_equal(galaxies[section], host["galaxy_ids"])
        return labels[repetition, section].copy()
