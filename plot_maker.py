"""Render benchmark figures and host inspections from aligned measurements."""

import matplotlib.pyplot as plt
from astropy import units as u
from astropy.coordinates import SkyCoord
import numpy as np
import pandas as pd
from my_data_manager import DEFAULT_FLAGS, prediction_for_host
from cluster_utils import match_groups
from scipy.stats import pearsonr, spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess

from clustering_methods import METHODS, SHORT

TEAL = "#146865"
ORANGE = "#cc6328"
BLUE = "#2169a1"
PLOTS = {
    0: "host_ratios",
    1: "sky_positions",
    2: "host_overlay",
    11: "overlap_matrices",
    12: "metric_correlations",
    13: "within_host_correlations",
    14: "host_clouds",
    15: "prediction_check",
    16: "selection_comparison",
    3: "thresholds",
    4: "radial_recovery",
    5: "offset_recovery",
    6: "group_counts",
    7: "fragmentation",
    8: "colour_magnitude",
    9: "richness",
    10: "radial_count_ratio",
}


def save(fig, out, n):
    """Save a named figure in vector and raster formats.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Completed figure, left open for inline display.
    out : pathlib.Path
        Existing destination directory.
    n : int
        Key in PLOTS selecting the filename and export margins.

    Returns
    -------
    None
        Writes PDF and PNG files and sets the figure label.
    """
    name = PLOTS[n]
    fig.savefig(
        out / (name + ".pdf"), dpi=350, bbox_inches=None if n in (4, 5, 7) else "tight",
        pad_inches=.035 if n == 1 else .1,
    )
    fig.savefig(out / (name + ".png"), dpi=145, bbox_inches="tight")
    fig.set_label(name)


def examples(out, hosts, keys):
    """Show reference membership and the angular extent of R200.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    hosts : dict
        Evaluation records keyed by host ID.
    keys : sequence of int
        Host IDs in panel order.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Right ascension decreases to the right. The dashed boundary follows spherical
    offsets at R200 divided by the physical scale in Mpc per degree.
    """
    palette = ["#007d75", "#b34e20", "#6055a5", "#0872ab",
               "#a43f72", "#647811", "#76513a", "#008a9e"]
    size = (7.25, 2.65) if len(keys) > 1 else (3.3, 3.3)
    with plt.rc_context({"axes.linewidth": 0.6, "axes.spines.top": True,
                         "axes.spines.right": True, "axes.labelcolor": "black"}):
        fig, axes = plt.subplots(1, len(keys), figsize=size, squeeze=False)
        for ax, key in zip(axes.flat, keys):
            h = hosts[key]
            flags = h.get("reference_flags", DEFAULT_FLAGS)
            ra, dec = h["xy"].T
            labels = h["truth"]
            noise = labels == flags["noise"]
            central = labels == flags["central"]
            ax.scatter(ra[noise], dec[noise], s=5, facecolors="none", edgecolors="#858585",
                       linewidths=.55, alpha=.85, zorder=1)
            ax.scatter(ra[central], dec[central], marker="+", s=20, color="#485e6d",
                       linewidths=.75, alpha=.90, zorder=3)
            satellites = np.unique(labels[~(noise | central)])
            for i, label in enumerate(satellites):
                mask = labels == label
                ax.scatter(ra[mask], dec[mask], marker="^", s=29, color=palette[i % len(palette)],
                           edgecolors="white", linewidths=.5, zorder=5)

            # The host scale is in Mpc per degree. Sample a circle on the sky.
            x, y = h["center"]
            centre = SkyCoord(x, y, unit="deg")
            radius = h["r200"] / h["scale"]
            edge = centre.directional_offset_by(np.linspace(0, 360, 361) * u.deg, radius * u.deg)
            ax.plot(edge.ra.deg, edge.dec.deg, color="#282828", ls=(0, (4, 2)), lw=1, zorder=4)
            cos_dec = np.cos(centre.dec.radian)
            half = 1.12 * max(np.max(abs(ra - x)) * cos_dec, np.max(abs(dec - y)), radius)
            ax.set_xlim(x + half / cos_dec, x - half / cos_dec)
            ax.set_ylim(y - half, y + half)
            ax.set_aspect(1 / cos_dec, adjustable="box")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=8)
            ax.set_title(str(key), fontsize=10)
            ax.text(.04, .96, rf"$N_{{\rm gal}}={len(ra)}$", transform=ax.transAxes,
                    ha="left", va="top", fontsize=9, zorder=8)
        fig.subplots_adjust(left=.075 if len(keys) > 1 else .22, right=.995,
                            bottom=.18, top=.88, wspace=.23)
        fig.supxlabel("RA [deg]", fontsize=10, y=.015)
        fig.supylabel("Dec [deg]", fontsize=10, x=.006)
        save(fig, out, 1)


def thresholds(out, runs, methods):
    """Compare high-score fractions for area and membership overlap.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    runs : pandas.DataFrame
        One row per host, method and repetition from the evaluation notebook.
    methods : sequence of str
        Selected algorithm names in display order.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Each point is a mean of host-run percentages at the inclusive 0.80 threshold.
    Empty circles show area scores and filled diamonds show memberships.
    """
    from matplotlib.ticker import PercentFormatter

    order = [
        "DBSCAN",
        "DS+",
        "CALSAGOS",
        "HDBSCAN",
        "OPTICS",
        "AP",
        "AC",
        "BGMM",
        "K-means",
    ]
    methods = sorted(methods, key=lambda m: order.index(SHORT[m]))
    means = runs.groupby("method").mean(numeric_only=True).loc[methods]
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 4), sharey=True)
    y = np.arange(len(methods))
    for ax, k, title, upper, step in zip(
        axes,
        ["C", "P", "F1"],
        ["Completeness", "Purity", "F1 score"],
        [60, 25, 6],
        [10, 5, 2],
    ):
        a, b = means[f"area_{k}_80"], means[f"member_{k}_80"]
        ax.hlines(y, a, b, color=".55", lw=1)
        ax.scatter(
            a, y, s=119, facecolor="white", edgecolor="#914322", zorder=3, lw=1.5
        )
        ax.scatter(
            b, y, s=45, marker="D", color="#006961", edgecolor="#004c49", zorder=4
        )
        ax.set_title(title)
        upper = max(upper, np.ceil(max(a.max(), b.max()) / step) * step)
        # Leave space for markers at both endpoints on small catalogues.
        ax.set_xlim(-upper * 0.055, upper * 1.055)
        while upper / step > 6:
            step *= 2
        ax.set_xticks(np.arange(0, upper + 1, step))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
        ax.grid(axis="x", color=".92")
    axes[0].set_yticks(y, [SHORT[m] for m in methods])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.11, right=0.985, top=0.9, bottom=0.23, wspace=0.18)
    fig.text(
        0.55,
        0.12,
        "Percentage of predicted groups with score ≥ 0.8",
        ha="center",
        fontsize=8,
    )
    save(fig, out, 3)


def panels(methods):
    """Allocate a grid containing up to three columns.

    Parameters
    ----------
    methods : sequence of str
        Nonempty method list, one panel per entry.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the grid.
    axes : numpy.flatiter
        Axes in row-major order with unused panels hidden.
    """
    n = min(3, len(methods))
    rows = (len(methods) + n - 1) // n
    fig, axes = plt.subplots(
        rows, n, squeeze=False, figsize=(3.05 * n, 2.36 * rows), layout="constrained"
    )
    for ax in axes.flat[len(methods) :]:
        ax.set_visible(False)
    return fig, axes.flat


def trends(out, sat, methods, n):
    """Plot binned recovery or fragmentation and save the bin statistics.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    sat : pandas.DataFrame
        Satellite-level F1, centre offset in Mpc, normalized radius and fragmentation
        for each host-run.
    methods : sequence of str
        Selected algorithm names in display order.
    n : int
        4 for radial recovery, 5 for offset recovery or 7 for fragmentation.

    Returns
    -------
    bins_table : pandas.DataFrame
        Bin interval, median position, mean, standard deviation, count and method
        correlations. Empty if no points qualify.

    Notes
    -----
    The grey sample is for display only. Correlations use all eligible points.
    Fragmentation averages repetitions per satellite before fitting LOWESS.
    """
    x = "offset" if n == 5 else "radius"
    y = "fragments" if n == 7 else "f1"
    if n == 7:
        sat = sat.groupby(["method", "host", "satellite"], as_index=False)[
            ["radius", "fragments"]
        ].mean()
    if n in (4, 5):
        # Seeded sampling depends on row order. Assign each satellite its local
        # number before filtering, then order the keys as text (S1, S10, S2).
        groups = sat.groupby(["method", "host", "run"], sort=False)
        rank = groups.satellite.rank(method="dense")
        order = sat.assign(_batch=groups.ngroup(), _key=rank.astype(int).astype(str))
        sample_order = order.sort_values(["_batch", "_key"]).index
    if n == 5:
        sat = sat[sat.f1 > 0]
    edges = np.linspace(0, 0.2, 9) if n == 5 else np.array([0, 0.5, 1, 1.5, 2, 3, 5.0])
    if len(methods) == 9:
        fig, grid = plt.subplots(
            3, 3, figsize=(7.4, 5.8 if n == 7 else 6), sharex=True, sharey=True
        )
        fig.subplots_adjust(
            left=0.105 if n == 7 else 0.09,
            right=0.982,
            bottom=0.1,
            top=0.92,
            hspace=0.57 if n == 7 else 0.55,
            wspace=0.16 if n == 7 else 0.17,
        )
        axes = grid.flat
    else:
        fig, axes = panels(methods)
    summaries = []
    for ax, m in zip(axes, methods):
        frame = sat[(sat.method == m) & sat[x].between(0, edges[-1])].dropna(
            subset=[x, y]
        )
        if frame.empty:
            ax.set_title(SHORT[m] + " (no eligible pairs)")
            continue
        a, b = frame[x], frame[y]
        r = rho = np.nan
        if a.nunique() > 1 and b.nunique() > 1:
            r = pearsonr(a, b).statistic
            rho = spearmanr(a, b).statistic
        bins = edges.copy()
        bins[-1] = np.nextafter(bins[-1], np.inf)
        stats = frame.groupby(pd.cut(a, bins, right=False), observed=True).agg(
            x=(x, "median"), mean=(y, "mean"), sd=(y, "std"), n=(y, "size")
        )
        summaries.append(stats.assign(method=m, pearson=r, spearman=rho))
        if n == 7:
            ax.axhline(1, color="#89979c", ls=":", lw=0.8)
            if a.nunique() > 3:
                ax.plot(*lowess(b, a, frac=2 / 3, it=3).T, color="#176a72", lw=2.2)
            ax.scatter(
                stats.x,
                stats["mean"],
                color="#d67227",
                edgecolor="white",
                linewidth=0.55,
                s=31,
                zorder=4,
            )
        else:
            ordered = frame.loc[sample_order.intersection(frame.index, sort=False)]
            points = ordered.sample(min(700, len(ordered)), random_state=42)
            ax.scatter(
                points[x],
                points[y],
                s=3.4,
                alpha=0.30,
                linewidths=0,
                color="#555c60",
                rasterized=True,
            )
            stats = stats[stats.n >= (5 if n == 5 else 3)]
            ax.fill_between(
                stats.x,
                stats["mean"] - stats.sd,
                stats["mean"] + stats.sd,
                color="#80bcb5",
                lw=0,
                alpha=0.55,
            )
            ax.plot(
                stats.x,
                stats["mean"],
                "o-",
                color="#145d5a",
                ms=5.5,
                lw=1.7,
                mec="white",
                mew=0.65,
            )
            ax.set_ylim(-0.015, 1.015)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlim(0, edges[-1])
        ax.set_title(SHORT[m], loc="left", weight="bold", fontsize=10.5, pad=16)
        ax.text(
            0,
            1.035,
            rf"$r = {r:.2f}$    $\rho = {rho:.2f}$",
            transform=ax.transAxes,
            fontsize=8,
            color="#47565c",
        )
        if n == 7:
            ax.set_yticks([0.5, 1, 1.5, 2])
        if n == 5:
            ax.set_xticks(
                [0, 0.05, 0.1, 0.15, 0.2], ["0", "0.05", "0.10", "0.15", "0.20"]
            )
        else:
            ax.set_xticks(range(6))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6ecee", lw=0.6)
        ax.tick_params(labelsize=8, length=2.5, color="#819195")
        ax.spines[["bottom", "left"]].set_color("#a3afb3")
    if summaries:
        bins_table = pd.concat(summaries).reset_index()
        bins_table.to_csv(out / f"{PLOTS[n]}_bins.csv", index=False)
    fig.supxlabel(
        "Centre offset [Mpc]" if n == 5 else r"$R/R_{200}$", y=0.022, fontsize=11
    )
    fig.supylabel(
        "Qualifying groups per satellite" if n == 7 else "F1 score",
        x=0.015 if n == 7 else 0.009,
        fontsize=11,
    )
    save(fig, out, n)
    return bins_table if summaries else pd.DataFrame()


def ratios(out, runs, methods):
    """Plot predicted-to-reference group count quantiles on a base-two axis.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    runs : pandas.DataFrame
        One row per host, method and repetition from the evaluation notebook.
    methods : sequence of str
        Selected algorithm names in display order.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Reciprocal ratios are equidistant from unity. The intervals cover the central 50
    and 90 percent of valid ratios.
    """
    palette = dict(zip(METHODS, [
        "#4477AA", "#228833", "#66AA55", "#AA3377", "#EE7733",
        "#AA4499", "#777777", "#0099AA", "#CC3311",
    ]))
    values = runs.groupby("method").ratio.quantile([.05, .25, .5, .75, .95]).unstack().loc[methods]
    # Quantiles include zeros. Only positive values can set logarithmic axis limits.
    positive = values.to_numpy()
    positive = positive[positive > 0]
    lower = min(-3, int(np.floor(np.log2(positive.min())))) if positive.size else -3
    upper = max(1, int(np.ceil(np.log2(max(positive.max(), 1 / positive.min()))))) if positive.size else 1
    bound = 2.0 ** lower
    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    ax.axvline(1, color="grey", ls="--")
    for i, (method, row) in enumerate(values.iterrows()):
        lo, q1, mid, q3, hi = row
        if not np.isfinite(mid):
            continue
        colour = palette[method]
        for a, b, width in [(lo, hi, 1.5), (q1, q3, 7)]:
            ax.plot([max(bound, a), max(bound, b)], [i, i], color=colour,
                    lw=width, solid_capstyle="butt")
        if lo == 0:
            ax.plot(bound, i, "<", color=colour, clip_on=False)
        if mid > 0:
            ax.plot(mid, i, "o", mfc="white", mec=colour, mew=2, ms=7)
    ax.set_xscale("log", base=2)
    ticks = 2.0 ** np.arange(lower, upper + 1)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(range(len(methods)), [SHORT[m] for m in methods])
    ax.invert_yaxis()
    unity = -lower / (upper - lower)
    ax.text(unity / 2, 1.02, "Fewer predicted groups", transform=ax.transAxes, ha="center")
    ax.text((1 + unity) / 2, 1.02, "More predicted groups", transform=ax.transAxes, ha="center")
    ax.set_xlabel("Predicted groups / reference satellites")
    save(fig, out, 6)


def photometry(folder, out, h, runs):
    """Compare colour and magnitude distributions for one host.

    Parameters
    ----------
    folder : pathlib.Path
        Run directory containing DS+ and DBSCAN predictions.
    out : pathlib.Path
        Existing output directory for the generated files.
    h : dict
        Host with aligned galaxy IDs, labels and magnitudes.
    runs : pandas.DataFrame
        One row per host, method and repetition from the evaluation notebook.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Use the first repetition. The common colour scale represents g minus r. The
    reference central population is marked separately.
    """
    fig, axes = plt.subplots(
        1, 3, sharex=True, sharey=True, figsize=(9, 3.3), layout="constrained"
    )
    mag = h["mag_r"]
    colour = h["mag_g"] - mag
    for ax, m in zip(axes, ["DS+", "Reference", "DBSCAN"]):
        ax.scatter(mag, colour, s=9, color="#c4c7cb")
        if m == "Reference":
            keep = h["truth"] >= 0
            c = h["truth"] == h.get("reference_flags", DEFAULT_FLAGS)["central"]
            ax.scatter(mag[c], colour[c], marker="x", s=9, color="#303844")
        else:
            keep = prediction_for_host(folder, m, h) != h.get("prediction_flags", DEFAULT_FLAGS)["noise"]
            row = runs[(runs.host == h["id"]) & (runs.method == m) & (runs.run == 0)].iloc[
                0
            ]
            ax.text(
                0.03,
                0.96,
                f"$D_{{g-r}}$ = {row.colour:.3f}\n$D_r$ = {row.magnitude:.3f}",
                transform=ax.transAxes,
                va="top",
                bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
            )
        pts = ax.scatter(
            mag[keep],
            colour[keep],
            c=colour[keep],
            vmin=colour.min(),
            vmax=colour.max(),
            cmap="Spectral_r",
            marker="^",
            s=21,
        )
        ax.set_ylim(colour.min() - 0.05, colour.max() + 0.20)
        ax.set_title(m)
    fig.suptitle(f"Host {h['id']}  ·  Repetition 0", fontsize=11)
    fig.colorbar(pts, ax=axes, label="g − r")
    fig.supxlabel("r [mag]")
    fig.supylabel("g − r [mag]")
    save(fig, out, 8)


def richness(out, runs, methods):
    """Plot external score means and sample standard deviations by richness.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    runs : pandas.DataFrame
        One row per host, method and repetition from the evaluation notebook.
    methods : sequence of str
        Selected algorithm names in display order.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Each point pools valid host-run records within a fixed galaxy-count class.
    """
    fig, axes = panels(methods)
    for ax, m in zip(axes, methods):
        grouped = runs[runs.method == m].groupby("quintile")
        for metric, delta, c in [("ARI", -0.07, BLUE), ("VM", 0.07, ORANGE)]:
            means = grouped[metric].mean()
            ax.errorbar(
                means.index + delta,
                means,
                yerr=grouped[metric].std(),
                fmt="o-",
                color=c,
                label=metric,
                capsize=3,
                ms=4,
            )
        ax.set_title(SHORT[m], loc="left")
        ax.axhline(0, lw=0.6, color="gray")
        ax.set_xticks(range(1, 6))
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.21), max(hi, 0.55))
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    fig.supxlabel("Host richness quintile")
    fig.supylabel("Mean score ± 1 SD")
    save(fig, out, 9)


def configure():
    """Set shared Matplotlib fonts, spines and export defaults.

    Returns
    -------
    None
        Updates process-wide Matplotlib settings.
    """
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelcolor": "#23303a",
        }
    )


def gallery(out):
    """Build a local HTML index of available PNG files.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.

    Returns
    -------
    page : pathlib.Path
        Path to plots.html. Keep it beside the images for relative links.
    """
    images = "".join(
        f'<h2>{name.replace("_", " ").title()}</h2><img src="{name}.png" style="max-width:100%">'
        for name in PLOTS.values() if (out / (name + ".png")).exists()
    )
    page = out / "plots.html"
    page.write_text(
        '<!doctype html><meta charset="utf-8"><title>Clustering results</title>'
        '<body style="font-family:system-ui;margin:2rem auto;max-width:1050px">'
        '<h1>Clustering results</h1>' + images + '</body>', encoding="utf-8"
    )
    return page


def host_ratios(out, props):
    """Plot reference group counts per galaxy with and without the central halo.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    props : pandas.DataFrame
        Host ID, total richness and qualifying satellite count per host.

    Returns
    -------
    data : pandas.DataFrame
        Both ratios sorted by host ID and indexed by display position.
    """
    data = props[["host", "richness", "satellites"]].sort_values("host").reset_index(drop=True)
    data.index.name = "host_index"
    data["including_central"] = (data.satellites + 1) / data.richness
    data["satellites_only"] = data.satellites / data.richness
    data.to_csv(out / "host_ratios.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, sharey=True, layout="constrained")
    for ax, (field, colour, label) in zip(axes, [
        ("including_central", TEAL, "Satellites + central"),
        ("satellites_only", ORANGE, "Satellites only"),
    ]):
        ax.plot(data.index, data[field], lw=0.9, color=colour, alpha=.85,
                marker="o" if len(data) < 50 else None, label=label)
        i = data[field].idxmax()
        ax.scatter(i, data.at[i, field], color=colour, zorder=4)
        ax.set_title(f"{label}    ·    Maximum {data.at[i, field]:.6f} at host {data.at[i, 'host']}", loc="left")
        ax.grid(axis="y", color=".90")
    axes[0].set_ylim(bottom=0)
    axes[-1].set_xlabel("Host index (sorted by host ID)")
    fig.supylabel("Group count / total galaxies", fontsize=10)
    save(fig, out, 0)
    return data


def radial_counts(out, curves):
    """Plot the smoothed host count ratio at satellite radii.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    curves : pandas.DataFrame
        Output of radial_ratios with method, radius in R200 units and ratio.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.
    """
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for method, group in curves.groupby("method", sort=False):
        ax.plot(group.radius, group.ratio, label=SHORT[method])
    ax.axhline(1, ls="--", lw=0.8, color="gray")
    ax.set(xlabel=r"Satellite radius $R/R_{200}$", ylabel="Predicted groups / reference satellites")
    ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    save(fig, out, 10)


def _label_centres(ax, xy, points):
    """Place group annotations using offsets in display coordinates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target sky panel.
    xy : ndarray, shape (N, 2)
        Galaxy coordinates in degrees.
    points : list of tuple
        Centre in degrees, display key and colour for each group.

    Returns
    -------
    None
        Adds annotations and leader lines to the axes.
    """
    fig = ax.figure
    # Work in screen coordinates so offsets stay legible across different sky scales.
    occupied = [ax.transData.transform(p) for p, _, _ in points]
    galaxy_positions = ax.transData.transform(xy)
    for center, label, color in points:
        origin = ax.transData.transform(center)
        for radius in (17, 29, 43, 60, 80):
            offsets = radius * np.array([[1, 1], [-1, -1], [-1, 1], [1, -1],
                                         [0, 1], [0, -1], [1, 0], [-1, 0]])
            for offset in offsets:
                pos = origin + offset * fig.dpi / 72
                if not ax.bbox.padded(-13).contains(*pos):
                    continue
                near = np.abs(galaxy_positions - pos)
                if ((near[:, 0] < (31 if len(label) > 4 else 11)) & (near[:, 1] < 8)).any():
                    continue
                if all(abs(pos[0]-x) > 24 or abs(pos[1]-y) > 14 for x, y in occupied):
                    break
            else:
                continue
            break
        occupied.append(pos)
        ax.annotate(label, center, xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=8, weight="bold", color=color,
                    bbox=dict(fc="white", alpha=.9, ec="none", pad=.4),
                    arrowprops=dict(arrowstyle="-", color=color, lw=.65, shrinkB=4), zorder=5)


def plot_comparative_clusters(comparison, title="", focus_pair=None, basis="area"):
    """Draw reference, predicted and shared galaxy memberships on aligned axes.

    Parameters
    ----------
    comparison : dict
        Detailed result from calculate_overlap_metrics for one host.
    title : str, optional
        Heading for the selected host and repetition.
    focus_pair : tuple of str or None, optional
        Displayed reference and prediction keys to isolate, for example R3 and P3.
    basis : str, optional
        Use area or member F1 for the one-to-one assignment.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Three RA and Dec panels in degrees. Membership comes from labels even outside
        the fitted circles.

    Notes
    -----
    The assignment controls colours. The joint panel uses actual shared membership
    and includes any eligible predicted central group.
    """
    from matplotlib.colors import hsv_to_rgb, to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    xy = comparison["xy"]
    selected = {}
    if focus_pair is not None:
        if len(focus_pair) != 2:
            raise ValueError("Select one reference and one prediction, e.g. ('R3', 'P3')")
        for name, prefix, masks in zip(focus_pair, ("R", "P"), ("a", "b")):
            keys = [f"{prefix}{i + 1}" for i in range(len(comparison[masks]))]
            if name not in keys:
                raise ValueError(f"Unknown group {name}. Available groups: {keys}")
            selected[prefix] = keys.index(name)
        title += f"  ·  {focus_pair[0]} vs {focus_pair[1]}"

    # Pair colours follow the same one-to-one assignment as the matrices.
    # Unmatched predictions get new colours, even when labels happen to agree.
    matches = match_groups(comparison, basis)
    predicted = {j: i for i, j in matches.items()}
    next_colour = len(comparison["refs"])
    for j in range(len(comparison["preds"])):
        if j not in predicted:
            predicted[j] = next_colour
            next_colour += 1
    palette = ["#1262a2", "#cf591d", "#008575", "#9146ac", "#c12f61",
               "#928014", "#4753bc", "#8b4d32", "#62a038", "#008bb0"]
    for i in range(len(palette), next_colour):
        palette.append(hsv_to_rgb([(i * .618034) % 1, .78, .72]))

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.055, right=.985, bottom=.17, top=.85, wspace=.075)
    fig.suptitle(title, y=.98, fontsize=13, weight="bold")
    # Intersect actual galaxy memberships, independent of the F1 assignment.
    if selected:
        shared = comparison["a"][selected["R"]] & comparison["b"][selected["P"]]
    else:
        # Prediction masks already exclude noise and retain the predicted central group.
        shared = comparison["a"].any(axis=0) & comparison["b"].any(axis=0)
    joint = axes[2]
    joint_points = []
    labels = []
    panels = [
        ("Reference substructures", "R", "a", "rc", "r", "-"),
        ("Predicted groups", "P", "b", "pc", "s", "--"),
    ]
    for ax, (heading, prefix, masks, centres, widths, style) in zip(axes, panels):
        groups = comparison[masks]
        indices = [selected[prefix]] if selected else list(range(len(groups)))
        other = ~groups[indices].any(axis=0)
        ax.scatter(*xy[other].T, color="#a3aebd", s=11, lw=0, alpha=.8, zorder=2)
        points = []
        for i in indices:
            color = palette[i if prefix == "R" else predicted[i]]
            center, radius = comparison[centres][i], comparison[widths][i]
            galaxies = xy[groups[i]]
            ax.add_patch(Circle(center, radius, fc=(*to_rgb(color), .075),
                                ec=color, lw=1.5, ls=style))
            ax.scatter(*galaxies.T, s=26, color=color, edgecolors="white",
                       linewidth=.45, zorder=3)
            ax.scatter(*center, color=color, marker="o" if prefix == "R" else "X", s=100,
                       edgecolor="white", linewidth=1, zorder=4)
            key = f"{prefix}{i + 1}"
            if prefix == "P" and comparison["preds"][i] == comparison["predicted_central"]:
                key += " (central)"
            points.append((center, key, color))
            joint.add_patch(Circle(center, radius, fc="none", ec=color, lw=1.4, ls=style))
            joint.plot(*center, marker="o" if prefix == "R" else "x",
                       mec="white" if prefix == "R" else color,
                       color=color, ms=9, mew=1 if prefix == "R" else 1.8, ls="none", zorder=4)
            joint_points.append((center, key, color))
            if prefix == "R":
                joint.scatter(*xy[groups[i] & shared].T, marker="D", color=color, s=35,
                              edgecolors="white", linewidth=.6, zorder=3)
        labels.append(points)
        ax.set_title(heading, fontsize=11, weight="bold", pad=10)
    labels.append(joint_points)
    joint.set_title(f"Shared galaxies ({shared.sum()})", fontsize=11, weight="bold", pad=10)
    for ax in axes:
        ax.set(xlabel="RA [deg]", aspect="equal")
        ax.ticklabel_format(useOffset=False)
        ax.grid(color="#e7ebef", lw=.6)
        ax.set_axisbelow(True)

    # Include both sets of circles, even when a radius extends beyond the data.
    bounds = np.vstack([ax.dataLim.get_points() for ax in axes[:2]])
    mid = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    half = max(np.ptp(bounds, axis=0).max() * .545, 1e-6)
    axes[0].set(xlim=(mid[0] - half, mid[0] + half),
                ylim=(mid[1] - half, mid[1] + half), ylabel="Dec [deg]")
    fig.canvas.draw()
    for ax, points in zip(axes, labels):
        _label_centres(ax, xy[shared] if ax is joint else xy, points)
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", color="#a3aebd", label="Other galaxies"),
        Line2D([], [], ls="-", marker="o", color="#37465a", label="Reference"),
        Line2D([], [], ls="--", marker="x", color="#37465a", label="Prediction"),
        Line2D([], [], ls="", marker="D", color="#37465a", label="Shared galaxy"),
    ], loc="lower center", bbox_to_anchor=(.5, .045), frameon=False, ncols=4)
    label = "area" if basis == "area" else "membership"
    fig.text(.5, .02, f"Shared colours indicate one-to-one matches by {label} F1. Diamonds use the reference group colour.",
             ha="center", fontsize=9, color="#42526a")
    return fig


def plot_overlap_metrics(comparison, basis="area", title=""):
    """Show shared counts, completeness, purity and F1 by group pair.

    Parameters
    ----------
    comparison : dict
        Detailed result from calculate_overlap_metrics for one host.
    basis : str, optional
        Use area or member F1 for the one-to-one assignment.
    title : str, optional
        Heading for the selected host and repetition.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Four matrices with the positive one-to-one assignments outlined, or an
        explanatory panel if either axis is empty.
    """
    from matplotlib.patches import Rectangle

    pairs = match_groups(comparison, basis)
    shared = comparison["common"]
    nr, npred = shared.shape
    if not nr or not npred:
        fig, ax = plt.subplots(figsize=(8, 1.6), layout="constrained")
        ax.set_axis_off()
        ax.set_title(title, weight="bold")
        ax.text(.5, .5, f"No pairs to score · {nr} reference satellites · {npred} predicted groups",
                ha="center", va="center")
        return fig
    width = min(22, max(8.8, 1.03 * npred + 2))
    height = min(20, max(5.6, .75 * nr + 3.3))
    fig, grid = plt.subplots(2, 2, figsize=(width, height), layout="constrained")
    label = "Disc area" if basis == "area" else "Galaxy membership"
    fig.suptitle(f"{title}\n{label}  ·  Orange outlines mark the one-to-one F1 assignment",
                 fontsize=11)
    for ax, values, name in zip(grid.flat, [shared, *comparison[basis]],
                                ["Shared galaxies", "Completeness", "Purity", "F1"]):
        counts = name == "Shared galaxies"
        upper = max(1, shared.max()) if counts else 1
        ax.imshow(values, vmin=0, vmax=upper, cmap="Blues", aspect="auto",
                  interpolation="nearest")
        ax.set_title(name, loc="left", weight="bold")
        ax.set_xticks(range(npred), [f"P{i+1}" for i in range(npred)],
                      rotation=90 if npred > 14 else 0)
        ax.set_yticks(range(nr), [f"R{i+1}" for i in range(nr)])
        ax.tick_params(length=0, labelsize=8)
        ax.set_xticks(np.arange(npred + 1) - .5, minor=True)
        ax.set_yticks(np.arange(nr + 1) - .5, minor=True)
        ax.grid(which="minor", color="white", lw=1)
        ax.tick_params(which="minor", length=0)
        if npred <= 24 and nr <= 24:
            for (i, j), value in np.ndenumerate(values):
                text = str(value) if counts else f"{value:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=8,
                        color="white" if value / upper > .55 else "#183451")
        for i, j in pairs.items():
            ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False,
                                   lw=2, ec="#ed8426", zorder=5))
    return fig


def correlation_maps(out, by_method):
    """Compare per-method Pearson and Spearman associations across hosts.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    by_method : pandas.DataFrame
        Coefficient table from metric_correlations with hosts and host_runs scopes. Only
        the hosts scope is plotted.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.
    """
    data = by_method[by_method.scope == "hosts"]
    methods = data.method.unique()
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.8 + .43 * len(methods)),
                             layout="constrained", sharey=True)
    for ax, stat, title in zip(axes, ["pearson", "spearman"], ["Pearson r", "Spearman ρ"]):
        table = data.pivot(index="method", columns=["external", "internal"], values=stat)
        keys = [(e, i) for e in ("ARI", "VM") for i in ("SS", "CHI", "DBI")]
        values = table.loc[methods, keys].to_numpy()
        image = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xticks(range(6), [f"{i}\n{e}" for e, i in keys])
        ax.set_yticks(range(len(methods)), [SHORT[m] for m in methods])
        ax.axvline(2.5, color="white", lw=3)
        ax.tick_params(length=0)
        for (row, col), value in np.ndenumerate(values):
            text = f"{value:+.2f}" if np.isfinite(value) else "—"
            ax.text(col, row, text, ha="center", va="center", fontsize=9,
                    color="white" if abs(value) > .58 else "#122939")
    fig.colorbar(image, ax=axes, shrink=.8, label="Correlation")
    fig.suptitle("Across hosts within each algorithm", fontsize=13)
    save(fig, out, 12)


def within_host_correlations(out, by_host):
    """Plot the spread of rank agreement across individual hosts.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    by_host : pandas.DataFrame
        Host-level Spearman correlations across algorithms. Undefined values are
        omitted.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.
    """
    fig, ax = plt.subplots(figsize=(8.6, 3.8), layout="constrained")
    ax.axvline(0, color="#6c767c", ls="--", lw=1)
    labels = []
    for i, ((external, internal), group) in enumerate(
            by_host.groupby(["external", "internal"], sort=False)):
        values = group.spearman.dropna()
        labels.append(f"{internal} × {external}   ({len(values)})")
        if values.empty:
            continue
        q05, q25, median, q75, q95 = values.quantile([.05, .25, .5, .75, .95])
        color = TEAL if external == "ARI" else ORANGE
        ax.hlines(i, q05, q95, color=color, lw=1.5)
        ax.hlines(i, q25, q75, color=color, lw=7)
        ax.plot(median, i, "o", mfc="white", mec=color, mew=2, ms=7)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman ρ across algorithms within a host")
    ax.set_title("Median, middle 50% and middle 90% of host correlations", pad=10)
    save(fig, out, 13)


def host_clouds(out, points, summary, internal, external):
    """Show host means with descriptive fits and equal-count bin medians.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    points : pandas.DataFrame
        Host means and predictions from host_regression.
    summary : pandas.DataFrame
        Regression results indexed by method.
    internal : str
        Predictor name. CHI uses a logarithmic horizontal axis.
    external : str
        Measured target, ARI or VM.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    The line uses all eligible hosts. The orange medians summarize the point cloud
    without assuming a linear trend.
    """
    from matplotlib.ticker import NullFormatter

    fig, axes = panels(summary.index)
    for ax, method in zip(axes, summary.index):
        data = points[points.method == method].sort_values(internal)
        rho = summary.at[method, "spearman"]
        ax.set_title(SHORT[method], loc="left", weight="bold")
        ax.set_title(f"ρ = {rho:.2f}" if np.isfinite(rho) else "ρ undefined", loc="right")
        if data.empty:
            continue
        if internal == "CHI":
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.scatter(data[internal], data[external], s=8, color=BLUE, alpha=.23, lw=0,
                   rasterized=True)
        ax.plot(data[internal], data.fitted, "--", color="#1e3348", lw=1.4)
        if len(data) >= 10:
            bins = np.array_split(np.arange(len(data)), min(10, len(data) // 5))
            medians = np.array([data.iloc[idx][[internal, external]].median() for idx in bins])
            ax.plot(*medians.T, "o-", color=ORANGE, lw=1.6, ms=4)
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel(internal + (" (log scale)" if internal == "CHI" else ""))
    fig.supylabel(external)
    fig.suptitle("Host scores   ·   Dashed linear fit and orange bin medians")
    save(fig, out, 14)


def prediction_check(out, points, summary, external):
    """Compare held-out predictions with measured scores on common axes.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    points : pandas.DataFrame
        Host means and predictions from host_regression.
    summary : pandas.DataFrame
        Regression results indexed by method.
    external : str
        Measured target, ARI or VM.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    The diagonal indicates perfect prediction. Panel percentages compare held-out
    mean squared error with predicting the training mean.
    """
    data = points.dropna(subset=["prediction"])
    bounds = data[["prediction", external]].to_numpy()
    lo, hi = bounds.min(), bounds.max()
    margin = max(.02, .04 * (hi - lo))
    fig, axes = panels(summary.index)
    for ax, method in zip(axes, summary.index):
        sample = data[data.method == method]
        change = summary.at[method, "reduction_pct"]
        ax.set_title(SHORT[method], loc="left", weight="bold")
        ax.set_title(f"{change:+.1f}%" if np.isfinite(change) else "—", loc="right")
        ax.plot([lo, hi], [lo, hi], "--", color="#65798a", lw=1)
        ax.scatter(sample[external], sample.prediction, s=8, color=TEAL,
                   alpha=.24, lw=0, rasterized=True)
        ax.set(xlim=(lo - margin, hi + margin), ylim=(lo - margin, hi + margin))
        ax.grid(alpha=.15)
    fig.supxlabel("Measured " + external)
    fig.supylabel("Predicted " + external)
    fig.suptitle("Held-out hosts   ·   Percentage reduction in mean squared error")
    save(fig, out, 15)


def selection_comparison(out, detail):
    """Compare selection rules using paired differences from the fixed method.

    Parameters
    ----------
    out : pathlib.Path
        Existing output directory for the generated files.
    detail : pandas.DataFrame
        Nonempty held-out host scores from selection_scores.

    Returns
    -------
    None
        Writes the figure as PDF and PNG and leaves it open for display.

    Notes
    -----
    Intervals summarize host differences. They are descriptive percentiles, not
    confidence intervals.
    """
    targets = detail.target.unique()
    fig, axes = plt.subplots(1, len(targets), figsize=(9.6, 3.6), sharey=True,
                             squeeze=False, layout="constrained")
    labels = ["Random expectation", "Highest SS", "Highest CHI", "Lowest DBI"]
    for ax, target in zip(axes.flat, targets):
        host = detail[detail.target == target]
        diff = host[["random", "SS", "CHI", "DBI"]].sub(host.fixed, axis=0)
        ax.axvline(0, color="#536575", ls="--", lw=1)
        for i, (_, values) in enumerate(diff.items()):
            a, b, c, d, e = values.quantile([.05, .25, .5, .75, .95])
            ax.hlines(i, a, e, color=TEAL, lw=1.5)
            ax.hlines(i, b, d, color=TEAL, lw=8)
            ax.plot(c, i, "o", color=TEAL, mfc="white", ms=6, mew=1.5)
            ax.plot(values.mean(), i, "D", color=ORANGE, ms=5, zorder=5)
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.5, -.5)
        ax.set_title(f"{target}   ·   {len(host)} hosts")
        ax.grid(axis="x", alpha=.15)
    fig.supxlabel("Score difference from the fixed method selected on training hosts")
    fig.suptitle("Algorithm choice   ·   Orange diamond = mean, open circle = median")
    save(fig, out, 16)
