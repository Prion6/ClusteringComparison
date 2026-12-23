"""Evaluate individual host fits, summarize recovery and compare validation scores."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess
from astropy.coordinates import angular_separation
from cluster_utils import calculate_overlap_metrics, distance_match, membership_pairs, scores
from my_data_manager import DEFAULT_FLAGS
from scipy.stats import ks_2samp
from sklearn import metrics


def validation(host, labels):
    """Measure external agreement, spatial structure and photometric differences.

    Parameters
    ----------
    host : dict
        Evaluation record with truth, xy in degrees and g and r magnitudes.
    labels : ndarray, shape (N,)
        Predicted groups aligned with host galaxies.

    Returns
    -------
    row : dict
        Defined ARI, VM, SS, CHI, DBI and two-sample KS statistics. Missing keys
        indicate insufficient data.

    Notes
    -----
    ARI and V-measure exclude reference central galaxies. Spatial metrics use every
    row when there are between 2 and N − 1 distinct labels. KS tests compare
    reference satellites with non-noise predictions and require three finite values
    per sample.
    """
    keep = host["truth"] != host.get("reference_flags", DEFAULT_FLAGS)["central"]
    row = {}
    if keep.any():
        row["ARI"] = metrics.adjusted_rand_score(host["truth"][keep], labels[keep])
        row["VM"] = metrics.v_measure_score(host["truth"][keep], labels[keep])
    if 1 < len(np.unique(labels)) < len(labels):
        row["SS"] = metrics.silhouette_score(host["xy"], labels)
        row["CHI"] = metrics.calinski_harabasz_score(host["xy"], labels)
        row["DBI"] = metrics.davies_bouldin_score(host["xy"], labels)
    f = host
    for name, v in [("colour", f["mag_g"] - f["mag_r"]), ("magnitude", f["mag_r"])]:
        a = v[(host["truth"] >= 0) & np.isfinite(v)]
        b = v[(labels != host.get("prediction_flags", DEFAULT_FLAGS)["noise"]) & np.isfinite(v)]
        if min(len(a), len(b)) >= 3:
            row[name] = ks_2samp(a, b, method="asymp").statistic
    return row


def evaluate(host, labels, method, *, allow_noise_match=True):
    """Score a single host, algorithm and repetition.

    Parameters
    ----------
    host : dict
        Host prepared with evaluation enabled, including positions, physical scales,
        truth and magnitudes.
    labels : ndarray, shape (N,)
        Predictions in catalogue order, including contaminants.
    method : str
        Method name controlling additional DS+ and CALSAGOS comparisons.
    allow_noise_match : bool, optional
        Permit a noise partner when maximizing membership F1 per satellite.

    Returns
    -------
    row : dict
        Host metrics. Threshold fractions are percentages. The count ratio is undefined
        without reference satellites.
    satellites : list of dict
        Satellite ID, radius in units of R200, best F1, offset in Mpc, fragment count
        and selected partner per reference satellite.

    Notes
    -----
    For detection, maximize each metric independently down each prediction column. A
    reference may qualify several predictions. For satellite recovery, maximize
    across each reference row. DS+ additionally counts recovered galaxies. CALSAGOS
    uses a separate distance assignment.
    """
    pairs = calculate_overlap_metrics(
        host["xy"], host["truth"], labels, details=True,
        prediction_flags=host.get("prediction_flags", DEFAULT_FLAGS),
    )
    refs, preds = pairs["refs"], pairs["preds"]
    a, b, common = pairs["a"], pairs["b"], pairs["common"]
    rc, pc = pairs["rc"], pairs["pc"]
    member, area = pairs["member"], pairs["area"]
    nr, npred = len(refs), len(preds)
    row = validation(host, labels)
    row.update(n_ref=nr, n_pred=npred, ratio=npred / nr if nr else np.nan)
    # Each prediction selects its own best satellite separately for each statistic.
    for name, matrix in [("member", member), ("area", area)]:
        for metric, best in zip(("C", "P", "F1"), matrix.max(axis=1, initial=0)):
            for t in (0.8, 0.5):
                row[f"{name}_{metric}_{int(t * 100)}"] = (
                    100 * np.count_nonzero(best >= t) / max(1, npred)
                )
    f1 = member[2]
    # Convert projected degrees to Mpc before normalizing by the host radius.
    radius = np.linalg.norm(rc - host["center"], axis=1) * host["scale"] / host["r200"]
    # Noise can win a best match but does not count as a detection.
    high, matches = membership_pairs(host, labels, a, rc, {}, allow_noise_match=allow_noise_match)
    row["member_F1_80"] = high
    satellites = [
        {
            "satellite": ref,
            "radius": rad,
            "f1": score,
            "offset": offset,
            "fragments": fragments,
            "partner": partner,
        }
        for ref, rad, (score, offset, fragments, partner) in zip(
            refs, radius, matches, strict=True
        )
    ]
    if method == "DS+":
        row["galaxy_C"] = common.sum() / a.sum() if nr else np.nan
        row["galaxy_P"] = common.sum() / b.sum() if npred else np.nan
    if method == "CALSAGOS":
        # The literature comparison uses great-circle distances, unlike the radial analysis.
        # Only this comparison imposes a three-member predicted minimum.
        eligible = b.sum(axis=1) >= 3
        npred = int(eligible.sum())
        pc, f1, common = pc[eligible], f1[:, eligible], common[:, eligible]
        dist = (
            np.rad2deg(
                angular_separation(*np.deg2rad(rc.T[:, :, None]), *np.deg2rad(pc.T))
            )
            * host["scale"]
        )
        for limit, shared in [(0.2, False), (0.5, False), (0.5, True)]:
            pairs = distance_match(dist, f1, common, limit, shared)
            n = len(pairs)
            key = f"{limit}_" + ("shared" if shared else "all")
            row[key + "_C"] = n / nr if nr else np.nan
            row[key + "_P"] = n / npred if npred else np.nan
            row[key + "_F1"] = 2 * n / (nr + npred) if nr + npred else np.nan
            row[key + "_empty"] = sum(common[i, j] == 0 for i, j in pairs)
            row[key + "_pairs"] = n
    return row, satellites


def summarize(runs, props, out):
    """Export sample properties, validation tables and recovery summaries.

    Parameters
    ----------
    runs : pandas.DataFrame
        One row per host, method and repetition, including mass and richness bins.
        Missing validation columns are added in place as NaN.
    props : pandas.DataFrame
        Host properties including log mass, R200 in Mpc and redshift.
    out : pathlib.Path
        Existing destination for CSV tables.

    Returns
    -------
    None
        Writes tables to disk.

    Notes
    -----
    Counts exclude undefined scores. Internal indices use population standard
    deviations. Other dispersions use sample standard deviations. DS+ and CALSAGOS
    comparisons average repetitions within hosts first.
    """
    props[["log_mass", "r200", "z", "richness", "satellites"]].describe().to_csv(
        out / "sample.csv"
    )
    for metric in ["ARI", "VM", "SS", "CHI", "DBI", "colour", "magnitude"]:
        if metric not in runs:
            runs[metric] = np.nan

    def table(name, columns, groups=None):
        """Write per-method means, dispersions and valid counts by optional strata."""
        data = runs.groupby(["method"] + (groups or []), sort=False)[columns].agg(
            ["mean", "std", "count"]
        )
        data.columns = ["_".join(c) for c in data.columns]
        # The internal dispersions use population SD.
        for col in set(columns) & {"SS", "CHI", "DBI"}:
            data[col + "_std"] = runs.groupby("method", sort=False)[col].std(ddof=0)
        data.to_csv(out / (name + ".csv"))
        return data

    table("external_indices", ["ARI", "VM"])
    table("validation", ["seconds", "ARI", "VM", "SS", "CHI", "DBI"])
    table("photometry", ["colour", "magnitude"])
    table("mass_ari", ["ARI"], ["mass_bin"])
    table("mass_v_measure", ["VM"], ["mass_bin"])
    table("richness", ["ARI", "VM"], ["quintile"])
    groups = runs.groupby("method", sort=False)
    groups.ratio.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().to_csv(
        out / "count_ratios.csv"
    )
    columns = [c for c in runs if c.startswith(("member_", "area_"))]
    groups[columns].mean().to_csv(out / "threshold_percent.csv")
    if "galaxy_C" in runs:
        ds = runs[runs.method == "DS+"].groupby("host")[["galaxy_C", "galaxy_P"]].mean()
        ds.agg(["mean", "std", "count"]).to_csv(out / "dsplus_galaxies.csv")
    if "0.2_all_C" in runs:
        cal = runs[runs.method == "CALSAGOS"].groupby("host").mean(numeric_only=True)
        restricted = cal.log_mass.between(14.7, 15.5) & cal.z.between(0.038, 0.575)
        records = []
        for sample, frame in [("All", cal), ("Restricted", cal[restricted])]:
            for key in ["0.2_all", "0.5_all", "0.5_shared"]:
                pairs = frame[key + "_pairs"].sum()
                record = dict(sample=sample, hosts=len(frame), rule=key)
                for metric in ["C", "P", "F1"]:
                    # Each host has equal weight after averaging its repetitions.
                    values = frame[key + "_" + metric]
                    record[metric] = values.median()
                    record[metric + "_mean"] = values.mean()
                    record[metric + "_count"] = values.count()
                record["no_shared_fraction"] = (
                    frame[key + "_empty"].sum() / pairs if pairs else np.nan
                )
                records.append(record)
        pd.DataFrame(records).to_csv(out / "calsagos_distance.csv", index=False)


def radial_ratios(runs, satellites, out):
    """Smooth the host count ratio against individual satellite radii.

    Parameters
    ----------
    runs : pandas.DataFrame
        Host, method, run and predicted-to-reference count ratio.
    satellites : pandas.DataFrame
        Satellite records with the same keys and projected radius in R200 units.
    out : pathlib.Path
        Destination for radial_count_ratio.csv when curves exist.

    Returns
    -------
    curves : pandas.DataFrame
        Smoothed values on 150 radii per eligible method and the Spearman coefficient on
        the underlying points. Empty if no curve qualifies.

    Notes
    -----
    A host contributes one point for each reference satellite after averaging runs.
    The common host ratio is not a local count within a radial shell.
    """
    if satellites.empty:
        return pd.DataFrame()
    keys = ["method", "host", "run"]
    # A host ratio repeats once per satellite. Hosts with no satellites contribute no rows.
    points = satellites.merge(runs[keys + ["ratio"]], on=keys, validate="many_to_one")
    points = points.groupby(["method", "host", "satellite"], as_index=False)[
        ["ratio", "radius"]
    ].mean()
    curves = []
    for method, group in points.groupby("method"):
        x, y = group.radius, group.ratio
        if x.nunique() < 4 or y.nunique() < 2:
            continue
        # Evaluate on a fixed grid to avoid storing duplicate radii across runs.
        radii = np.linspace(x.min(), x.max(), 150)
        trend = lowess(y, x, frac=2 / 3, it=3, xvals=radii)
        curves.append(
            pd.DataFrame(
                {
                    "method": method,
                    "radius": radii,
                    "ratio": trend,
                    "spearman": spearmanr(x, y).statistic,
                }
            )
        )
    if curves:
        result = pd.concat(curves, ignore_index=True)
        result.to_csv(out / "radial_count_ratio.csv", index=False)
        return result
    return pd.DataFrame()


def metric_correlations(runs, out):
    """Compare paired internal and external scores at three levels.

    Parameters
    ----------
    runs : pandas.DataFrame
        Host and method IDs with SS, CHI, DBI, ARI and VM per repetition.
    out : pathlib.Path
        Directory for method and host correlation tables.

    Returns
    -------
    by_method : pandas.DataFrame
        Pearson and Spearman coefficients by method across host averages and across
        individual repetitions.
    by_host : pandas.DataFrame
        Correlations across available methods within each host.

    Notes
    -----
    Only finite pairs from the same repetition enter a host mean. Fewer than three
    pairs or constant scores give undefined correlations. DBI retains its original
    direction.
    """
    rows, within = [], []
    for internal in ("SS", "CHI", "DBI"):
        for external in ("ARI", "VM"):
            pair = [internal, external]
            data = runs.reindex(columns=["method", "host", *pair])
            data = data.replace([np.inf, -np.inf], np.nan).dropna()
            # Average only repetitions in which both scores are defined.
            means = data.groupby(["method", "host"], sort=False, as_index=False)[pair].mean()
            for scope, frame in [("hosts", means), ("host_runs", data)]:
                for method in runs.method.unique():
                    group = frame.loc[frame.method == method, pair]
                    rows.append({
                        "method": method, "scope": scope,
                        "internal": internal, "external": external, "n": len(group),
                        "pearson": group.corr(min_periods=3).iloc[0, 1],
                        "spearman": group.corr(method="spearman", min_periods=3).iloc[0, 1],
                    })

            # Within a host, compare only methods with both indices available.
            groups = means.groupby("host")[pair]
            counts = means.groupby("host").size()
            values = pd.DataFrame({"methods": counts})
            for stat in ("pearson", "spearman"):
                if not means.empty:
                    matrix = groups.corr(method=stat, min_periods=3)
                    values[stat] = matrix.xs(internal, level=1)[external]
                else:
                    values[stat] = np.nan
            within.append(values.reset_index().assign(internal=internal, external=external))

    by_method = pd.DataFrame(rows)
    by_host = pd.concat(within, ignore_index=True)
    by_method.to_csv(out / "metric_correlations.csv", index=False)
    by_host.to_csv(out / "metric_correlations_by_host.csv", index=False)
    return by_method, by_host


def algorithm_correlations(runs, out):
    """Correlate validation means across algorithms.

    Parameters
    ----------
    runs : pandas.DataFrame
        One validation record per host, method and repetition.
    out : pathlib.Path
        Destination for algorithm_correlations.csv.

    Returns
    -------
    result : pandas.DataFrame
        Method count and both correlations for each internal and external pair. Each
        method contributes one mean per score.
    """
    metrics = ["SS", "CHI", "DBI", "ARI", "VM"]
    means = runs.reindex(columns=["method", *metrics]).groupby("method")[metrics].mean()
    rows = []
    for internal in metrics[:3]:
        for external in metrics[3:]:
            scores = means[[internal, external]].replace([np.inf, -np.inf], np.nan).dropna()
            rows.append({
                "internal": internal, "external": external, "methods": len(scores),
                "pearson": scores.corr(min_periods=3).iloc[0, 1],
                "spearman": scores.corr(method="spearman", min_periods=3).iloc[0, 1],
            })
    result = pd.DataFrame(rows)
    result.to_csv(out / "algorithm_correlations.csv", index=False)
    return result


def host_folds(runs, seed=42):
    """Assign every repetition of a host to the same validation fold.

    Parameters
    ----------
    runs : pandas.DataFrame
        Rows with a host column. Distinct host IDs are sorted before shuffling.
    seed : int, optional
        Random state for the shuffled split.

    Returns
    -------
    folds : pandas.Series
        Host-indexed fold numbers starting at one. At most ten folds are used. Zero
        indicates fewer than three hosts.
    """
    from sklearn.model_selection import KFold

    hosts = np.sort(runs.host.unique())
    folds = pd.Series(0, index=hosts, name="fold")
    if len(hosts) >= 3:
        split = KFold(n_splits=min(10, len(hosts)), shuffle=True, random_state=seed)
        for k, (_, test) in enumerate(split.split(hosts), 1):
            folds.iloc[test] = k
    return folds


def host_regression(runs, out, internal="CHI", external="VM"):
    """Evaluate a single-predictor regression separately for each algorithm.

    Parameters
    ----------
    runs : pandas.DataFrame
        Host-run scores with method, host and the selected metric pair.
    out : pathlib.Path
        Destination for host_predictions.csv and host_regression.csv.
    internal : str, optional
        CHI, SS or DBI. CHI must be positive and uses a log10 transform.
    external : str, optional
        Target score ARI or VM.

    Returns
    -------
    points : pandas.DataFrame
        Paired host means, fold, predictor, descriptive fit, held-out prediction and
        training mean.
    summary : pandas.DataFrame
        Valid and tested counts, Spearman correlation, model and baseline mean squared
        errors, and percentage error reduction.

    Notes
    -----
    The line fitted on all hosts is descriptive. Only held-out predictions enter the
    error comparison. Positive reduction indicates improvement over the training
    mean. Predictions are unconstrained.
    """
    from sklearn.linear_model import LinearRegression

    if internal not in ("CHI", "SS", "DBI") or external not in ("ARI", "VM"):
        raise ValueError("Choose CHI, SS or DBI and ARI or VM")
    folds = host_folds(runs)
    data = runs[["method", "host", internal, external]].replace([np.inf, -np.inf], np.nan)
    points = data.dropna().groupby(["method", "host"], as_index=False)[[internal, external]].mean()
    if internal == "CHI":
        points = points.loc[points.CHI > 0].copy()
    points["fold"] = points.host.map(folds)
    points["fit_x"] = np.log10(points.CHI) if internal == "CHI" else points[internal]
    points[["fitted", "prediction", "training_mean"]] = np.nan
    rows = []
    for method in runs.method.unique():
        group = points.loc[points.method == method]
        x, y = group[["fit_x"]], group[external]
        rho = np.nan
        if len(group) >= 3 and x.fit_x.nunique() > 1:
            if y.nunique() > 1:
                rho = spearmanr(group[internal], y).statistic
            points.loc[group.index, "fitted"] = LinearRegression().fit(x, y).predict(x)
            for fold in group.fold.unique():
                test = group.fold == fold
                if (~test).sum() < 2:
                    continue
                model = LinearRegression().fit(x[~test], y[~test])
                points.loc[y[test].index, "prediction"] = model.predict(x[test])
                points.loc[y[test].index, "training_mean"] = y[~test].mean()
        valid = points.loc[group.index].dropna(subset=["prediction"])
        mse = (valid.prediction - valid[external]).pow(2).mean()
        baseline = (valid.training_mean - valid[external]).pow(2).mean()
        rows.append(dict(method=method, hosts=len(group), tested=len(valid), spearman=rho,
                         model_MSE=mse, baseline_MSE=baseline,
                         reduction_pct=100 * (1 - mse / baseline) if baseline > 0 else np.nan))
    summary = pd.DataFrame(rows).set_index("method")
    points.to_csv(out / "host_predictions.csv", index=False)
    summary.to_csv(out / "host_regression.csv")
    return points, summary


def selection_scores(runs, out):
    """Compare per-host method selection with a fixed training-fold choice.

    Parameters
    ----------
    runs : pandas.DataFrame
        Host-run validation scores with algorithm names and host IDs.
    out : pathlib.Path
        Destination for selection_hosts.csv and selection_means.csv.

    Returns
    -------
    detail : pandas.DataFrame
        Held-out scores by host and target for the fixed method, uniform random
        expectation and three internal selection rules.
    summary : pandas.DataFrame
        Mean external score by selection rule and target.

    Notes
    -----
    Average runs before selecting. Maximize SS or CHI and minimize DBI. Tied
    internal winners share weight. Each eligible host needs all method scores for
    the target and a candidate for every rule. Select the fixed winner separately
    for each target on training hosts.
    """
    metrics = ["SS", "CHI", "DBI", "ARI", "VM"]
    means = runs.groupby(["host", "method"])[metrics].mean().replace([np.inf, -np.inf], np.nan)
    folds = host_folds(runs)
    methods = runs.method.unique()
    scores = {k: means[k].unstack().reindex(columns=methods) for k in metrics}
    # Tied winners receive equal weight. Missing internal scores cannot win.
    winners = {}
    for k in ("SS", "CHI", "DBI"):
        quality = -scores[k] if k == "DBI" else scores[k]
        winners[k] = quality.eq(quality.max(axis=1), axis=0)
    results = []
    for target in ("ARI", "VM"):
        y = scores[target]
        eligible = y.notna().all(axis=1)
        for mask in winners.values():
            eligible &= mask.any(axis=1)
        y = y.loc[eligible]
        if len(methods) < 2 or len(y) < 3:
            continue
        for fold in folds.loc[y.index].unique():
            test = folds.loc[y.index] == fold
            if test.all():
                continue
            best = y.loc[~test].mean().idxmax()
            held = y.loc[test]
            block = pd.DataFrame({"fold": fold, "target": target, "fixed_method": best,
                                  "fixed": held[best], "random": held.mean(axis=1)})
            for name, mask in winners.items():
                block[name] = held.where(mask.loc[held.index]).mean(axis=1)
            results.append(block.reset_index())
    detail = pd.concat(results, ignore_index=True) if results else pd.DataFrame(
        columns=["host", "fold", "target", "fixed_method", "fixed", "random", "SS", "CHI", "DBI"])
    detail.to_csv(out / "selection_hosts.csv", index=False)
    summary = detail.groupby("target")[["fixed", "random", "SS", "CHI", "DBI"]].mean().T
    summary.to_csv(out / "selection_means.csv")
    return detail, summary
