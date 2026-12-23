"""Group geometry and membership matching."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from astropy.stats import biweight_location, biweight_scale
from my_data_manager import DEFAULT_FLAGS, check_flags


def circles(xy, groups):
    """Circularize the two coordinate-wise biweight widths in quadrature."""
    centers = []
    radii = []
    for mask in groups:
        points = xy[mask]
        centers.append(biweight_location(points, axis=0))
        radii.append(np.linalg.norm(biweight_scale(points, axis=0)))
    return np.array(centers).reshape(-1, 2), np.array(radii)


def overlap(r, s, d):
    """Exact disc intersection, separating containment from partial lenses."""
    r, s, d = np.broadcast_arrays(r, s, d)
    result = np.zeros_like(d, dtype=float)
    inside = d <= abs(r - s)
    result[inside] = np.pi * np.minimum(r, s)[inside] ** 2
    cross = (~inside) & (d < r + s)
    a, b, x = r[cross], s[cross], d[cross]

    def segment(a, b):
        theta = np.arccos(np.clip((x * x + a * a - b * b) / (2 * x * a), -1, 1))
        return a * a * (theta - np.sin(theta) * np.cos(theta))

    result[cross] = segment(a, b) + segment(b, a)
    return result


def distance_match(d, f1, common, limit, require_shared):
    """Nearest one-to-one matches, preferring F1 within 5% of the distance cap."""
    active = d <= limit
    if require_shared:
        active &= common > 0
    pairs = []
    while active.any():
        i, j = np.unravel_index(np.where(active, d, np.inf).argmin(), d.shape)
        conflict = np.zeros_like(active)
        conflict[i, :] = True
        conflict[:, j] = True
        options = np.argwhere(active & conflict & (d <= d[i, j] + 0.05 * limit))
        i, j = min(options, key=lambda p: (-f1[tuple(p)], d[tuple(p)], *p))
        pairs.append((i, j))
        active[i, :] = False
        active[:, j] = False
    return pairs


def membership_pairs(h, labels, refs, centers, cache, *, allow_noise_match=True):
    # Use lexical group order (S10 precedes S2) for tied matches.
    unique, first = np.unique(labels, return_index=True)
    order = unique[first.argsort()]
    flags = h.get("prediction_flags", DEFAULT_FLAGS)
    names = {flags["central"]: "CENTRAL", flags["noise"]: "NOISE"}
    names.update({v: f"S{i}" for i, v in enumerate(order[order >= 0], 1)})
    groups = np.array(sorted(unique, key=names.get))
    masks = groups[:, None] == labels
    hits = refs.astype(int) @ masks.T
    c = hits / refs.sum(1)[:, None]
    p = hits / masks.sum(1)
    # Compute the harmonic mean from completeness and purity. The algebraically
    # equivalent count formula can cross exact 0.10 and 0.80 boundaries.
    f = np.divide(2 * c * p, c + p, out=np.zeros_like(c), where=(c + p) > 0)
    physical = groups != flags["noise"]
    high = (
        100
        * np.count_nonzero(f[:, physical].max(axis=0, initial=0) >= 0.8)
        / max(1, physical.sum())
    )
    frag = (f[:, physical] >= 0.10).sum(axis=1)
    # Restrict candidates before choosing the partner. Detection counts always
    # exclude noise, independently of the best-match policy.
    if not allow_noise_match:
        f[:, ~physical] = 0
    rows = []
    for i, j in enumerate(f.argmax(axis=1)):
        offset = np.nan
        if f[i, j] > 0:
            key = masks[j].tobytes()
            if key not in cache:
                cache[key] = biweight_location(h["xy"][masks[j]], axis=0)
            offset = np.linalg.norm(centers[i] - cache[key]) * h["scale"]
        rows.append((f[i, j], offset, frag[i], groups[j] if f[i, j] > 0 else np.nan))
    return high, rows


def scores(tp, ref, pred):
    """Zero-area regions cannot qualify at any positive threshold."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num([tp / ref, tp / pred, 2 * tp / (ref + pred)])


def calculate_overlap_metrics(data, og_labels, pred_labels, *, details=False,
                              prediction_flags=DEFAULT_FLAGS):
    """Return area completeness, purity and F1, with optional plotting data.

    Rows are satellites, columns are non-noise predictions including the
    predicted central group. Both axes use ascending numeric labels.
    """
    xy = np.asarray(data, dtype=float)
    truth, labels = np.asarray(og_labels), np.asarray(pred_labels)
    if xy.shape != (len(truth), 2) or truth.ndim != 1 or labels.shape != truth.shape:
        raise ValueError("Expected aligned RA/Dec pairs and two label vectors")
    # Reference central and noise flags are both negative. Keep predicted central.
    flags = check_flags(prediction_flags)
    if not np.isin(labels[labels < 0], list(flags.values())).all():
        raise ValueError("Unexpected negative prediction label. Check prediction_flags")
    refs = np.unique(truth[truth >= 0])
    preds = np.unique(labels[labels != flags["noise"]])
    a = refs[:, None] == truth
    b = preds[:, None] == labels
    rc, r = circles(xy, a)
    pc, s = circles(xy, b)
    intersection = overlap(r[:, None], s, cdist(rc, pc))
    area = scores(intersection, np.pi * r[:, None] ** 2, np.pi * s**2)
    if not details:
        return tuple(area)
    common = a.astype(int) @ b.T
    return dict(
        predicted_central=flags["central"], xy=xy, refs=refs, preds=preds, a=a, b=b, rc=rc, pc=pc, r=r, s=s,
        common=common, area=area, member=scores(common, a.sum(1)[:, None], b.sum(1)),
    )


def match_groups(comparison, basis="area"):
    """Maximize total F1 for inspection. Leave zero-score assignments unmatched."""
    if basis not in ("area", "member"):
        raise ValueError("Choose 'area' or 'member'")
    f1 = comparison[basis][2]
    rows, cols = linear_sum_assignment(f1, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if f1[i, j] > 0}


def comparison_tables(comparison, basis="area"):
    """Map plot keys to raw IDs, geometry and one-to-one assignments."""
    matches = match_groups(comparison, basis)
    inverse = {j: i for i, j in matches.items()}
    tables = []
    for prefix, ids, masks, centres, widths, partners, other in [
        ("R", "refs", "a", "rc", "r", matches, "P"),
        ("P", "preds", "b", "pc", "s", inverse, "R"),
    ]:
        group_ids = comparison[ids]
        table = pd.DataFrame({
            "group": [f"{prefix}{k + 1}" for k in range(len(group_ids))],
            "label": group_ids,
            "galaxies": comparison[masks].sum(axis=1),
            "RA_deg": comparison[centres][:, 0],
            "Dec_deg": comparison[centres][:, 1],
            "radius_deg": comparison[widths],
            "partner": [f"{other}{partners[k] + 1}" if k in partners else "—"
                        for k in range(len(group_ids))],
        })
        tables.append(table)
    return pd.concat(tables, ignore_index=True).set_index("group")
