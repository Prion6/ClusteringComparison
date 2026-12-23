# Galaxy substructure recovery

Compare nine clustering methods against simulated galaxy memberships. The unit of fitting is one host. The evaluation distinguishes agreement on individual galaxies from overlap on the sky.

| Notebook | Purpose | Inputs |
| --- | --- | --- |
| [Run algorithms](run_algorithms.ipynb) | Select hosts, fit each method and verify the saved predictions | Original catalogue |
| [Evaluate results](evaluate_results.ipynb) | Inspect a host, calculate recovery and validation scores, compare methods and export figures | Same catalogue and a completed run |
| [Compare memberships](compare_memberships.ipynb) | Compare a reference partition with one or more predictions independently | DataFrames or a host export from evaluation |

**To read the archived results**, open the evaluation notebook in a notebook viewer with saved outputs enabled. The figures and tables are embedded. The catalogue and prediction archives are external inputs and are absent from Git. Running the evaluation cells requires both inputs.

## Environment

The pinned packages in [requirements.txt](requirements.txt) were tested on Linux with CPython 3.11. From the repository root, run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Select this environment as the kernel in VS Code with the Jupyter extension. For JupyterLab, install it with `python -m pip install jupyterlab` and run `jupyter lab`. Keep the working directory at the repository root.

## Catalogue and sample

Place the whitespace-separated file with a header at `Data/galaxies_subhalos_zphot.cat`. Preserve the original row order and values through evaluation.

| Columns | Meaning |
| --- | --- |
| `galaxyId`, `haloId`, `firstHaloInFOFGroupId` | Integer galaxy, halo and parent host identifiers. Preserve 64-bit precision. |
| `RA`, `DEC` | Right ascension and declination in degrees |
| `z_app` | Apparent redshift |
| `log(m_200)` | Base-10 logarithm of host mass in solar masses |
| `mag_g`, `mag_r` | Magnitudes for colour and magnitude comparisons |

Central galaxies have `haloId == firstHaloInFOFGroupId`. Selection requires at least 50 central members and log mass ≥ 14. All galaxies of an eligible host enter the fit. Each noncentral halo with at least four galaxies defines a reference satellite. Smaller associations enter the reference background. Richness counts all host galaxies.

## Run an experiment

1. In **Run algorithms**, choose a fresh `out` directory. Defaults use `results/run`, all eligible hosts, nine methods, ten repetitions, seed 42, 1,000 DS+ simulations and one worker. For a short run with the original catalogue, use `host_ids = [155000128024999]`, `runs = 1` and `out = Path("results/quick")`. A single host is useful for checking fits and maps. Statistical comparisons need a larger sample.
2. Run the cells in order. The `methods` list controls which fit cells execute. Repeating a selected method replaces its prediction file and removes the completion marker. Run the final verification cell after the last fit.
3. In **Evaluate results**, set `folder` to the same directory as `out`. The saved notebook points to `results/archive`. If the catalogue has moved, set `catalogue` to its new path. Choose available examples with `example_ids` and `colour_host`. Use a full sample and all methods for the complete analysis.
4. Run the evaluation cells in order. Look under `evaluation/` in the selected run for tables, PNG and PDF figures and the HTML gallery. Repeating an export to the same location replaces files with the same names.

### Files and alignment

`settings.json` records the configuration and `hosts.csv` records the selected hosts in order. Each `<method>.npz` contains the following arrays. Here H denotes hosts, G denotes galaxies across those hosts and R denotes repetitions for that method.

| Array | Shape | Contents |
| --- | --- | --- |
| `hosts` | (H,) | Host identifiers |
| `galaxies` | (G,) | Galaxy identifiers concatenated in host order |
| `labels` | (R, G) | Integer predictions. Group IDs are local to a host and repetition. |
| `seconds` | (H, R) | Elapsed fitting time in seconds |

The final cell creates `complete` after verification. Evaluation checks the identifiers and dimensions before scoring. Use `runs.csv.gz` for host-level measurements and `satellites.csv.gz` for individual satellite matches. Join on host, method and run, allowing multiple satellites per fit.

### Labels and matching

Set `prediction_flags` before fitting. The defaults are −2 for the central group and −1 for noise. Use distinct negative integers and nonnegative ordinary group IDs. In evaluation, `prediction_flags = None` reads the stored mapping with the defaults as a fallback. Specify the actual mapping for a legacy archive with different codes. Set `reference_flags` independently.

| Question | Matching rule |
| --- | --- |
| Which pairs best describe one host? | Maximize total F1 under a one-to-one assignment for the inspection matrices. |
| How many predictions meet a threshold? | Each non-noise prediction, including a central group, chooses its best reference satellite for each metric. |
| How well is each satellite recovered? | Each satellite independently chooses its highest membership F1. The default `allow_noise_match = True` admits predicted noise here. |
| How fragmented is a satellite? | Count non-noise predictions with membership F1 ≥ 0.10. |

For a single host, run the first two evaluation code cells and the two inspection sections. Set `inspect_host`, `inspect_method`, `inspect_run` and `basis` (`area` or `member`). R1 and P1 are display keys. The flags identify the central population. The inspection exports `host_overlay`, `overlap_matrices`, `overlap_groups.csv`, `overlap_pairs.csv` and `host_membership.csv`. The standalone comparison notebook uses the last file as an example.

## Reproducibility

The saved evaluation covers 983 hosts. The archive uses `runs_by_method` to retain ten entries per host for BGMM, K-means, Affinity Propagation, DS+ and CALSAGOS and one each for DBSCAN, HDBSCAN, OPTICS and Agglomerative Clustering. This gives 53,082 host–method–run records. Repeated entries can have identical labels. Treat hosts as the sampling units when interpreting variation across hosts.

New fits derive seeds from the base seed, host ID, method position in `METHODS` and repetition index. Worker scheduling does not enter that calculation. Some estimators are deterministic or use fixed internal seeds. Evaluation reuses scores for identical label arrays within a host and method while retaining each run and its timing. Software versions and numerical libraries can influence fitted labels. Elapsed times also depend on hardware and worker count.

## Source guide

| Module | Responsibility |
| --- | --- |
| [my_data_manager.py](my_data_manager.py) | Catalogue loading, host selection, label conventions and per-host arrays |
| [astro_utils.py](astro_utils.py) | Cosmological scales, host radius and line-of-sight velocities |
| [clustering_methods.py](clustering_methods.py) | Estimator settings, per-host fitting and restoration of galaxy order |
| [multi_threading.py](multi_threading.py) | Ordered execution across hosts and native thread limits |
| [cluster_utils.py](cluster_utils.py) | Membership masks, circle intersections and group matching |
| [clustering_metrics.py](clustering_metrics.py) | Per-fit scores, summary tables, correlations and held-out comparisons |
| [plot_maker.py](plot_maker.py) | Host maps, diagnostics, figures and gallery export |

## Credits

The [DS+ routines](ds_plus/) derive from [MilaDS](https://github.com/josegit88/MilaDS) by José Benavides ([license](LICENSE)). The [CALSAGOS subset](calsagos/) derives from [CALSAGOS](https://github.com/dolaver/calsagos) by Daniela Olave-Rojas and collaborators ([license](calsagos/LICENSE)).
