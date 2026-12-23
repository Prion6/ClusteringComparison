# Galaxy clustering

Use Python 3.11 and open the notebooks from the repository root. Install the dependencies in the environment selected as your Jupyter kernel.

```sh
python -m pip install -r requirements.txt
```

Open the notebooks in VS Code with the Jupyter extension or in JupyterLab. To start a local JupyterLab session, run `python -m pip install jupyterlab` followed by `jupyter lab`.

Place the original whitespace-separated catalogue at `Data/galaxies_subhalos_zphot.cat`. Both notebooks read it directly. Keep the catalogue unchanged between fitting and evaluation. The required columns are galaxyId, haloId, firstHaloInFOFGroupId, RA, DEC, z_app, log(m_200), mag_g and mag_r. Angles are in degrees. Hosts need at least 50 main members and log mass ≥ 14. Satellite groups need at least four members.

1. [Run algorithms](run_algorithms.ipynb) defaults to all hosts, all nine methods and ten repetitions. For a shorter run, set `host_ids` to a list of selected IDs and `runs = 1`. Set `workers` for parallel processing. Each algorithm has its own cell. Run the final verification cell after fitting the selected methods. Choose a fresh `out` directory for a new experiment.
2. [Evaluate results](evaluate_results.ipynb) reads the run selected by `folder` and the original catalogue. Saved outputs show the 983-host archive in `results/archive`. For a new experiment set `folder` to the fitting output directory, normally `results/run`. Inspect the tables and figures below their cells. The evaluation directory contains CSV tables, PDF and PNG figures and an HTML index linking the PNG files.

Set `prediction_flags = dict(central=-2, noise=-1)` in `run_algorithms.ipynb` before starting a run. Use two distinct negative integers. Ordinary group IDs start at zero or above. The notebook translates estimator labels when saving and records the flags in `settings.json`.

In `evaluate_results.ipynb`, set `reference_flags` independently. Leave `prediction_flags = None` to read the saved values automatically. Older archives default to central −2 and noise −1. For older files using other flags, supply their actual values in the evaluation notebook. Changing the meaning of noise for matching is a separate choice.

Clustering preserves the original row order within each host. The default best-match calculation allows predicted noise as a partner. Set `allow_noise_match = False` before scoring to restrict candidates to non-noise groups. Both modes exclude noise from detection and fragmentation counts. The evaluation notebook records this choice and displays the number of affected matches.

The host-index plot compares qualifying halo counts with and without the central halo, divided by all galaxies in each host. Set `example_ids` and `colour_host` to inspect particular hosts. The evaluation notebook also reports mass and richness trends, photometric tests and the full and restricted CALSAGOS distance comparisons.

### Compare memberships independently

[Compare memberships](compare_memberships.ipynb) contains the standalone Minerva workflow. Run the setup and function cells and pass a reference DataFrame and a list of predictions to `check_coincidence`. The example reads `host_membership.csv` from the latest archived host inspection. For your own data, replace the example cell with your DataFrames. The notebook includes saved plots and matrices for offline inspection.

### Inspect a host

In `evaluate_results.ipynb`, run the first two code cells, then **Inspect one host in RA and Dec** and **Compare reference satellites and predicted groups**. Select `inspect_host`, `inspect_method` and `inspect_run`. Switch `basis` between `area` and `member`. The one-to-one assignment maximizes total F1 for inspection only. Independent best matches still determine recovery trends.

The latest inspection saves `host_overlay` and `overlap_matrices` as PNG and PDF, plus `overlap_groups.csv` for IDs and centres and `overlap_pairs.csv` for the full set of scores. Group keys start at R1 and P1. The central group is identified by its flag, independently of its display key.

## Credits


The included DS+ routines derive from [MilaDS](https://github.com/josegit88/MilaDS) by José Benavides (LICENSE). The CALSAGOS subset derives from [CALSAGOS](https://github.com/dolaver/calsagos) by Daniela Olave-Rojas and collaborators (calsagos/LICENSE).
