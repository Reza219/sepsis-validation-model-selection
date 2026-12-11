# Validation design and event counts in model selection for early sepsis prediction

**Reza Arablouei** — CSIRO, Pullenvale, QLD 4069, Australia

This repository contains the experimental code, study protocols, numerical results and figure-generation scripts supporting an empirical investigation of validation design and model selection for early sepsis prediction using longitudinal clinical records. The study examines how the number of event-positive stays affects model selection under random-row and stay-disjoint cross-validation, with evaluation on held-out stays. It also investigates the performance of fixed model configurations and the resolution of model selection with limited validation events.

## Repository structure

| Path | Contents |
| --- | --- |
| `completion/` | Data preparation, candidate models, primary and robustness experiments, and prediction verification. |
| `analysis/` | Reduced-grid replay and generation of manuscript tables and figures. |
| `data/` | Candidate- and selection-level numerical results, aggregate bootstrap AP replicates, and supporting summaries. |
| `figures/` | Generated manuscript figures. |
| `supplementary/` | Historical implementations and protocols for fixed-predictor and conditional-bootstrap analyses. |
| `COMPLETION_PROTOCOL.md` | Robustness experiment design, specified before the robustness runs. |
| `SHA256SUMS.txt` | File integrity checksums. |

The historical protocols are preserved as originally specified. The instructions below describe the completed experiments and current repository contents.

## Data source

The study uses the publicly available **PhysioNet/Computing in Cardiology Challenge 2019** dataset, version 1.0.0 (Reyna et al.):

- Dataset: [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) ([DOI](https://doi.org/10.13026/v64v-d857)).
- Challenge paper: [Early Prediction of Sepsis from Clinical Data](https://doi.org/10.1097/CCM.0000000000004145).
- Data licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
- PhysioNet platform references: [Goldberger et al.](https://doi.org/10.1161/01.CIR.101.23.e215) and [PhysioNet platform update](https://doi.org/10.1038/s44360-026-00096-z).

The original dataset is available from PhysioNet and is not redistributed here. The repository includes derived numerical summaries rather than individual clinical records, stay-level rosters and assignments, or hourly prediction checkpoints. The aggregate bootstrap replicate array contains AP values by candidate choice and replicate, not patient identifiers.

## Reproduce manuscript tables and figures

Run the following commands from the repository root using Python 3.13.5. The main experimental dependencies are pinned to the versions used in the recorded fitting environment.

```sh
python -m pip install -r completion/requirements_locked.txt
python -m pip install matplotlib==3.10.8
python analysis/replay_reduced_grid.py
python analysis/make_tables_figures.py
python analysis/make_robustness_tables_figures.py
```

These scripts use the numerical results provided in `data/` and generate the LaTeX tables and figures without fitting models. All three scripts have been tested against the distributed numerical inputs, and the generated LaTeX tables matched those in the manuscript package.

## Refit the primary and robustness experiments

Download both public training sets A and B (40,336 PSV files) from PhysioNet, retaining their expected directory names. Supply a directory or a combined ZIP archive to `prepare.py`. Use fresh output directories. The following example assumes the combined archive is named `PhysioNet2019_training.zip`.

```sh
python completion/prepare.py PhysioNet2019_training.zip --out prepared_reproduction
python completion/run_remaining.py --prepared prepared_reproduction --out original_reproduction --include-25 --workers 3 --threads 1
python completion/verify_completed.py --prepared prepared_reproduction --out original_reproduction
python completion/run_robustness.py --prepared prepared_reproduction --out robustness_reproduction --workers 3 --threads 1
python completion/collect_robustness.py --prepared prepared_reproduction --out robustness_reproduction --verify
```

The primary experiment comprises 20 development grids with 40 candidates each; the robustness experiment comprises 60 grids with eight candidates each, including additional temporal-block validation for selected splits. Together they require 9,200 model fits. Adjust the number of workers and threads to suit the available computational resources.

## Verification and reproducibility scope

The saved predictions for all 800 primary-experiment and 480 robustness-experiment candidate configurations were checked, including their AP calculations and selection decisions. Raw record hashes, eligibility decisions and outcome labels were also checked against the original public dataset. These checks are distinct from a new end-to-end refitting run, which has not been performed. The full feature array has not been independently regenerated and compared with the archived array. Results of a fresh fit may vary across platforms and library versions.

The original fixed-predictor and conditional-bootstrap implementations in `supplementary/` are retained for transparency. Their historical reference inputs, including exact selection-half memberships, stay rosters, resampling fingerprints and hourly predictions, are not distributed here. These scripts therefore require additional inputs for an exact replay of the historical supplementary runs. The numerical summaries and aggregate AP replicate array supplied in `data/` support reconstruction of the reported numerical summaries without those inputs.

## Citation and licence

When referring to this work, please cite the associated manuscript or this repository:

Reza Arablouei. *Validation design and event counts in model selection for early sepsis prediction*. [GitHub repository](https://github.com/Reza219/sepsis-validation-model-selection).

Please also cite the original dataset, challenge paper and PhysioNet references when using the source data. The dataset's CC BY 4.0 licence applies to the source data; it does not constitute a licence for the source code in this repository.
