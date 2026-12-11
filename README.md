# Validation design and event counts in model selection for early sepsis prediction

Author: Reza Arablouei, CSIRO, Pullenvale, QLD 4069, Australia.

This repository staging bundle contains the code, historical study protocols, and supporting aggregate/candidate-level numerical summaries for the manuscript. It is not a published repository. Confirm institutional permission and select the appropriate code licence before uploading. Raw records, stay-level rosters and assignments, hourly prediction checkpoints, nested archives and author-only submission materials are intentionally excluded.

## Data source
Reyna M et al. Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019, version 1.0.0. PhysioNet (2019), https://doi.org/10.13026/v64v-d857, https://physionet.org/content/challenge-2019/1.0.0/. Source data licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The numerical summaries are derived from this dataset via the preprocessing, model fitting and evaluation described in the protocols. The dataset itself is not redistributed. Cite the source, its challenge paper (https://doi.org/10.1097/CCM.0000000000004145) and the PhysioNet platform references https://doi.org/10.1161/01.CIR.101.23.e215 and https://doi.org/10.1038/s44360-026-00096-z.

## Reproduce manuscript tables and figures from saved numerical summaries
Use Python 3.13.5 and the recorded fitting dependencies, with Matplotlib for figure generation.

```sh
python -m pip install -r completion/requirements_locked.txt
python -m pip install matplotlib==3.10.8
python analysis/replay_reduced_grid.py
python analysis/make_tables_figures.py
python analysis/make_robustness_tables_figures.py
```
The aggregate bootstrap replicate array contains AP values by candidate choice and replicate, not patient identifiers.

## Refit the main and robustness experiments from public data
Download both public training sets A and B (40,336 PSV files), retaining their expected directory names. Supply a directory or combined ZIP to `prepare.py`. Use fresh output directories. Commands below assume the combined raw ZIP is named `PhysioNet2019_training.zip`:

```sh
python completion/prepare.py PhysioNet2019_training.zip --out prepared_reproduction
python completion/run_remaining.py --prepared prepared_reproduction --out original_reproduction --include-25 --workers 3 --threads 1
python completion/verify_completed.py --prepared prepared_reproduction --out original_reproduction
python completion/run_robustness.py --prepared prepared_reproduction --out robustness_reproduction --workers 3 --threads 1
python completion/collect_robustness.py --prepared prepared_reproduction --out robustness_reproduction --verify
```
The primary and robustness experiments together require 9,200 fits. The archived original predictions were verified, and raw record hashes and outcome/eligibility reconstruction were checked; a fresh full refit and complete feature-array reproduction have not been performed. Results may vary across platform/library versions.

## Supplementary diagnostic code
The historical fixed-predictor and conditional-bootstrap implementations are included in `supplementary/`. These original scripts are preserved unchanged. Their original reference inputs (including exact selection-half memberships, stay roster and, for bootstrap continuation, the saved resampling fingerprint and historical score inputs) and original hourly prediction archives are held separately and are not included in this staged release. Therefore the supplementary scripts are not standalone rerun commands in this bundle. The saved numerical summaries and AP replicate array allow reproduction of the principal reported numerical summaries without these inputs. Before public release, confirm the availability/access conditions of those reference inputs and full prediction arrays, or provide regenerated reference inputs based on the recorded designs. Do not imply these are already public.

## Release checklist
Confirm rights and licence for the source code and derived summaries; verify the actual GitHub URL and release tag/commit; decide how to provide the supplemental reference inputs and predictions in accordance with institutional and data-sharing requirements. The full internal reproducibility and author-review archive is not intended to be pushed directly.

Staging validation: the reduced-grid replay and both manuscript table/figure-generation scripts executed successfully against this curated subset; the generated LaTeX table macros matched the manuscript package byte for byte. The original archived CSVs are preserved. This is a summary-level check, not a fresh model fit.
