# Wildfire point cloud quality benchmark

The benchmark takes satellite fire detections of 120 real wildfires and corrupts them in a controlled way. A detector receives one point cloud and nothing else. It must tell severe corruption from mild corruption.

## Data

The folder `data/processed/x60` holds the cohort of 60 events. The folder `data/processed/f60` holds the 60 fresh events, which were downloaded only after the detectors and the success criteria had been fixed.

| File | Content |
|---|---|
| `selected_events.csv` | The events of the set with the quantities that were used to select them. |
| `reference_set.csv` | The twelve reference snapshots of every event, which gives 720 references per set. |
| `snapshots.parquet` | All usable snapshots as point clouds with one row per detection. |
| `x60/scored_table.parquet` | The Full-9 features of the cohort. |
| `x60/exp5_regen_features.parquet` | The Dense-16 features and the geometric control features of the cohort. |
| `f60/fresh_features.parquet` | The Full-9 and Dense-16 features of the fresh events. |
| `f60/frozen_models.json` | The two detectors as fitted on the cohort and frozen before the fresh events were downloaded. |
| `f60/selection_report.json` | A summary of how the fresh events were selected. |

The other CSV and JSON files are the stored results of the scripts. The cohort has 3,365 usable snapshots with 559,394 detections. The fresh set has 1,360 usable snapshots with 141,934 detections. Every detection has the coordinates `lon` and `lat` and the projected coordinates `x_m` and `y_m` in meters.

## Corruptions and seeds

The module `src/topofire/perturbation.py` defines the three corruption families and the seed rule. The files name the families `random`, `block` and `jitter`. The paper calls them dispersed omission, localized omission and positional jitter. The column `severity_idx` runs from 0 to 3 and stands for the severity levels 1 to 4 of the paper.

Every reference snapshot receives ten replicates per family and level. This gives 86,400 corrupted clouds and 720 clean references per set, so each feature table has 87,120 rows. Clean references have `is_reference` set to true. The random stream of a corrupted cloud is fixed by a global seed and by the values of `ref_id`, `family`, `severity_idx` and `replicate` in its row. The corrupted clouds are therefore not stored. The scripts regenerate them from the snapshots and the reference lists.

## Features

Full-9 uses the columns `mst_med_over_s`, `mst_q75_over_s`, `mst_q90_over_s` and `mst_max_over_s` and the five columns from `beta0_375_over_n` to `beta0_6000_over_n`. Dense-16 uses the sixteen columns from `dense_188` to `dense_12000`. The number in a column name is the threshold in meters. The merge scales and the Full-9 features are computed in `src/topofire/topology.py` and `src/topofire/probes.py`.

The scripts print Dense-16 as `Dense-H0-16`. Some outputs use the label `F3a` for Full-9 and the label `LOFO` for leaving one event out. The cohort tables also hold columns from secondary analyses.

## Scripts

All scripts are run from the root of the repository.

| Script | Purpose |
|---|---|
| `scripts/fresh_confirmation.py` | Applies the two frozen detectors to the fresh events and evaluates the confirmation criteria. |
| `scripts/fresh_features.py` | Regenerates the corrupted clouds of the fresh events and computes their features. |
| `scripts/fresh_operating_point.py` | Freezes a decision threshold for each detector on the cohort and applies it once to the fresh events. |
| `scripts/freeze_models.py` | Fits the two detectors on the cohort and writes `frozen_models.json`. |
| `scripts/cohort_full9.py` | Evaluates Full-9 on the cohort with one event held out at a time. It also runs the ablations and the unsupervised baselines. |
| `scripts/cohort_dense16.py` | Regenerates the corrupted clouds of the cohort and evaluates Dense-16 and the geometric control. |
| `scripts/cohort_baselines.py` | Evaluates the point count baseline and the stability score on the cohort. |
| `scripts/cohort_edge_signature.py` | Summarizes where the merge scales of the cohort lie and how each corruption family moves them. |
| `scripts/cohort_gbm_check.py` | Repeats the cohort evaluation of Dense-16 with gradient boosting in place of the logistic model. |
| `scripts/cohort_severity_response.py` | Measures how the scores of both detectors respond to the severity level and to a corruption family that was left out of training. |

## Data source

The point clouds come from the Fire Events Data Suite, which tracks fire events from VIIRS active fire detections at a resolution of 375 m. The events lie in the western United States and date from 2018 to 2021. 

## Requirements

The results were produced with Python 3.11 and the package versions in `requirements.txt`.
