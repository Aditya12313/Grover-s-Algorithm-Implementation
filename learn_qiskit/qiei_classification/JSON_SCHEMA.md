# `research_results.json` guide

This file is a versioned, machine-readable record of the QIEI project evidence. It follows the reporting organization of RIPE (implementation details, data, quantitative and qualitative evaluation, comparisons, ablations, and runtime), but does **not** copy RIPE's reinforcement-learning method or imply that this project trains ALIKED/RIPE.

## Top-level sections

- `schema_version`, `generated_at`: format revision and file-generation date.
- `project_information`: research question, pipeline summary, libraries, implementation identity, and RIPE as a reporting reference.
- `dataset_and_experimental_setup`: dataset definitions, pair labels, split, preprocessing, ALIKED/LightGlue and fundamental-matrix settings, and QIEI simulation dimensions. The primary 3,132-pair experiment is identified separately from earlier pilots.
- `quantitative_results`: result families for classification, matching, geometry, QIEI, and compute. Classification metrics include source, status, and units. PR-AUC and average precision are marked as derived from saved test scores. Missing results use `null`; statuses explain whether they are unavailable, incomplete, or not run.
- `baseline_comparisons`: exact feature/classifier setup for completed comparisons and explicit `not_run` entries for QIEI-only, Random Forest, and quantum-kernel runs.
- `additional_experiments`: separate legacy 960-pair, repeated-holdout, small-pilot, and two-image entropy results. These are not merged into the primary experiment.
- `ablation_studies`: completed conventional-versus-QIEI comparison plus unrun or incomplete feature/circuit ablations.
- `qualitative_results`: figure slots and file references. A `null` path with `not_saved` means no figure artifact was found; it is not a claim that the notebook never displayed one interactively.
- `reproducibility`: seeds, split identifiers, source files, and explicitly unrecorded versions/hardware/timestamps.
- `limitations_and_observations`: caveats about labels, split evidence, geometric estimates, inconsistent artifacts, and claims that current evidence does not support.

## Metric object convention

Completed scalar metrics use `{ "value": number, "unit": string, "status": "completed", "source": string }`. Derived metrics use the same status plus `"measurement_type": "derived"`, and must state the input artifact and calculation. If no trustworthy value exists, use `null` and give the containing result family a `not_run` or `incomplete` status with a reason. Confusion matrices declare their label order. Counts are integers.

## Status values

Every experiment/result status must be one of `completed`, `not_run`, `incomplete`, or `failed`. `completed` means an output artifact exists; it does not mean the method is validated or successful. `incomplete` means some measurements exist but the requested result family cannot be fully and reliably populated. `not_run` means no experiment was found. `failed` is reserved for a run that explicitly failed.

## Evidence boundaries

The primary classification JSON reports 3,132 examples, while its saved pair-feature CSV currently has 3,144 rows and malformed records. The primary classification numbers are preserved from the saved metrics and predictions, but the inconsistent CSV is not used for new aggregate matching/QIEI statistics. The notebook's older supervised cell reads a separate 960-pair manifest. These outputs must remain separate until provenance is reconciled.

Fundamental-matrix inliers are estimated geometric evidence, not independent correspondence ground truth. HPatches sequence labels are pair-level labels. A simulated QIEI statevector is not a quantum hardware result or evidence of computational advantage.
