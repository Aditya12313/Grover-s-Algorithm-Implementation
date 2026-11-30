# MegaDepth ALIKED + LightGlue + QIEI pilot

This workflow uses the existing planned 800 development pairs. The CSV keeps
pair metadata and labels; feature matrices and labels are saved separately.
The model inputs are pair-level aggregates: 10 conventional matching/geometry
features, 7 QIEI features, or their concatenation. Scene, overlap, label, image
paths, and source-row identifiers are never model features.

## Run order

Use the Python environment that already imports the local `LightGlue` checkout
and the notebook's ALIKED dependencies. The separate `qenv` is not currently
the compatible extraction environment.

```powershell
cd C:\Users\Aditya Deshmukh\OneDrive\Desktop\Qiskit\learn_qiskit\qiei_classification
python src\validate_megadepth_data.py
python src\extract_megadepth_features.py
python src\train_megadepth_models.py
```

The validator checks plan counts, overlap-label boundaries, duplicate pairs,
path safety, train/validation scene separation, reserved external scenes, and
presence of every required local image. Extraction stops if any image is
missing. Do not substitute scenes 0015/0022 for missing development images;
they remain reserved for external evaluation.

## Outputs

`outputs/megadepth_features/` contains `data_validation.json`, a per-image
ALIKED cache, `feature_matrices.npz`, `labels.npz`, `pair_index.csv`,
`feature_schema.json`, `extraction_config.json`, extraction logs, saved LR/VQC
models and preprocessing objects, validation metrics in CSV/JSON, and a metric
comparison plot. Matrix row order is the same as `pair_index.csv` and
`labels.npz`; split membership is stored alongside labels. Metadata must not be
joined back into `X` as classifier input.

## Fixed pilot settings and limitations

- ALIKED `aliked-n16`, maximum 2048 keypoints; LightGlue `features="aliked"`.
- Fundamental matrix uses OpenCV USAC_MAGSAC (fallback FM_RANSAC), threshold
  1.5 px, confidence 0.999, up to 10,000 iterations.
- QIEI retains the notebook's 8-qubit diagonal phase-state/reduced-spectrum
  math, computed with NumPy as a classical statevector calculation. It is not
  quantum hardware execution or evidence of quantum speedup.
- Logistic Regression fits median imputation and standardization on training
  rows only. VQC fits imputation, standardization, top-eight feature selection,
  and amplitude scaling on training rows only. VQC uses three qubits, a raw
  eight-amplitude feature map, `EfficientSU2(reps=2, linear)`, a 256-shot
  `StatevectorSampler`, cross entropy, and SciPy COBYLA (`maxiter=30`).
- This small, balanced development sample has 600 training and 200 validation
  pairs. Validation is not a final test set; no performance claim should be
  made until the pipeline runs and separate external scenes are evaluated.

The current workspace contains metadata/index files but not the 1,551 required
development images. Therefore extraction and classification cannot produce
real results yet. The scripts intentionally stop rather than fabricate or
silently change the data.
