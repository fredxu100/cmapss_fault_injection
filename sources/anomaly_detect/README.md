# C-MAPSS offline anomaly detection: 11 methods

Extract the ZIP into the repository's `sources/` directory. It contains
the complete `anomaly_detect/` folder. Replace the earlier versions of
these scripts if present. The scripts use NumPy and pandas only (including
the trainable autoencoder and LSTM); no PyTorch, scikit-learn, GPU, or
existing RUL checkpoint is required. Run from the repository root.

## Run everything

```bash
source .venv/bin/activate
python3 sources/anomaly_detect/run_all.py
```

The defaults process all `resultsRUL/FGSM/AdversarialDF_*.csv` and their
matching `resultsRUL/RNN/NormalDF_*.csv`. The last metadata row is skipped,
and the scripts verify matching engine IDs and cycles. Only s1–s21 are scored;
operating settings are excluded. The original CSVs are never modified.

The default uses the uploaded clean output windows to calibrate detectors.
These are in-sample clean false-alarm results, not independent estimates.
For research, use the matching raw clean training dataset:

```bash
python3 sources/anomaly_detect/run_all.py --train-file cmapss_data/train/train_FD001.txt
```

Use FD001 only if the FGSM outputs actually came from FD001; substitute the
correct subset otherwise. Do not pool multiple operating regimes without
validating whether the same reference distribution is appropriate.

## Run individual scripts

```bash
python3 sources/anomaly_detect/check_range.py
python3 sources/anomaly_detect/check_rate_of_change.py
python3 sources/anomaly_detect/check_zscore.py
python3 sources/anomaly_detect/check_moving_average.py
python3 sources/anomaly_detect/check_ewma.py
python3 sources/anomaly_detect/check_cusum.py
python3 sources/anomaly_detect/check_correlation.py
python3 sources/anomaly_detect/check_pca.py
python3 sources/anomaly_detect/check_kalman.py
python3 sources/anomaly_detect/check_autoencoder.py
python3 sources/anomaly_detect/check_lstm.py
```

All accept `--file resultsRUL/FGSM/AdversarialDF_12.csv` to test one pair,
`--train-file` to use independent clean raw calibration data, and
`--out-dir` to keep separate experimental reports. Calibration still
uses all clean baseline files, not only the chosen test engine.
Use `--help` on individual scripts for detector-specific parameters.

## Method definitions and defaults

| Method | Statistic / calibration | Scoring unit |
|---|---|---|
| Range | Empirical min/max, plus separately documented physical bounds | Sensor reading |
| Rate of change | Absolute change / elapsed cycles; clean 99.9th percentile | Sensor transition |
| Z-score | Absolute standardized deviation; cutoff 3 | Sensor reading |
| Moving average | Absolute residual from preceding 10-reading mean (excluding current value); clean 99.9th percentile | Sensor reading after warmup |
| EWMA | Absolute exponentially weighted standardized deviation from clean mean; alpha=0.2, clean 99.9th percentile | Sensor reading |
| CUSUM | Two-sided cumulative standardized deviations, allowance k=0.5; clean 99.9th percentile | Sensor reading |
| Correlation | Mean absolute Pearson correlation deviation from pair medians in clean windows; 80 cycles, clean 99th percentile | 80-cycle window |
| PCA | Standardized squared reconstruction error; retain up to 95% variance (at least one discarded dimension); clean 99th percentile | Multivariate reading |
| Kalman | Scalar random-walk state estimator per sensor; absolute normalized innovation; clean 99.9th percentile | Sensor transition |
| Autoencoder | 21→8→21 tanh bottleneck; standardized reconstruction MSE; clean 99th percentile | Multivariate reading |
| LSTM | 16 hidden units, preceding 10 readings predict next 21-channel reading; standardized one-step prediction MSE; clean 99th percentile | Multivariate reading after warmup |

- Thresholds are exploratory defaults, not certified safety limits. They are
  not selected on attack data. PCA, autoencoder and LSTM fit on 75% of
  distinct clean engine IDs (seed 42), reserving the remainder for residual
  calibration. Neural models train for 20 epochs by default with Adam,
  gradient clipping, and at most 20,000 randomly selected clean examples.
  Models are fitted fresh on each run and saved as NPZ parameter files.
- Physical bounds in physical_bounds.csv were extracted from the
  supplied CMAPSS_engine_specifications.csv, physical_min/physical_max
  columns only. Eight sensors have a documented theoretical lower bound
  of zero; no upper limits are provided. Missing values remain missing
  and unscored, not inferred. `--bounds-csv PATH` accepts a replacement
  specification CSV with sensor_id, physical_min, physical_max columns.
  Empirical and physical ranges have separate output folders.
- Rate of change uses cycles, not seconds. No signals are compared across
  distinct engines. EWMA and CUSUM reset every 80 readings (including
  partial final sections of raw training histories) to approximate the
  attack output window horizon; CUSUM does not reset on individual alarms.
- Kalman uses independent scalar filters, a random-walk transition, Q/R=0.05,
  and heuristic measurement variance from half the clean first-difference
  variance. It is not an engine physics model.
- Constant channels: z-score uses a numerical tolerance and flags true
  departures with an infinite z-score; multivariate standardization
  uses scale 1 for near-constant channels. Correlation excludes pairs
  undefined in any calibration window; a newly undefined required pair
  in test data makes the window unscorable. PCA reconstruction error
  alone does not detect every in-subspace anomaly.
- With a raw training file, correlation calibration uses nonoverlapping
  windows aligned to each engine's end. Incomplete windows are excluded.
- Neural training minimizes MSE on clean data; it does not use the RUL
  values, FGSM labels, or attack optimization code. Anomaly scores are
  descriptive and must be validated on held-out clean examples.

## Output

Under `resultsRUL/anomaly_detection/`:

- `comparison.csv`: aggregate file flag rates for clean and FGSM by method,
  including number of scorable files; do not compare per-check flag rates
  as if all methods had the same unit of analysis.
- `<method>/thresholds.csv`: calibration source and calibrated thresholds.
- `<method>/summary.csv`: per-file counts or per-window correlation score.
- `<method>/scores.csv`: all tested readings/transitions or multivariate
  scores, with flag; `flags.csv` includes only flagged rows.
- `correlation/pair_details.csv` and `reference_pairs.csv` contain the
  pairwise correlation measurements and reference values.
- `pca/model.npz`, `autoencoder/model.npz`, `lstm/model.npz`: trained weights
  and scaling statistics.

Rows flagged within an adversarial file are anomalies relative to the
model, not proof that the corresponding cell was modified. A file-level
alarm means at least one scored unit was flagged, not necessarily complete
attack detection. Rerunning overwrites reports in the chosen output directory.

## Validation

All 11 methods executed on eight actual clean/FGSM pairs from the repository
using NumPy 2.3.5 and pandas 2.2.3. Finite differences checked the manual
autoencoder and LSTM gradients. Python 3.6 syntax compatibility checked;
runtime compatibility of older NumPy/pandas installations was not tested.
