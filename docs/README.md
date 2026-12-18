
# C-MAPSS FGSM Vulnerability Analysis

## 1. Constraints and Objective Definitions

Evaluate the effectiveness of FGSM on the NASA C-MAPSS dataset RNN under realistic, physically possible conditions to characterize potential RUL model vulnerabilities in an offline research environment.

### Definitions

- **Evaluate:** Compare baseline RMSE and S-score against FGSM RMSE and S-score.
- **Effectiveness:** Magnitude of change in RMSE and S-score.
- **Realistic:** The methodology must satisfy Level 1 and ideally address Levels 2–3.
- **Identify:** Characterize sensor perturbations and their effects on RUL predictions.

### Realism Levels

| Level | Definition | Description |
|-------|------------|-------------|
| Level 1 | Physically Possible | Sensor values must satisfy physical limitations (e.g., temperature cannot be below absolute zero). |
| Level 2 | Fault Detection | Evaluate perturbations against basic fault detection methods, including range checks, slew-rate checks, and z-score analysis. |
| Level 3 | Physical Feasibility | Investigate whether simulated measurement faults have credible physical counterparts through documented evidence or isolated laboratory validation. |

## 2. Output Objective

Generate CSV files documenting offline FGSM experiments that satisfy at least one of the following evaluation criteria:

- A 50% or greater increase in RMSE.
- A false-positive RUL maintenance prediction.
- A false-negative RUL maintenance prediction.

Results must document the applicable realism constraints.

### RUL Maintenance Classification

A maintenance threshold of 30 cycles is selected for this study.

- **False Positive:** Maintenance is predicted when the ground-truth RUL exceeds 30 cycles.
- **False Negative:** Maintenance is not predicted when the ground-truth RUL is 30 cycles or less.

Clean and perturbed predictions must be evaluated separately against ground-truth RUL.

## 3. Output Roadmap and Deliverables

### 3.1. Baseline

Obtain and evaluate the trained C-MAPSS RNN benchmark (`rul_rnn.pt`).

- [ ] Obtain trained RNN checkpoint.
- [ ] Calculate baseline RMSE.
- [ ] Calculate baseline S-score.

**Deliverables:**

- Trained `.pt` model checkpoint.
- Baseline RMSE.
- Baseline S-score.

### 3.2. Constraints

Characterize the sensor inputs and establish the scope of physically realistic robustness evaluation.

- [ ] Identify the sensor variables feeding into `rul_rnn.pt`.
- [ ] Extract C-MAPSS statistics for each sensor:
  - Minimum.
  - Maximum.
  - Mean.
  - Standard deviation.
- [ ] Investigate physical sensor correspondence for at least four C-MAPSS variables.
- [ ] Document Level 1 physical validity requirements using dataset statistics and engineering references.
- [ ] Evaluate Level 2 fault detection methods:
  - Range checks.
  - Slew-rate checks.
  - Z-score analysis.
- [ ] Investigate Level 3 physical feasibility through documented evidence.

**Deliverables:**

- Sensor statistics CSV.
- Sensor references.
- Constraint specification.

### 3.3. Implementation

Implement an offline FGSM robustness evaluation using the baseline model and documented constraints from Sections 3.1 and 3.2.

**Deliverables:**

- FGSM evaluation script.
- Constraint-validation results.

### 3.4. Literature Comparison

Compare results against the original research papers.

- [ ] Evaluate differences between unconstrained and constrained benchmark results.
- [ ] Document limitations introduced by physical constraints.
- [ ] Compare experimental findings with published results.

**Deliverables:**

- Comparative analysis.
- Constraint-related observations.

### 3.5. Results

Generate plots and CSV files documenting the experimental results.

**Deliverables:**

- Baseline versus perturbed RUL prediction plots.
- RMSE comparison.
- S-score comparison.
- Maintenance classification results.
- Fault-detection evaluation results.
- Experimental results CSV files.

## 4. References

1. Saxena et al., *Damage Propagation Modeling for Aircraft Engine Prognostics*, 2008.
2. Maillard et al., *Minimal Adversarial Attacks on Predictive Maintenance*, 2024.
3. NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) Dataset.
