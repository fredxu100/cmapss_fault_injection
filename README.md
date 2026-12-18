# C-MAPSS Fault Injection

This research project investigates the adversarial robustness of recurrent
neural networks (RNNs) for Remaining Useful Life (RUL) prediction using
NASA's C-MAPSS turbofan engine degradation dataset.

## Objective

Evaluate the effectiveness of Fast Gradient Sign Method (FGSM)
perturbations under physically realistic sensor constraints to identify
potential vulnerabilities in RUL prediction models.

## Repository Structure

- `cmapss_data/` — NASA C-MAPSS datasets (FD001–FD004).
- `cmapss_rnn/` — RNN training, preprocessing, and evaluation.
- `fgsm_attack/` — FGSM implementation and robustness experiments.
- `models/` — Pretrained RNN model checkpoints.

## Evaluation Metrics

- **RMSE:** Root Mean Squared Error of RUL predictions.
- **S-score:** Asymmetric prediction error metric that penalizes
  RUL overestimation more heavily than underestimation.

Baseline and perturbed model performance are compared using both metrics.