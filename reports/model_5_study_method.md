# Model 5 study adaptation

Source: Alanis et al., [Cross-System Short-Term Dissolved Oxygen Prediction in Aquaponic Systems Using Multivariate Neural Network Models](https://doi.org/10.3390/app16136298), Applied Sciences, 2026.

## What is being tested

The study used a feedforward network with 64 and 32 ReLU units, temporal windows and leave-one-pond-out evaluation. It forecast future DO using a richer set of variables, including past DO. Its reported normalized errors are not directly comparable with AquaPredict errors in mg/L.

This experiment estimates **current** DO with pH, water temperature, local time and 15-, 30-, 45- and 60-minute pH/temperature lags. The existing dataset has no turbidity column, and the intended hardware has no DO probe. The experiment therefore cannot reproduce the paper's input set or five-minute forecast. The historical data also has much coarser sampling.

## Evaluation

Each pond is held out in turn. Input and target scalers are fitted only on the training ponds. The same held-out rows are used for the MLP, the prior boosted-tree configuration and a training-median baseline. A separate chronological holdout checks later observations. All errors are reported in mg/L.

Stable and volatile subsets are defined using consecutive measured DO changes within 20 minutes. The threshold is the training fold's 75th percentile. These measurements are used for evaluation only. Low-DO precision and recall use the existing experimental threshold of 2 mg/L.

Run `python src/model_5_study.py` from the project root to reproduce. The script saves a separate candidate model and reports under `reports/model_5_study/`. Existing Model 5 and ESP32 code remain unchanged.

The folds and time period come from the existing dataset, which has already informed earlier experiments. Independent pond measurements are still needed for field validation.

## Results

Across 17 leave-one-pond-out folds, mean pond-level MAE was 2.455 mg/L for the MLP and 2.427 mg/L for the boosted tree. Mean pond-level RMSE was 3.105 and 3.019 mg/L respectively. The median baseline had mean MAE of 3.736 mg/L.

The MLP detected 1,098 of 8,406 low-DO readings across the held-out folds (13.1%). The boosted tree detected 507 (6.0%). Both missed most low-DO readings.

On the separate later-date holdout, MLP MAE was 2.139 mg/L and boosted-tree MAE was 2.045 mg/L. The MLP also had higher error in the volatile subsets.

The existing boosted tree remains the default. The study MLP is an experimental option in the ESP32-S3 folder. The final candidate was fitted on all available complete-history rows after evaluation.

See [per-fold results](model_5_study/fold_metrics.csv), [mean results](model_5_study/lopo_mean_metrics.csv) and [the study notebook](../notebooks/06_Model_5_Study.ipynb).
