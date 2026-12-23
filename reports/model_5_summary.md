# Model 5 — Virtual DO sensor

Model 5 estimates current dissolved oxygen using pH, water temperature and the sine and cosine of local time of day. It uses measured DO only as the training and evaluation target. It does not forecast the next hour or provide a validated safety alert.

## Experiment

The cleaned dataset contains 72,119 readings from 17 ponds. Four ponds were reserved using a fixed random seed. For the remaining ponds, the first 60% of the overall calendar span was used for training, the next 20% for model selection, and the final 20% for testing. The final model was refitted on the first 80% of the calendar span. The unseen-pond test uses the final period of the four reserved ponds. Exact cutoffs and pond IDs are in `model_5_metadata.json`.

Ridge regression and two Random Forest depths were compared using validation MAE. The depth-8 forest was selected. Its initial training MAE was 1.68 mg/L and validation MAE was 2.51 mg/L. The depth-14 forest had training MAE 1.43 and validation MAE 2.64 mg/L. This gap suggests overfitting or a change in conditions across periods. The deeper forest generalized less well on validation.

| Final evaluation | Model MAE (mg/L) | Median baseline MAE (mg/L) | Model RMSE (mg/L) | Model R² |
|---|---:|---:|---:|---:|
| Later dates, known ponds | 2.02 | 3.49 | 2.64 | 0.624 |
| Later dates, unseen ponds | 2.42 | 4.27 | 3.06 | 0.616 |

The baseline predicts the median DO of the development data. Results show improvement over that baseline, with substantial remaining error. The data do not establish reliability on a new farm or near critical low-DO levels. Use a calibrated DO meter for verification and collect independent local measurements before operational use. Model 4 and its files are unchanged.

## Reproduce

Run `python src/model_5_virtual_do.py` from the project root, or open `notebooks/04_Model_5_Virtual_DO.ipynb`. Training replaces only the Model 5 artifacts. The saved estimator is `models/virtual_do_model_5.pkl` and full metrics are in `reports/model_5_metrics.csv`.
