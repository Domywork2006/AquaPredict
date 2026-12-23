# Model 6 — Aquaponics dissolved oxygen estimation

## Abstract

This study investigates whether dissolved oxygen (DO) can be estimated from pH, water temperature and turbidity when a dedicated DO sensor is unavailable. Model 6 uses the public Sensor Based Aquaponics Fish Pond Datasets collected at the University of Nigeria, Nsukka, Enugu State, Nigeria. A gradient-boosted regression model was trained on current and past sensor measurements and time of day, without using DO as an input. The dataset offers a useful starting point for Kerala because freshwater fish culture and pond monitoring are relevant in the state, and the available measurements overlap with the proposed ESP32-S3 hardware. However, Nigerian aquaponics and Kerala ponds may differ in monsoon conditions, water exchange, salinity, species and management. Leave-one-pond-out evaluation gave a mean absolute error of 5.50 on the dataset's provisionally interpreted mg/L scale, compared with 5.23 for a median baseline. The model therefore has not demonstrated reliable transfer or low-oxygen detection. Local measurements paired with a calibrated DO reference are required before operational use.

## Data and geographic relevance

- Source [dataset publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253161/) and [Kaggle dataset](https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets).
- The source describes an aquaponics installation in Nsukka, Nigeria. It contains pond sensor recordings, including pH, temperature, turbidity and DO. The downloaded archive contains 11 pond CSV files.
- The [Kerala State Planning Board report](https://spb.kerala.gov.in/sites/default/files/inline-files/Layout%20Harvesting%20the%20potential%20of%20Inland%20aquaculture_0_0.pdf) describes inland freshwater and brackish aquaculture. The dataset is relevant to investigating freshwater monitoring methods. It provides no direct evidence of accuracy in Kerala, particularly in brackish water.
- Some raw DO column names say g/ml, while the publication describes mg/L. Numeric values are provisionally interpreted as mg/L. Confirm the original units with the data authors before relying on the reported errors. Many turbidity readings equal 100, which may reflect sensor limits or recording practices.

## Evaluation

The pipeline screens implausible or missing readings, takes the last valid observation in each five-minute bucket and requires readings at 15, 30 and 60 minutes earlier. Screening uses temperature 10–40, pH 0–14, turbidity 0–1000 and DO 0–30. Zero DO is retained. Timestamps are treated as source-local wall time. These choices can affect results and do not establish sensor calibration.

The model estimates current DO, using pH, temperature, turbidity, their lags and time of day. It does not forecast future DO or use measured DO as an input. Training used 80,925 complete windows across nine ponds. Each leave-one-pond-out fold trains on the other ponds. Reported errors are equally weighted across ponds. A separate chronological holdout uses the last 20% of the overall time span.

| Evaluation | With turbidity MAE | Without turbidity MAE | Median baseline MAE |
|---|---:|---:|---:|
| Leave-one-pond-out mean | 5.50 | 5.57 | 5.23 |
| Chronological holdout | 12.20 | 3.27 | 2.38 |

Errors use the provisional mg/L interpretation. The chronological split also changes the mix of ponds, so it measures both time and distribution shift. The model missed all 51 low-DO observations in that holdout at the exploratory threshold of 2 mg/L. The saved model is refitted on all complete windows for research and has no independent deployment validation.

## Next steps

Collect paired local sensor readings and calibrated DO measurements across ponds, seasons and times of day. Reserve whole ponds and later dates for evaluation. Check sensor units, clipping and calibration, then compare against simple baselines and measure low-DO recall. Use a qualified DO measurement method for decisions until local performance is established.
