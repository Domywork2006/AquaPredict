# AquaPredict — AI-Assisted Smart Aquaculture Monitoring

AquaPredict is an AI-assisted smart aquaculture monitoring and early-warning system designed to help fish farmers monitor pond water conditions and anticipate potentially dangerous dissolved oxygen (DO) conditions.

The project combines water-quality data, machine learning, time-series feature engineering, and a farmer-oriented decision-support system. The current software prototype uses historical aquaculture pond data to forecast dissolved oxygen for the next hour and estimate the risk of a low-DO event.

The next development phase will integrate the trained AI system with physical sensors and ESP32-based hardware for live pond monitoring.

---

## Project Objective

The main objective of AquaPredict is to develop a practical and low-cost smart aquaculture system that can:

* Monitor important pond water-quality parameters.
* Forecast future dissolved oxygen levels.
* Detect increasing low-DO risk before a critical condition develops.
* Provide simple farmer-oriented warnings.
* Eventually integrate real-time sensor measurements through ESP32 hardware.
* Support better water-quality management and reduce avoidable fish stress and mortality.

---

## Current Project Status

### Software / AI Phase — Completed

The current prototype has successfully completed the following stages:

* Aquaculture dataset collection
* Data cleaning and preprocessing
* Exploratory data analysis
* Time-series feature engineering
* DO forecasting model development
* Low-DO classification model development
* Model comparison and correction
* Model evaluation
* Model serialization
* Farmer-oriented inference system
* Simulated ESP32 sensor input
* Automatic sensor-history feature generation
* Sequential changing-condition simulation
* Low-DO early-warning demonstration
* Report-ready visualizations

### Hardware Integration — Next Phase

The next stage will integrate:

**DO sensor + pH sensor + temperature sensor → ESP32 → gateway → AquaPredict → farmer alert**

The physical hardware system has not yet been integrated with the trained model.

---

# System Architecture

## Current Software Architecture

```text
Historical Pond Data
        │
        ▼
Data Preprocessing
        │
        ▼
Feature Engineering
        │
        ▼
Model 4
   ┌────┴────┐
   ▼         ▼
DO Forecast  Low-DO Classifier
   │         │
   ▼         ▼
Next-hour    Risk Probability
DO
   └────┬────┘
        ▼
Farmer Decision Support
```

## Planned Hardware Architecture

```text
              AQUACULTURE POND
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
      DO Sensor   pH Sensor  Temperature
          │          │          │
          └──────────┼──────────┘
                     ▼
              ESP32 Sensor Node
                     │
                     ▼
                ESP32 Gateway
                     │
                     ▼
             AI / Inference System
                     │
              ┌──────┴──────┐
              ▼             ▼
        DO Forecast     Low-DO Risk
              │             │
              └──────┬──────┘
                     ▼
              Farmer Dashboard
                     │
                     ▼
                 Alert / Advice
```

The ML model will initially run on a Python-based computing system rather than directly on the ESP32.

---

# Dataset

The current model development uses continuous aquaculture water-quality measurements containing:

* Date/Time (IST)
* Dissolved Oxygen (mg/L)
* pH
* Temperature (°C)
* Quality-control flags
* Pond ID

### Processed Dataset

```text
data/processed/fwi_continuous_clean.csv
```

The processed dataset contains approximately **72,119 records** after cleaning.

---

# Data Preprocessing

The preprocessing pipeline included:

1. Loading multiple raw pond data files.
2. Combining the available measurements.
3. Converting timestamps into a consistent datetime format.
4. Handling quality-control information.
5. Identifying abnormal and unreliable measurements.
6. Cleaning the continuous water-quality dataset.
7. Preparing the data for time-series modelling.
8. Organizing measurements by pond and time.
9. Creating model-ready features.

The cleaned dataset is stored in:

```text
data/processed/fwi_continuous_clean.csv
```

---

# Feature Engineering

AquaPredict Model 4 uses 14 features.

### Current measurements

* DO (mg/L)
* pH
* Temperature (°C)

### Time features

* sin_hour
* cos_hour

### Previous DO measurements

* DO (mg/L)_lag1
* DO (mg/L)_lag2
* DO (mg/L)_lag3

### Previous pH measurements

* pH_lag1
* pH_lag2
* pH_lag3

### Previous temperature measurements

* Temperature (°C)_lag1
* Temperature (°C)_lag2
* Temperature (°C)_lag3

The lag features allow the model to use recent pond conditions when forecasting the next-hour dissolved oxygen level.

---

# Machine Learning Models

AquaPredict currently contains two trained models:

### 1. DO Forecasting Model

Predicts the dissolved oxygen concentration for the next hour.

```text
Current conditions
       +
Recent water-quality history
       ↓
AquaPredict Forecasting Model
       ↓
Predicted DO (next hour)
```

### 2. Low-DO Classification Model

Estimates the probability of a low-DO condition and generates a warning classification.

```text
Current conditions
       +
Recent water-quality history
       ↓
Low-DO Classifier
       ↓
Risk probability
       ↓
Low-DO warning
```

---

# Model Performance

## DO Forecasting

The corrected Model 4 achieved:

| Metric | Model 3 | Corrected Model 4 |
| ------ | ------: | ----------------: |
| MAE    |  0.7017 |        **0.6640** |
| RMSE   |  1.0495 |        **1.0163** |
| R²     |  0.9435 |        **0.9471** |

The persistence baseline produced:

| Metric | Persistence Baseline |
| ------ | -------------------: |
| MAE    |               1.0941 |
| RMSE   |               1.4679 |
| R²     |               0.8894 |

The corrected forecasting model therefore provides a stronger forecasting result than the persistence baseline on the evaluated dataset.

## Low-DO Classification

| Metric    | Model 3 | Corrected Model 4 |
| --------- | ------: | ----------------: |
| Accuracy  |  0.9716 |            0.9714 |
| Precision |  0.7875 |            0.7834 |
| Recall    |  0.9146 |        **0.9272** |
| F1        |  0.8463 |        **0.8493** |
| ROC-AUC   |  0.9901 |        **0.9925** |

These metrics represent the current evaluation results from the available dataset and experimental setup.

---

# Farmer Inference System

The inference system allows AquaPredict to receive current pond conditions together with recent historical measurements.

The system produces:

* Current DO
* Current pH
* Current temperature
* Predicted next-hour DO
* Low-DO probability
* Low-DO warning
* Farmer-oriented decision support

Example:

```text
AQUAPREDICT
SMART AQUACULTURE MONITORING

Current DO              : 3.80 mg/L
Current pH              : 8.56
Current Temperature     : 26.97 °C

Predicted DO (1 hour)   : 3.11 mg/L
Low-DO Risk             : 10.0%

DECISION SUPPORT

NO LOW-DO WARNING
Continue routine monitoring.
```

---

# Simulated ESP32 Integration

Before connecting physical sensors, the software pipeline was tested using simulated ESP32-style measurements.

Example sensor input:

```text
DO            : 4.20 mg/L
pH            : 8.10
Temperature   : 26.40 °C
```

The system automatically generated the required 14 model features using the latest sensor reading and the previous three readings.

Example output:

```text
Current DO              : 4.20 mg/L
Current pH              : 8.10
Current Temperature     : 26.40 °C

Predicted DO (1 hour)   : 5.21 mg/L
Low-DO probability      : 2.00%

NO LOW-DO WARNING
Continue routine monitoring.
```

---

# Changing-Condition Early-Warning Demonstration

A sequential simulation was also performed to test how the system responds to deteriorating DO conditions.

| Reading | Current DO | Predicted DO | Low-DO Risk | Warning |
| ------: | ---------: | -----------: | ----------: | ------- |
|       1 |       3.80 |         5.32 |          1% | No      |
|       2 |       3.20 |         4.17 |          6% | No      |
|       3 |       2.60 |         2.54 |         27% | No      |
|       4 |       2.10 |         1.76 |         68% | **Yes** |

This proof-of-concept simulation demonstrated that the system can respond to progressively deteriorating DO conditions and trigger a low-DO warning.

This is a simulation result and does not yet represent live sensor validation.

---

# Project Figures

The current figures include:

```text
figures/
├── actual_vs_predicted_do.png
├── aquapredict_early_warning_simulation.png
├── aquapredict_low_do_risk_simulation.png
├── feature_importance_model_4.png
├── model_3_vs_model_4_comparison.png
├── prediction_error_distribution.png
└── representative_pond_forecast.png
```

These figures are used for model evaluation, forecasting analysis, and demonstration of the early-warning system.

---

# Saved Models

The trained models and feature configuration are stored in:

```text
models/
├── do_forecasting_model_4.pkl
├── low_do_classifier_model_4.pkl
└── do_forecasting_features.pkl
```

These files allow the trained models to be loaded for inference without retraining.

---

# Repository Structure

```text
AquaPredict/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── figures/
│
├── models/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_DO_Forecasting.ipynb
│   └── 03_Farmer_Inference.ipynb
│
├── reports/
│   ├── do_forecasting_classification_results.csv
│   └── do_forecasting_regression_results.csv
│
├── src/
│   └── prepare_fwi_data.py
│
└── README.md
```

---

# Technologies Used

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* Joblib / Pickle model serialization

### Development

* Jupyter Notebook
* VS Code
* Git
* GitHub

### Planned Hardware

* ESP32
* Dissolved Oxygen sensor
* pH sensor
* DS18B20 waterproof temperature sensor

### Planned System Components

* ESP32 sensor node
* ESP32 gateway
* Python inference system
* Farmer dashboard / alert interface

---

# Future Development

## Phase 1 — Completed

* Dataset preparation
* EDA
* DO forecasting
* Low-DO classification
* Model evaluation
* Model serialization
* Farmer inference
* Simulated sensor integration
* Early-warning demonstration

## Phase 2 — Hardware Integration

* ESP32 sensor-node development
* DS18B20 integration
* pH sensor integration
* DO sensor integration
* Sensor calibration
* Live sensor data acquisition
* Sensor-history buffer

## Phase 3 — Communication

* ESP32 gateway integration
* Sensor-to-gateway data transfer
* Live data pipeline

## Phase 4 — Live AI Integration

```text
Live Sensors
     ↓
ESP32
     ↓
Live Data
     ↓
Feature Generation
     ↓
AquaPredict
     ↓
Prediction + Risk
```

## Phase 5 — Farmer Application

The final system is planned to provide a simple farmer-facing interface containing:

* Current water-quality conditions
* Next-hour DO forecast
* Low-DO risk
* Warning status
* Recommended monitoring/action information
* Historical trends

---

# Long-Term Scope

Future versions may incorporate additional parameters and capabilities such as:

* Turbidity monitoring
* Additional water-quality parameters
* Automated aeration control
* Mobile application
* Cloud-based monitoring
* Solar-powered operation
* Disease-risk prediction
* AI/ML-based aquaculture decision support
* Multi-pond monitoring
* Farmer notifications

These features are part of the future development scope and are not yet implemented in the current prototype.

---

## Model 6 aquaponics experiment

The [Model 6 abstract](reports/model_6_aquaponics/abstract.md) describes the separate Nigerian aquaponics dataset, its relevance to Kerala, and the held-out evaluation. The [notebook](notebooks/07_Model_6_Aquaponics.ipynb) and [dataset guide](data/model_6_aquaponics/README.md) accompany the research model. Model 6 has not been integrated into the ESP32-S3 sketch and is not validated for live oxygen alerts.

## Model 5 live monitoring experiment

The [study-inspired Model 5 experiment](reports/model_5_study_method.md) compares a feedforward neural network with the boosted-tree model across 17 held-out ponds. The boosted tree remains the default. The experimental MLP is available in the [ESP32-S3 folder](Aqua%20Predict/README.md) and the [study notebook](notebooks/06_Model_5_Study.ipynb).

The [live monitoring guide](reports/model_5_live_guide.md) covers the virtual DO estimator, its evaluation, ESP32 serial input, and field checks. The model remains experimental and is unsuitable for low-oxygen safety alerts. Open [the monitoring notebook](notebooks/05_Model_5_Live_Monitoring.ipynb) for the results.

Model 5 estimates current dissolved oxygen from pH, temperature and time. The live version also uses recent pH and temperature history. It does not require a DO sensor as an input. The [original Model 5 notebook](notebooks/04_Model_5_Virtual_DO.ipynb) records the initial experiment.

Run the desktop demonstration from the project folder on Windows with

```powershell
.\.venv\Scripts\python.exe src/live_monitor.py --demo
```

For a connected ESP32, use `--port COM3` in place of `--demo` and select the correct port. Physical hardware testing is still pending. Model 5 missed all 378 low-DO readings in the later unseen-pond test. Verify estimates using a calibrated DO meter before operational use.

## Model 4 generalization audit

The saved regressor achieved training MAE of 0.238 mg/L and test MAE of 0.664 mg/L on the notebook split. A fresh copy trained on earlier data from a subset of ponds achieved 0.659 mg/L on later known ponds and 0.829 mg/L on later unseen ponds. Persistence achieved 1.084 and 1.240 mg/L respectively. The train/test gap suggests some overfitting or distribution shift. The model still outperformed persistence in these tests. Independent field validation remains necessary.

See the [regression audit](reports/model_4_generalization_audit.csv), [classifier audit](reports/model_4_classifier_audit.csv) and [audit script](src/audit_model_4.py). Model 4 files were left unchanged.

# Project Goal

AquaPredict aims to evolve from a machine-learning prototype into a practical **Smart Aquaculture decision-support system** that combines real-time sensing, forecasting, early warning, and farmer-oriented recommendations.

The immediate development goal is to connect the validated software pipeline to physical ESP32-based water-quality sensors and demonstrate live prediction using real pond measurements.
