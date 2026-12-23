# Model 5 live monitoring guide

## What was trained

The selected model estimates current DO from pH, temperature, local time and pH/temperature readings 15, 30 and 60 minutes earlier. It uses no DO input. Training compared Ridge, two boosted trees, a current-only boosted tree and a current-only forest. Selection used validation MAE. The selected model was a small boosted tree. When history is missing, the monitor uses a separately trained current-only model.

Duplicate pond timestamps were averaged. A lag uses the most recent reading at or before the requested time, up to five minutes old. Training and live inference use the same rule. Four ponds were held out of training. The final period was held out by date.

## Results

| Later test data | New MAE | Previous Model 5 MAE |
|---|---:|---:|
| Known ponds | 1.94 mg/L | 2.03 mg/L |
| Unseen ponds | 2.47 mg/L | 2.41 mg/L |

Training MAE was 1.48 mg/L and validation MAE was 2.53 mg/L before refitting. The gap suggests overfitting or changing conditions. The history model detected 0 of 378 readings below 2 mg/L in the later unseen-pond test. It is unsuitable for low-oxygen safety alerts. The same dataset and test periods were used in earlier experiments, so these results need independent field validation.

See `model_5_live_metrics.csv` and `model_5_low_do_checks.csv` for full results. The earlier Model 5 and Model 4 remain available.

## Run the monitor on Windows

From the project folder, run

```powershell
.\.venv\Scripts\python.exe src/live_monitor.py --demo
```

The demo replays historical readings and shows the reference DO. For an ESP32 connected by USB, close any serial monitor using the same port, then run

```powershell
.\.venv\Scripts\python.exe src/live_monitor.py --port COM3 --baud 115200
```

Replace COM3 with the device's port. Windows uses its built-in serial reader. On other systems, install pyserial in the Python environment and specify the device port. The physical sensors and serial connection have not been tested here.

The ESP32 should send one JSON object per line, using calibrated sensor values. For example

```json
{"ph":8.1,"temperature_c":26.4}
```

An optional `timestamp` must be local pond time without a timezone offset. Without it, the computer's local clock is used. Set both clocks to the pond's local time. The helper in `hardware/esp32_serial_output.ino` can be called from an existing sensor sketch after `Serial.begin(115200)`. It does not implement sensor drivers or calibration.

Send readings regularly, ideally every minute or faster. The model needs up to an hour of history. The display identifies the current-only fallback during warm-up or gaps. Input values beyond the training range are flagged. The monitor logs readings to `logs/model_5_readings.csv`. Use `--log path\to\file.csv` to choose another file.

## Check the model in the field

1. Calibrate the pH and temperature sensors and check their readings against reference instruments.
2. Collect simultaneous readings with a calibrated DO meter at the same pond location and depth. Record the local timestamp and actual DO in a CSV with columns `timestamp,reference_do_mg_l`. Use one pond per file.
3. Compare the log with the reference file. For example

```powershell
.\.venv\Scripts\python.exe src/check_model_5.py logs/model_5_readings.csv reference.csv --tolerance-seconds 30
```

4. Inspect matched count, MAE, RMSE, R² and low-DO precision and recall. Check multiple days and ponds, including low-oxygen periods. If there are no low-DO examples, recall cannot establish detection skill. Compare against the existing model and a simple baseline before considering operational use.

The DO display is an estimate of current oxygen. It is not a measured value or a next-hour forecast. Use a calibrated DO meter for safety decisions.

## Reproduce training and tests

```powershell
$env:OMP_NUM_THREADS = "4"
.\.venv\Scripts\python.exe src/model_5_live.py
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Training writes `models/virtual_do_model_5_live.joblib` and the Model 5 live reports. It also loads the earlier `models/virtual_do_model_5.pkl` for comparison. If that file is missing, first run `src/model_5_virtual_do.py`.
