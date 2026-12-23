# Aqua Predict · ESP32-S3

This folder contains two individual sensor tests and a complete ESP32-S3 sketch. Model 5 runs locally in C++. It estimates **current** dissolved oxygen from pH, temperature and local time, using recent sensor history when available.

## Folder guide

- `individual/ph_test/` tests pH through ADS1115 A0.
- `individual/turbidity_test/` reads ADS1115 A1 in millivolts.
- `individual/temperature_test/` tests the DS18B20 on GPIO4.
- `individual/dht22_test/` tests air temperature and humidity on GPIO18.
- `full_system/` reads both sensors and runs Model 5 on the ESP32-S3.
- `libraries/AquaPredict/` contains the shared C++ model and pH conversion.
- `tools/` and `tests/` contain model export and comparison tools.

## Arduino IDE setup

1. Install the **esp32** board package from Espressif and select your ESP32-S3 board.
2. Copy `libraries/AquaPredict` into your Arduino sketchbook's `libraries` folder. Restart the IDE if needed.
3. Install **OneWire**, **DallasTemperature**, **Adafruit ADS1X15** and **DHT sensor library** using Library Manager. Install their dependencies when prompted.
4. Verify the board pinout and the analog voltages before connecting anything. The diagram uses ADS1115 SDA GPIO8, SCL GPIO9 and address 0x48 with ADDR grounded. Confirm these pins are available on your board.
5. Test each sensor separately. Follow the pH module's calibration procedure using buffer solutions. Enter the measured **ADS1115 A0 millivolts after the divider** for the two buffers in the calibration constants. Values start as `NAN` until you supply them.
6. Open `full_system/full_system.ino`, set the pins and calibration in `Config.h`, then upload.
7. Open Serial Monitor at 115200 baud. Send the current local time, for example `TIME 14:30:00`, with a newline. Set it again after a restart.

The DS18B20 needs the appropriate pull-up and wiring for your sensor module. Check the module documentation. The default GPIO assignments follow the supplied diagram. Confirm them before soldering. The sketch requires real pH calibration values.

## Voltage checks

With a 3.3 V ADS1115 supply, keep each analog input between GND and VDD during normal operation. The ADC gain setting does not raise that limit. Verify the maximum sensor output and divider orientation with a multimeter before connecting A0 or A1.

If R1 is 10 kΩ from sensor output to the ADC node and R2 is 15 kΩ from that node to GND, a 5 V input gives approximately 3.0 V at the node. Check supply and resistor tolerances for sufficient margin. The drawing does not show the resistor junctions explicitly.

## Full system

The sensor task runs on core 0 and the inference task on core 1. A queue passes the latest reading between them. The default sample interval is 60 seconds. The model uses readings from 15, 30 and 60 minutes earlier when available. Until enough history exists, it uses the current-only fallback.

Serial output includes measured pH and water temperature, estimated DO, whether history was used and whether inputs fall outside the training range. Turbidity is displayed as ADS millivolts and needs separate calibration for NTU. DHT22 air temperature and humidity are displayed separately. Neither is a Model 5 input. This sketch prints locally over USB. A network dashboard is not included.

An optional study-inspired MLP is included in `StudyMlp.cpp`. Set `USE_STUDY_MLP` in `full_system/Config.h` to `true` to experiment with it. The default remains the boosted-tree model. The MLP uses an additional 45-minute lag and falls back to the current-only model until history is complete. It is unsuitable for oxygen safety alerts.

**Model 5 is experimental.** It missed all 378 low-DO readings in the later unseen-pond test. Do not use its estimates for oxygen safety alerts. Verify with a calibrated DO meter in the field.

## Model verification

The exported tree predictions were checked against Python on 1,000 historical feature rows for each model. The maximum absolute difference was 0.0 on the host test. ESP32 compilation, flashing and physical sensor tests remain to be performed.

To regenerate the tree source from the project root

```powershell
.\.venv\Scripts\python.exe "Aqua Predict/tools/export_model.py"
```

For a full host C++ comparison, compile `tests/verify.cpp`, `Model5.cpp`, `Model5Trees.cpp` and `StudyMlp.cpp` from the library's `src` directory with that directory on the include path. Then run

```powershell
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe "Aqua Predict/tools/verify_cpp.py" "path/to/verify.exe"
```

The verification checks both tree outputs and the streaming history behavior. The export script uses scikit-learn's internal tree representation, so rerun verification after retraining or changing scikit-learn.

To regenerate and check the study network after training

```powershell
.\.venv\Scripts\python.exe "Aqua Predict/tools/export_study_mlp.py"
.\.venv\Scripts\python.exe "Aqua Predict/tools/verify_study_mlp.py" "path/to/verify.exe"
```

The study-inspired network had slightly higher average error across the 17 held-out ponds. See [the study evaluation](../reports/model_5_study_method.md).
