#pragma once
#include <PhSensor.h>

// Diagram pin assignments. Verify against your ESP32-S3 board.
constexpr int SDA_PIN = 8, SCL_PIN = 9;
constexpr int ONE_WIRE_PIN = 4, DHT_PIN = 18;
constexpr int PH_CHANNEL = 0, TURBIDITY_CHANNEL = 1;
constexpr bool USE_DHT22 = true, USE_TURBIDITY = true;
// Experimental MLP candidate. Keep false for the existing boosted-tree model.
constexpr bool USE_STUDY_MLP = false;
// Millivolts measured at ADS1115 A0 in the two buffer solutions.
const aquapredict::PhCalibration PH_CAL = {NAN, 7.0, NAN, 4.0};
constexpr unsigned SAMPLE_SECONDS = 60;
constexpr unsigned SAMPLE_INTERVAL_MS = SAMPLE_SECONDS * 1000;
