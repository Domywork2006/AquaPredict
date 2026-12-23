#pragma once
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <math.h>

namespace aquapredict {
// Call begin() on the ADS1115 and set GAIN_ONE before reading.
inline double readAdsMillivolts(Adafruit_ADS1115& ads, uint8_t channel) {
  if (channel > 3) return NAN;
  double sum = 0;
  for (int i = 0; i < 4; ++i) {
    int16_t raw = ads.readADC_SingleEnded(channel);
    if (raw < 0 || raw >= 32767) return NAN;
    sum += ads.computeVolts(raw) * 1000.0;
  }
  return sum / 4.0;
}
}
