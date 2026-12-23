#include <PhSensor.h>
#include <AdsSensor.h>

const int SDA_PIN = 8, SCL_PIN = 9;
Adafruit_ADS1115 ads;
bool ready = false;
// Measure millivolts at ADS1115 A0 in each buffer.
const aquapredict::PhCalibration CAL = {NAN, 7.0, NAN, 4.0};

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  ready = ads.begin(0x48);
  if (ready) ads.setGain(GAIN_ONE);
}

void loop() {
  if (!ready) {
    Serial.println("ADS1115 not found at 0x48");
  } else {
    double mv = aquapredict::readAdsMillivolts(ads, 0), ph;
    Serial.printf("ADS A0: %.1f mV", mv);
    if (aquapredict::phFromMillivolts(mv, CAL, ph)) Serial.printf(" | pH: %.2f", ph);
    else Serial.print(" | Set valid buffer calibration values");
    Serial.println();
  }
  delay(1000);
}
