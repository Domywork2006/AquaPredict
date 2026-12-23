#include <AdsSensor.h>
const int SDA_PIN = 8, SCL_PIN = 9;
Adafruit_ADS1115 ads;
bool ready;

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  ready = ads.begin(0x48);
  if (ready) ads.setGain(GAIN_ONE);
}

void loop() {
  if (!ready) Serial.println("ADS1115 not found at 0x48");
  else {
    double mv = aquapredict::readAdsMillivolts(ads, 1);
    if (isfinite(mv)) Serial.printf("ADS A1: %.1f mV\n", mv);
    else Serial.println("Invalid or clipped ADS reading");
  }
  delay(1000);
}
