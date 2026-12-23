#include <OneWire.h>
#include <DallasTemperature.h>

const int ONE_WIRE_PIN = 4;  // Verify against your board.
OneWire* bus = nullptr;
DallasTemperature* sensor = nullptr;

void setup() {
  Serial.begin(115200);
  if (ONE_WIRE_PIN < 0) return;
  bus = new OneWire(ONE_WIRE_PIN);
  sensor = new DallasTemperature(bus);
  sensor->begin();
}

void loop() {
  if (!sensor) {
    Serial.println("Set ONE_WIRE_PIN in temperature_test.ino");
  } else {
    sensor->requestTemperatures();
    float t = sensor->getTempCByIndex(0);
    if (t == DEVICE_DISCONNECTED_C || t < -55 || t > 125)
      Serial.println("Temperature sensor unavailable");
    else Serial.printf("Temperature: %.2f C\n", t);
  }
  delay(1000);
}
