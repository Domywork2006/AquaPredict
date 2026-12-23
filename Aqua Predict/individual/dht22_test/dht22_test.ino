#include <DHT.h>
const int DHT_PIN = 18;
DHT dht(DHT_PIN, DHT22);

void setup() {
  Serial.begin(115200);
  dht.begin();
}

void loop() {
  float t = dht.readTemperature(), h = dht.readHumidity();
  if (isnan(t) || isnan(h)) Serial.println("DHT22 unavailable");
  else Serial.printf("Air: %.1f C | Humidity: %.1f %%\n", t, h);
  delay(2500);
}
