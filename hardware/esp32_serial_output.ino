// Call sendReading() from your existing calibrated sensor sketch.
// Set Serial.begin(115200) in setup(). Send at a steady interval.
void sendReading(float ph, float temperatureC) {
  if (isnan(ph) || isnan(temperatureC)) return;
  Serial.print("{\"ph\":");
  Serial.print(ph, 3);
  Serial.print(",\"temperature_c\":");
  Serial.print(temperatureC, 3);
  Serial.println("}");
}
