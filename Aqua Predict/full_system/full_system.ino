#include <Arduino.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <DHT.h>
#include <AdsSensor.h>
#include <esp_timer.h>
#include <Model5.h>
#include "Config.h"

using aquapredict::Estimate;
static aquapredict::Model5 model(USE_STUDY_MLP);
static Adafruit_ADS1115 ads;
static DHT dht(DHT_PIN, DHT22);
struct Sample {
  double ph, temperature;
  double turbidity_mv, air_temperature, humidity;
  uint64_t seconds;
  unsigned local_day_seconds;
};
static QueueHandle_t samples;
static portMUX_TYPE clock_lock = portMUX_INITIALIZER_UNLOCKED;
static int32_t clock_offset = -1;

static uint64_t uptimeSeconds() { return esp_timer_get_time() / 1000000ULL; }

static int32_t getOffset() {
  portENTER_CRITICAL(&clock_lock);
  int32_t value = clock_offset;
  portEXIT_CRITICAL(&clock_lock);
  return value;
}

static void sensorTask(void*) {
  OneWire bus(ONE_WIRE_PIN);
  DallasTemperature temperatureSensor(&bus);
  temperatureSensor.begin();
  for (;;) {
    temperatureSensor.requestTemperatures();
    float temperature = temperatureSensor.getTempCByIndex(0);
    double mv = aquapredict::readAdsMillivolts(ads, PH_CHANNEL), ph;
    int32_t offset = getOffset();
    if (temperature == DEVICE_DISCONNECTED_C || temperature < -55 || temperature > 125 ||
        !aquapredict::phFromMillivolts(mv, PH_CAL, ph)) {
      Serial.println("Sensor reading invalid or pH calibration missing");
    } else if (offset < 0) {
      Serial.println("Set local time with TIME HH:MM:SS");
    } else {
      uint64_t seconds = uptimeSeconds();
      double turbidity = USE_TURBIDITY ? aquapredict::readAdsMillivolts(ads, TURBIDITY_CHANNEL) : NAN;
      double air = USE_DHT22 ? dht.readTemperature() : NAN;
      double humidity = USE_DHT22 ? dht.readHumidity() : NAN;
      Sample sample = {ph, temperature, turbidity, air, humidity, seconds,
                       unsigned((seconds % 86400 + offset) % 86400)};
      xQueueOverwrite(samples, &sample);
    }
    vTaskDelay(pdMS_TO_TICKS(SAMPLE_INTERVAL_MS));
  }
}

static void printNumberOrNull(double value) {
  if (isfinite(value)) Serial.printf("%.3f", value);
  else Serial.print("null");
}

static void inferenceTask(void*) {
  Sample sample;
  Estimate estimate;
  for (;;) {
    if (xQueueReceive(samples, &sample, portMAX_DELAY) == pdTRUE &&
        model.predict(sample.ph, sample.temperature, sample.seconds, sample.local_day_seconds, estimate)) {
      Serial.printf("{\"ph\":%.3f,\"temperature_c\":%.3f,\"estimated_do_mg_l\":%.3f,"
                    "\"history_used\":%s,\"outside_training_range\":%s,",
                    sample.ph, sample.temperature, estimate.do_mg_l,
                    estimate.history_used ? "true" : "false",
                    estimate.outside_training_range ? "true" : "false");
      Serial.print("\"turbidity_mv\":"); printNumberOrNull(sample.turbidity_mv);
      Serial.print(",\"air_temperature_c\":"); printNumberOrNull(sample.air_temperature);
      Serial.print(",\"humidity_pct\":"); printNumberOrNull(sample.humidity);
      Serial.println("}");
    }
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(200);
  if (SDA_PIN < 0 || SCL_PIN < 0 || ONE_WIRE_PIN < 0) {
    Serial.println("Set sensor pins in Config.h");
    return;
  }
  Wire.begin(SDA_PIN, SCL_PIN);
  if (!ads.begin(0x48)) {
    Serial.println("ADS1115 not found at 0x48");
    return;
  }
  ads.setGain(GAIN_ONE);
  if (USE_DHT22) dht.begin();
  samples = xQueueCreate(1, sizeof(Sample));
  if (!samples) {
    Serial.println("Could not create sample queue");
    return;
  }
  xTaskCreatePinnedToCore(sensorTask, "sensors", 4096, nullptr, 1, nullptr, 0);
  xTaskCreatePinnedToCore(inferenceTask, "model5", 6144, nullptr, 1, nullptr, 1);
  Serial.println("Set local time with TIME HH:MM:SS");
}

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    int h, m, s;
    char extra;
    if (sscanf(command.c_str(), "TIME %d:%d:%d%c", &h, &m, &s, &extra) == 3 &&
        h >= 0 && h < 24 && m >= 0 && m < 60 && s >= 0 && s < 60) {
      int32_t offset = (h * 3600 + m * 60 + s - int32_t(uptimeSeconds() % 86400) + 86400) % 86400;
      portENTER_CRITICAL(&clock_lock);
      clock_offset = offset;
      portEXIT_CRITICAL(&clock_lock);
      Serial.println("Local time set");
    }
  }
  delay(20);
}
