#include <WiFi.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <DHT.h>
#include <time.h>

#define LOCATION "back"

// Read sensor every 1 minutes
int readInterval = 1;

// resend the data every 10 seconds (non-blocking)
int publishInterval = 10000;



// =========================
// DATA STRUCTURE
// =========================
struct SensorData {
  time_t ts;
  float voltage;
  float current;
  float power;
  float temp;
  float hum;
  int ldr1, ldr2, ldr3, ldr4;
};

// =========================
// SENSOR BUFFER CLASS
// =========================
class SensorBuffer {
private:
  static const int SIZE = 800;

  SensorData data[SIZE];
  int len = 0;

public:
  // =====================
  // ADD
  // =====================
  bool add(const SensorData &d) {

      if (len >= SIZE) {
          Serial.println("Buffer full");
          return false;
      }

      data[len] = d;
      len++;

      return true;
  }

  // =====================
  // REMOVE by ts
  // =====================
  bool removeByTs(time_t ts) {
    for (int i = 0; i < len; i++) {
      if (data[i].ts == ts) {
        for (int j = i; j < len - 1; j++){
          data[j] = data[j + 1];
        }
        len--;
        return true;
      }
    }
    return false;
  }

  bool peek(int index, SensorData &d) {

    if (index < 0 || index >= len) {
      return false;
    }

    d = data[index];
    return true;
  }

  int size() {
    return len;
  }

  bool isEmpty() {
    return len == 0;
  }
};
// Create Storage Buffer in Global
SensorBuffer buffer;



// =========================
// WiFi + MQTT SETTINGS
// =========================
const char* ssid = "********";
const char* password = "********";

const char* mqtt_server = "192.168.0.254";

WiFiClient espClient;
PubSubClient client(espClient);

// =========================
// NTP SETTINGS
// =========================
const char* ntpServer = "pool.ntp.org";

// Malaysia GMT+8
const long gmtOffset_sec = 8 * 3600;
const int daylightOffset_sec = 0;

// Prevent duplicate publish
int lastMinute = -1;

// =========================
// SENSOR
// =========================
Adafruit_INA219 ina219;

#define DHTPIN 4
#define DHTTYPE DHT11
DHT dht(DHTPIN, DHTTYPE);

// LDR
#define LDR1 34  
#define LDR2 35
#define LDR3 32
#define LDR4 33



// =========================
// WIFI
// =========================
void setup_wifi() {
  delay(10);
  Serial.println("Connecting WiFi...");

  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nWiFi connected");
}

void reconnectWiFi() {
  static unsigned long lastAttempt = 0;
  static unsigned long lastErrorMsg = 0;

  // retry every 5 seconds
  if (millis() - lastAttempt < 5000) {
    return;
  }

  lastAttempt = millis();

  Serial.println("WiFi disconnected. Reconnecting...");

  WiFi.disconnect(true);
  WiFi.begin(ssid, password);

  // If still not connected after attempt, log error periodically
  if (WiFi.status() != WL_CONNECTED) {
    Serial.print("ERROR: WiFi reconnect failed. status = ");
    Serial.println(WiFi.status());
  }
}

// =========================
// MQTT RECONNECT
// =========================
void reconnect() {
  static unsigned long lastAttempt = -20000;
  // retry every 30 seconds (non-blocking)
  if (millis() - lastAttempt < 30000) {
    return;
  }

  lastAttempt = millis();

  Serial.print("Connecting MQTT...");

  String clientId = "ESP32_Solar_" + String(LOCATION);
  String ackTopic = "solar/" + String(LOCATION) + "/ack";
  if (client.connect(clientId.c_str())) {
    Serial.println("connected");

    client.subscribe(ackTopic.c_str());
    Serial.print("Subscribed: ");
    Serial.println(ackTopic);

  } else {
    Serial.print("failed rc=");
    Serial.print(client.state());

    // your simple human-readable message
    Serial.print(" retry in 30s...");
    Serial.println();
  }
}

// =========================
// MQTT CALLBACK
// =========================
void mqttCallback(char* topic, byte* payload, unsigned int length)
{
  // safety copy (important, avoid memory overwrite issues)
  char msg[128];
  if (length >= sizeof(msg)) length = sizeof(msg) - 1;

  memcpy(msg, payload, length);
  msg[length] = '\0';

  // =========================
  // EXPECT FORMAT: {"ts":1234567890}
  // =========================
  if (strstr(topic, "/ack") != nullptr) {

    long ack_ts = atol(msg);

    if (ack_ts > 0) {

      bool ok = buffer.removeByTs((time_t)ack_ts);

      if (ok) {
        Serial.print("ACK matched & removed ts = ");
        Serial.println((long)ack_ts);
      } else {
        Serial.print("ACK ts not found in buffer: ");
        Serial.println((long)ack_ts);
      }

    } else {
      Serial.println("Invalid ACK format");
    }
  }
}

// =========================
// GET UNIX TIMESTAMP
// =========================
time_t getTimestamp() {

  time_t now;
  time(&now);

  return now;
}

SensorData readSensors()
{
  SensorData data;

  // INA219
  data.voltage = ina219.getBusVoltage_V();
  data.current = ina219.getCurrent_mA();
  data.power   = ina219.getPower_mW();

  // DHT11
  data.temp = dht.readTemperature();
  data.hum  = dht.readHumidity();

  // LDRs
  data.ldr1 = analogRead(LDR1);
  data.ldr2 = analogRead(LDR2);
  data.ldr3 = analogRead(LDR3);
  data.ldr4 = analogRead(LDR4);

  // Timestamp
  data.ts = getTimestamp();

  return data;
}

// =========================
// PUBLISH DATA TO MQTT
// =========================
bool publishData(const SensorData &d)
{
  char payload[256];

  snprintf(payload, sizeof(payload),
    "{\"ts\":%ld,\"voltage\":%.2f,\"current\":\"%.2f\",\"power\":%.2f,"
    "\"temp\":%.2f,\"hum\":%.2f,\"ldr1\":%d,\"ldr2\":%d,\"ldr3\":%d,\"ldr4\":%d}",
    (long)d.ts,
    d.voltage,
    d.current,
    d.power,
    d.temp,
    d.hum,
    d.ldr1,
    d.ldr2,  
    d.ldr3,
    d.ldr4
  );

  char topic[64];
  snprintf(topic, sizeof(topic), "solar/%s/data", LOCATION);

  bool ok = client.publish(topic, payload);

  Serial.println(payload);

  return ok;
}



// =========================
// SETUP
// =========================
void setup() {
  Serial.begin(115200);

  Wire.begin();

  if (!ina219.begin()) {
    Serial.println("INA219 not found!");
  }

  dht.begin();

  setup_wifi();
  client.setServer(mqtt_server, 1883);
  client.setCallback(mqttCallback);

  // NTP Time Sync
  configTime(gmtOffset_sec,
             daylightOffset_sec,
             ntpServer);

  Serial.println("Waiting for NTP sync...");

  struct tm timeinfo;

  while (!getLocalTime(&timeinfo)) {

    Serial.print(".");
    delay(500);
  }

  Serial.println("\nTime synced");

  Serial.println("System Ready");
}

// =========================
// LOOP
// =========================
void loop() {

  if (WiFi.status() != WL_CONNECTED) {
    reconnectWiFi();
  }

  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  // =========================
  // GET CURRENT TIME
  // =========================
  struct tm timeinfo;

  // =========================
  // DATA COLLECTION
  // =========================
  if (getLocalTime(&timeinfo)) {

    int currentMinute = timeinfo.tm_min;

    if ((currentMinute % readInterval == 0) &&
        (currentMinute != lastMinute)) {

      lastMinute = currentMinute;

      SensorData data = readSensors();

      if (!buffer.add(data)) {
        Serial.println("Warning: Buffer full");
      }
    }
  }


  // =========================
  // PUBLISHING TO MQTT
  // =========================
  static unsigned long lastSend = 0;
  if (client.connected() && !buffer.isEmpty()) {
    if (millis() - lastSend >= publishInterval) {
      
      lastSend = millis();

      SensorData data;

      if (buffer.peek(0, data)) {
        publishData(data);
      }
      
    } 

  }

}