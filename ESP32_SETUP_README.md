# ESP32 Gesture Sensor - Setup Instructions

This ESP32 code works with the V1.1 architecture Python system to collect IMU gesture data and send it over UDP.

## Hardware Requirements

- ESP32 development board (ESP32-WROOM-32 recommended)
- IMU sensor: **MPU9250** (preferred) or **MPU6050** (alternative)
- Push button (optional, for manual gesture triggering)
- Connecting wires

## Wiring

### MPU9250 to ESP32 (Recommended):
- VCC → 3.3V
- GND → GND
- SDA → GPIO 21
- SCL → GPIO 22
- AD0 → GND (I2C address 0x68)

### MPU6050 to ESP32 (Alternative):
- VCC → 3.3V
- GND → GND
- SDA → GPIO 21
- SCL → GPIO 22
- AD0 → GND (I2C address 0x68)

### Button (optional):
- One pin → GPIO 4
- Other pin → GND

## Software Setup

### 1. Install Arduino IDE
Download from https://www.arduino.cc/en/software

### 2. Install ESP32 Board Support
- Open Arduino IDE
- Go to File → Preferences
- Add this URL to "Additional Boards Manager URLs":
  ```
  https://dl.espressif.com/dl/package_esp32_index.json
  ```
- Go to Tools → Board → Boards Manager
- Search for "esp32" and install "esp32 by Espressif Systems"

### 3. Install Required Libraries
Install these libraries via Sketch → Include Library → Manage Libraries:

**For MPU9250 version:**
- `MPU9250` by hideakitai

**For MPU6050 version:**
- `MPU6050` by Electronic Cats

**Common libraries (built-in with ESP32):**
- `WiFi`
- `WiFiUdp`
- `Wire`

### 4. Configure the Code
Edit these lines in `esp32_gesture_sensor.ino`:

```cpp
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";
const char* serverIP = "192.168.1.100";  // IP of your computer running Python
```

**Finding your computer's IP address:**
- On Windows: Open Command Prompt and run `ipconfig`
- Look for "IPv4 Address" under your WiFi adapter (usually 192.168.x.x)
- On Linux/Mac: Run `ifconfig` or `ip addr` in terminal

### 5. Choose the Right Version

**Use `esp32_gesture_sensor.ino` if you have MPU9250:**
- Full 9-DOF sensor (accel + gyro + mag)
- Better gesture recognition accuracy
- Real magnetometer data

**Use `esp32_gesture_sensor_mpu6050.ino` if you have MPU6050:**
- 6-DOF sensor (accel + gyro only)
- Simulated magnetometer data
- Still works with V1.1 architecture
- More widely available sensor

### 6. Test the Connection
Before running the full V1.1 system, test UDP communication:

1. Upload the ESP32 code
2. Run the test script:
   ```bash
   python test_udp_connection.py
   ```
3. Trigger a gesture on the ESP32 (move it or press button)
4. You should see START, DATA packets, and END in the terminal

### 6. Upload to ESP32
- Select your ESP32 board: Tools → Board → ESP32 Dev Module
- Select the correct COM port: Tools → Port
- Click Upload button

## Usage

1. Power on the ESP32
2. It will connect to WiFi and start monitoring sensors
3. Gestures can be triggered by:
   - Motion exceeding acceleration threshold (2.0 m/s²)
   - Pressing the button (if connected)

4. Run the Python V1.1 architecture on your computer:
   ```bash
   cd "V1.1 architecture"
   python main.py --port 5005
   ```

## Features

- **Reliable UDP transmission** with retry logic and exponential backoff
- **WiFi reconnection** handling
- **Sensor calibration** on startup (magnetometer and accel/gyro)
- **Gesture detection** based on acceleration threshold (2.0 m/s²) or button press
- **50Hz sampling rate** during active gestures
- **Automatic gesture timeout** after 2 seconds of inactivity
- **Sequence numbering** for packet ordering
- **Timestamping** for precise timing
- **I2C communication** at 400kHz for fast sensor reading

## Sensor Calibration

The code performs automatic calibration on startup:
1. **Magnetometer calibration**: Wave the sensor in a figure-8 pattern
2. **Accelerometer/Gyroscope calibration**: Keep sensor still on a flat surface

Calibration data is saved to ESP32 flash memory for consistent readings.

## Reliability Features

- **UDP retry logic**: Up to 3 attempts with exponential backoff
- **WiFi monitoring**: Automatic reconnection if connection lost
- **Sensor validation**: Checks for valid readings before transmission
- **Memory management**: Efficient buffer usage to prevent crashes
- **Error handling**: Graceful failure recovery

## Troubleshooting

- **MPU9250 not found**: Check I2C wiring and addresses
- **WiFi connection fails**: Verify SSID/password and signal strength
- **No data received**: Check server IP address and port in Python code
- **Sensor readings erratic**: Ensure proper power supply and calibration

## Power Consumption

The ESP32 enters a low-power mode between gestures. For battery operation, consider:
- Using ESP32 deep sleep between gestures
- Reducing WiFi transmission power
- Optimizing sensor polling frequency