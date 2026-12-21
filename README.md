# WGD IoT – Wearable Gesture Recognition System

A real-time IoT system that converts raw IMU sensor data into actionable gestures using a lightweight machine learning pipeline.

> Achieves ~90–95% real-world accuracy with <100ms latency on wearable hardware.

---

## 🚀 Key Highlights

* Real-time gesture recognition over UDP (100+ Hz)
* Robust feature engineering with directional motion modeling
* Lightweight ML (LDA / Random Forest) for fast inference
* Multi-stage decision logic to reduce false positives
* Designed for wearable constraints (low latency, low compute)

---

## 🧠 How It Works

```
Sensor Data → Calibration → Feature Extraction → ML Prediction → Decision Logic → Action
```
🌐 Open Live Demo[Google](https://wearable-gesture-device.netlify.app/) 

### Pipeline Overview

1. **Sensor Input**
   Accelerometer, gyroscope, and magnetometer data streamed via UDP.

2. **Baseline Calibration**
   Removes sensor bias and drift for consistency.

3. **Feature Extraction**
   Converts raw motion into ~35 engineered features (including directional displacement).

4. **ML Prediction**
   Classifies gesture using trained models (LDA / Random Forest / MLP).

5. **Decision Layer**
   Applies filtering and consensus logic to ensure stable output.

6. **Action Output**
   Maps gestures to real-time system actions.

---

## ⚡ What Makes This System Robust

Gesture recognition on wearables is inherently noisy and inconsistent.

This system solves it through:

* **Directional Feature Engineering**
  Explicit displacement features (disp_x, disp_y) capture motion intent.

* **Adaptive Calibration**
  Removes baseline sensor drift dynamically.

* **Decision Layer Filtering**
  Prevents false positives and stabilizes predictions.

* **Consensus-Based Prediction**
  Combines multiple models for reliability.

---

## 🧪 Example Output

```
[PREDICTION] RIGHT_SWIPE | confidence: high
[PREDICTION] UP_SWIPE    | confidence: medium
[PREDICTION] no_gesture  | reason: motion too weak
```

---

## 🎯 Supported Gestures

* Right Swipe
* Left Swipe
* Up Swipe
* Down Swipe
* Zigzag (multi-directional)

---

## 🧩 Project Structure

```
V1.1 architecture/
├── main.py                  # Entry point
├── router.py                # UDP data receiver
├── baseline.py              # Calibration module
├── feature_extractor.py     # Feature engineering
├── predictor.py             # ML inference
├── decision_layer.py        # Prediction filtering
├── continuous_controller.py # System orchestration
```

---

## ⚙️ Quick Start

```bash
cd "V1.1 architecture"
python main.py
```

Optional:

```bash
python main.py --port 5005
```

---

## 🧠 Technical Highlights

* ~35 engineered features per gesture
* Real-time processing at ~100 Hz
* Majority-vote and confidence-based decision logic
* Baseline normalization for sensor stability

---

## 📊 Performance

* **Accuracy:** ~90–95% (real-world usage)
* **Latency:** <100ms end-to-end
* **Sampling Rate:** 100+ Hz

---

## 🛠️ Development

### Data Collection

```bash
python smart_data_collector.py --gesture right_swipe --samples 50
```

### Model Training

```bash
python train_model.py
```

### Evaluation

```bash
python evaluate_models.py
```

---

## ⚠️ Known Limitations

* Requires consistent device orientation
* Diagonal gestures may be ambiguous
* Performance depends on gesture consistency

---

## 🔮 Future Improvements

* Orientation-invariant gesture recognition
* TinyML deployment (on-device inference)
* Advanced gesture types (circular, 3D patterns)
* Real-time adaptive learning

---

## 🏁 Summary

WGD IoT demonstrates how **careful feature engineering + lightweight ML + decision logic** can outperform complex models in real-world wearable systems.

---

**Status:** Active Development
**Version:** 1.1
