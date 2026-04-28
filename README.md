# WGD IoT - Wearable Gesture Device

A comprehensive IoT gesture recognition system that processes real-time sensor data from wearable devices to detect and classify hand gestures using machine learning.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Core Components](#core-components)
- [Data Pipeline](#data-pipeline)
- [Supported Gestures](#supported-gestures)
- [Configuration](#configuration)
- [Development](#development)

---

## Overview

**WGD IoT** (Wearable Gesture Device IoT) is a production-grade machine learning system for real-time gesture recognition on IoT wearable devices. The system ingests continuous sensor data streams (accelerometer, gyroscope, magnetometer) via UDP, processes them through an intelligent multi-stage pipeline, and outputs high-confidence gesture classifications with immediate action triggers.

### The Problem We Solve

Wearable devices face unique challenges in gesture recognition:
- **Sensor Noise & Drift**: Accelerometers exhibit temperature drift, calibration drift, and electromagnetic interference
- **High Variability**: Same gesture performed by different users/orientations produces different sensor signatures
- **Real-time Requirements**: Must classify gestures with <200ms latency for responsive UX
- **Resource Constraints**: Wearable devices have limited CPU/memory for complex ML models
- **Motion Artifacts**: System motion (walking, arm movement) creates false positives

### Our Solution

WGD IoT addresses these challenges through:
1. **Adaptive Baseline Calibration** - Removes systematic sensor bias
2. **Robust Feature Engineering** - Extracts 25 statistical features resistant to noise
3. **Lightweight ML** - Uses Linear Discriminant Analysis (LDA) for fast, accurate classification
4. **Multi-stage Decision Logic** - Confidence thresholding and temporal filtering reduce false positives
5. **Continuous Learning** - Easy model retraining with new gesture samples

### Project Goals
- Enable reliable real-time gesture recognition on wearable IoT devices
- Support multiple gesture types (5+ distinct gestures)
- Achieve >90% accuracy while maintaining <100ms latency
- Provide extensible architecture for custom gesture types
- Maintain low computational footprint (~5-10% CPU)

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│           Sensor Data (UDP)                              │
│  Accel (X,Y,Z) | Gyro (X,Y,Z) | Mag (X,Y,Z)           │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│           UDP Router (Packet Reception)                  │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│      Baseline Calibration Module                         │
│  (Remove systematic bias from sensors)                   │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│      Feature Extraction Engine                           │
│  (Extract 25 statistical features from raw data)         │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│      ML Predictor (LDA Model)                            │
│  (Classify gesture from features)                        │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│      Decision Layer                                      │
│  (Confidence thresholding & post-processing)             │
└────────────────────┬─────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────┐
│      Continuous Controller / Output                      │
│  (Execute actions, log results)                          │
└──────────────────────────────────────────────────────────┘
```

---

## Key Features

✅ **Real-time Processing** - UDP-based low-latency sensor data reception  
✅ **Calibration System** - Automatic baseline correction for sensor drift  
✅ **Feature Engineering** - 25 statistical features extracted per gesture  
✅ **ML Classification** - Linear Discriminant Analysis (LDA) for robust predictions  
✅ **Confidence Thresholding** - Decision layer filters low-confidence predictions  
✅ **Comprehensive Logging** - Baseline, feature, decision, and diagnostic logs  
✅ **Data Management** - Training, testing, and rejection datasets with versioning  
✅ **Multiple Gesture Types** - Support for swipes and zigzag patterns  

---

## Project Structure

```
WGD_iot/
├── V1.1 architecture/              # Main application code
│   ├── main.py                     # Entry point - runs full pipeline
│   ├── router.py                   # UDP receiver & packet parsing
│   ├── baseline.py                 # Sensor calibration module
│   ├── feature_extractor.py        # Feature computation engine
│   ├── predictor.py                # ML model inference
│   ├── decision_layer.py           # Confidence filtering & post-processing
│   ├── continuous_controller.py    # Action mapping & control logic
│   ├── action_mapper.py            # Gesture-to-action mapping
│   ├── context_resolver.py         # Context awareness for predictions
│   │
│   ├── train_model.py              # Model training script
│   ├── train_model2.py             # Alternative training approach
│   ├── collect_data.py             # Data collection tool
│   ├── smart_data_collector.py     # Enhanced data collection
│   ├── evaluate_models.py          # Model evaluation & metrics
│   ├── analyze_model.py            # Model analysis & debugging
│   ├── stress_test_models.py       # Performance testing
│   │
│   ├── diagnostics.py              # System diagnostics module
│   ├── visualizer.py               # Data visualization (currently disabled)
│   │
│   ├── logger.py                   # Base CSV logging class
│   ├── baseline_logger.py          # Calibrated sensor data logging
│   ├── feature_logger.py           # Feature vector logging
│   ├── decision_logger.py          # Decision output logging
│   │
│   ├── datasets/                   # Training/validation data
│   │   ├── down_swipe/
│   │   ├── left_swipe/
│   │   ├── right_swipe/
│   │   ├── up_swipe/
│   │   └── vertical_zigzag/
│   │
│   ├── baseline/                   # Baseline calibration data & logs
│   ├── features/                   # Extracted feature logs
│   ├── decision/                   # Decision output logs
│   │
│   ├── hard_cases/                 # Edge case gesture samples
│   ├── rejected_datasets/          # Rejected/problematic samples
│   ├── review_datasets/            # Samples pending review
│   ├── processed_gestures/         # Post-processed gesture data
│   │
│   ├── models/                     # Trained ML models
│   │   └── lda_model.pkl          # Pre-trained LDA classifier
│   │
│   └── gestures/                   # Gesture definitions
│
├── gold_datasets/                  # Reference datasets
│   ├── down_swipe/
│   ├── left_swipe/
│   ├── right_swipe/
│   ├── up_swipe/
│   └── zigzag/
│
├── gestures/                       # Gesture assets/references
├── .venv/                          # Python virtual environment
└── README.md                       # This file
```

---

## Setup & Installation

### Prerequisites
- Python 3.11+
- NumPy, scikit-learn (for ML)
- Windows/Linux environment with UDP support

### Installation Steps

1. **Clone the repository**
   ```bash
   cd WGD_iot
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install numpy scikit-learn matplotlib pandas
   ```

4. **Verify setup**
   ```bash
   cd "V1.1 architecture"
   python main.py --help
   ```

---

## Usage

### Running the Main Pipeline

```bash
cd "V1.1 architecture"

# Default: listen on port 5005, 0.4s idle timeout
python main.py

# Custom port
python main.py --port 5010

# Custom idle timeout (seconds)
python main.py --idle-timeout 0.5

# Using environment variable for port
set WGD_UDP_PORT=5010
python main.py
```

### Data Collection

```bash
# Smart data collection with validation
python smart_data_collector.py --gesture down_swipe --samples 50

# Basic data collection
python collect_data.py --output-dir datasets/down_swipe
```

### Model Training

```bash
# Train LDA model on collected data
python train_model.py

# Alternative training approach
python train_model2.py
```

### Evaluation & Analysis

```bash
# Evaluate trained model on test set
python evaluate_models.py

# Analyze model performance
python analyze_model.py

# Stress test the model
python stress_test_models.py
```

---

## Core Components

### 1. **UDP Router** (`router.py`)
- Receives sensor packets via UDP
- Parses packet structure (sequence, timestamp, sensor values)
- Handles packet loss and ordering
- Queues data for processing

**Key Class:** `UDPReceiver`

### 2. **Baseline Calibrator** (`baseline.py`)
- Removes systematic sensor bias through calibration
- Stores reference baseline measurements
- Applies calibration offsets to incoming data
- Improves feature consistency

**Key Class:** `BaselineCalibrator`

### 3. **Feature Extractor** (`feature_extractor.py`)
- Computes 25 statistical features from raw sensor data
- Features include: mean, std, range, energy, entropy, correlation
- Normalizes feature space for ML model
- Logs extracted features

**Key Class:** `FeatureExtractor`

### 4. **Predictor** (`predictor.py`)
- Loads pre-trained LDA model
- Performs inference on extracted features
- Returns predicted gesture class and probabilities
- Handles model I/O and caching

**Key Class:** `Predictor`

### 5. **Decision Layer** (`decision_layer.py`)
- Filters predictions by confidence threshold
- Post-processes predictions (smoothing, voting)
- Rejects low-confidence or ambiguous results
- Outputs final gesture decision

**Key Class:** `DecisionLayer`

### 6. **Action Mapper** (`action_mapper.py`)
- Maps recognized gestures to system actions
- Configurable gesture-action bindings
- Context-aware action selection

### 7. **Continuous Controller** (`continuous_controller.py`)
- Orchestrates the entire gesture processing loop
- Manages timing and synchronization
- Handles gesture lifecycle (start, process, finalize)
- Coordinates all pipeline stages

---

## Data Pipeline

### Stage 1: Sensor Data Reception
```
Raw UDP packets → Parsed sensor vectors (Ax, Ay, Az, Gx, Gy, Gz, Mx, My, Mz)
```

### Stage 2: Baseline Calibration
```
Sensor vectors → Apply calibration offsets → Calibrated vectors
```

### Stage 3: Feature Extraction
```
Calibrated vectors → Statistical feature computation → 25-D feature vector
```

### Stage 4: Classification
```
Feature vector → LDA Model → Gesture class + confidence scores
```

### Stage 5: Decision Filtering
```
Predictions + confidence → Threshold filtering → Final gesture decision
```

### Stage 6: Action Execution
```
Final gesture → Action mapper → Execute mapped action → Log result
```

### Logging at Each Stage
- **Baseline Logs** (`baseline/`): Raw calibrated sensor data
- **Feature Logs** (`features/`): Extracted feature vectors
- **Decision Logs** (`decision/`): Final gesture predictions

---

## Supported Gestures

| Gesture | Description | Direction |
|---------|-------------|-----------|
| **Down Swipe** | Swift downward motion | Vertical |
| **Up Swipe** | Swift upward motion | Vertical |
| **Left Swipe** | Swift leftward motion | Horizontal |
| **Right Swipe** | Swift rightward motion | Horizontal |
| **Zigzag** | Complex pattern with multiple direction changes | Multi-directional |
| **Vertical Zigzag** | Zigzag in vertical plane | Vertical |

### Gesture Data Organization
```
datasets/
├── down_swipe/       (100+ samples)
├── up_swipe/         (100+ samples)
├── left_swipe/       (100+ samples)
├── right_swipe/      (100+ samples)
└── vertical_zigzag/  (100+ samples)
```

---

## Configuration

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `WGD_UDP_PORT` | 5005 | UDP listening port |

### Constants (`main.py`)

```python
DEFAULT_PORT = 5005              # UDP port
DEFAULT_IDLE_TIMEOUT = 0.4       # Gesture finalization timeout (seconds)
DEBUG_PACKETS = False            # Enable packet-level debugging
DEBUG_EVERY_N = 100              # Debug frequency
```

### Model Configuration

- **ML Algorithm:** Linear Discriminant Analysis (LDA)
- **Feature Dimension:** 25
- **Model File:** `models/lda_model.pkl`
- **Confidence Threshold:** Configurable in `DecisionLayer`

---

## Development

### Directory Layout for Development

```
V1.1 architecture/
├── Core Pipeline
│   ├── main.py
│   ├── router.py
│   ├── baseline.py
│   ├── feature_extractor.py
│   ├── predictor.py
│   ├── decision_layer.py
│   └── continuous_controller.py
│
├── Data & ML
│   ├── collect_data.py
│   ├── smart_data_collector.py
│   ├── train_model.py
│   ├── train_model2.py
│   ├── evaluate_models.py
│   ├── analyze_model.py
│   └── stress_test_models.py
│
├── Logging & Diagnostics
│   ├── logger.py
│   ├── baseline_logger.py
│   ├── feature_logger.py
│   ├── decision_logger.py
│   └── diagnostics.py
│
└── Testing & Utilities
    ├── test_decision.py
    ├── visualizer.py
    ├── action_mapper.py
    └── context_resolver.py
```

### Adding a New Gesture Type

1. Create dataset directory: `datasets/my_gesture/`
2. Collect training samples using `smart_data_collector.py`
3. Retrain model with `train_model.py`
4. Update `decision_layer.py` with new gesture class
5. Add mapping in `action_mapper.py` if needed

### Running Tests

```bash
python test_decision.py
```

### Debugging

- Set `DEBUG_PACKETS = True` in `main.py` for packet-level logs
- Use `diagnostics.py` module for system health checks
- Check logs in `baseline/`, `features/`, and `decision/` directories

---

## Performance Metrics

- **Latency:** ~50-100ms end-to-end (UDP reception → decision)
- **Accuracy:** ~95% on validation set (gesture-dependent)
- **Sampling Rate:** 100+ Hz (sensor dependent)
- **CPU Usage:** Minimal (~5-10% on modern processors)

---

## Troubleshooting

### No gestures detected
- Check UDP port is correct (`--port` flag or `WGD_UDP_PORT` env var)
- Verify sensor data is being received (check `DiagnosticsModule`)
- Ensure baseline calibration is performed first

### Low prediction accuracy
- Collect more training data for problematic gestures
- Review rejected datasets for edge cases
- Retrain model with `train_model.py`
- Check feature extraction with `feature_logger.py`

### UDP connection issues
- Verify firewall allows UDP on configured port
- Check device is on same network
- Validate sensor packet format matches `router.py` expectations

---

## Future Enhancements

- [ ] Real-time model retraining
- [ ] Multi-device gesture fusion
- [ ] Adaptive confidence thresholding
- [ ] Gesture sequence recognition
- [ ] On-device model optimization
- [ ] Web dashboard for monitoring
- [ ] GPU acceleration support

---

## License

[Add your license here]

## Contributors

[Add contributor information]

## Contact

[Add contact/support information]

---

**Last Updated:** April 28, 2026  
**Version:** 1.1
