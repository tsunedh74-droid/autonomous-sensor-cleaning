# 🚗 Autonomous Sensor Self-Cleaning System

> AI-driven, real-time lens occlusion detection and targeted micro-valve cleaning for autonomous vehicles.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)](#license)
[![Contact](https://img.shields.io/badge/Purchase%2FLicense-tsunedh74%40gmail.com-green.svg)](mailto:tsunedh74@gmail.com)

---

## Overview

This system provides a 4-layer AI pipeline that autonomously detects, localizes, and clears dirt/debris from AV sensor lenses (cameras, LiDAR) without driver intervention — using targeted micro-valve fluid jets instead of broad-spray systems.

```
┌─────────────────────────────────────────────────────────┐
│  LAYER 1: Intrinsic Perception  │  Anomaly Detection     │
│  LAYER 2: Localization & AI     │  CNN + Coord Transform │
│  LAYER 3: Actuation & Fluidics  │  Micro-Valve Array     │
│  LAYER 4: Verification Loop     │  Delta Comparison      │
└─────────────────────────────────────────────────────────┘
```

## Architecture

### Layer 1 — Intrinsic Perception (Anomaly Detection)
- **Camera Degradation Detection**: Edge-detection monitors static regions across frames despite vehicle ego-motion
- **LiDAR Point Cloud Occlusion**: Watches for zero-return "shadow" zones across rotations
- **Sensor Fusion Cross-Validation**: Distinguishes physical objects from isolated lens occlusions

### Layer 2 — Localization & AI Engine
- **Occlusion Mapping CNN**: Lightweight CNN producing 2D bounding boxes of occlusions
- **Coordinate Transformation**: Back-projects pixel coordinates `(u,v)` → physical 3D nozzle vector via inverse camera intrinsic matrix `K`
- **Fluid Dynamics Calculator**: Computes optimal PSI and pulse duration based on vehicle speed and blockage location

### Layer 3 — Actuation & Fluidics
- **High-Pressure Manifold**: Centralized reservoir with micro-pump (variable PSI)
- **Static Micro-Valve Ring**: Solid-state, no moving parts — surrounds the lens
- **Targeted Firing**: Only valves aligned with `V_nozzle` vector activate

### Layer 4 — Verification & Feedback Loop
- 50ms post-action polling window
- Delta comparison on previously occluded vector
- 3-strike escalation → hard fault → diagnostic alert

## Quick Start

```bash
git clone https://github.com/tsunedh74-droid/autonomous-sensor-cleaning
cd autonomous-sensor-cleaning
pip install -r requirements.txt
python -m src.main --config configs/default.yaml
```

## Project Structure

```
autonomous-sensor-cleaning/
├── src/
│   ├── perception/          # Layer 1: Anomaly detection
│   │   ├── camera_monitor.py
│   │   ├── lidar_monitor.py
│   │   └── fusion_validator.py
│   ├── localization/        # Layer 2: AI + coord transform
│   │   ├── occlusion_cnn.py
│   │   ├── coord_transform.py
│   │   └── fluid_calculator.py
│   ├── actuation/           # Layer 3: Valve control
│   │   ├── valve_controller.py
│   │   ├── pump_manager.py
│   │   └── manifold.py
│   ├── feedback/            # Layer 4: Verification loop
│   │   ├── post_action_poll.py
│   │   └── escalation.py
│   └── utils/
│       ├── config.py
│       └── diagnostics.py
├── tests/
├── configs/
│   └── default.yaml
├── docs/
└── requirements.txt
```

## Requirements

- Python 3.10+
- OpenCV (`cv2`)
- NumPy
- PyTorch (CNN inference)
- ROS2 (optional, for vehicle integration)

## License & Commercial Use

This repository is **source-available for evaluation purposes only.**

To license this system for commercial deployment, OEM integration, or R&D use:

📧 **[tsunedh74@gmail.com](mailto:tsunedh74@gmail.com)**

All commercial deployments require a signed license agreement.

---

*Developed by [@tsunedh74-droid](https://github.com/tsunedh74-droid)*
