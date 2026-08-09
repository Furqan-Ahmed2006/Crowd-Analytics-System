# 🎥 Enterprise Real-Time Crowd Analytics & Footfall Intelligence Engine

![demo.gif](./demo.gif)

An enterprise-grade Computer Vision and Spatial Intelligence pipeline powered by **YOLOv8** and **ByteTrack**. This system provides real-time crowd monitoring, persistent unique visitor tracking, dynamic heatmaps, zone-level footfall analytics, and automated overcrowd alerts.

---

## 📸 Project Demonstration

The animation above (`demo.gif`) showcases the system in action: tracking unique individuals across multiple dynamic spatial zones, updating real-time heatmaps, and maintaining live event logs.

---

## 🌟 Key Features

* **🎯 Small & Distant Object Detection:** Optimized high-resolution inference ($1280 \times 720$) with a low confidence threshold (`conf=0.05`), ensuring tiny/faraway individuals in dense crowds are detected and assigned an ID.
* **🔢 Persistent Unique Visitor Counting:** Set-based track re-identification (`global_unique_ids = set()`) prevents duplicate counts during temporary occlusions or exits, guaranteeing a constantly increasing unique footfall metric.
* **📊 Spatial Zone Intelligence:** Splits camera streams into custom monitoring regions (**Zone A, Zone B, Zone C**) to record individual zone footfall, monitor growth rates (+N / 10s), and flag overcrowded spots.
* **🔥 Accumulated Thermal Heatmaps:** Implements a dynamic decay-based ($\delta = 0.990$) accumulation matrix that highlights spatial high-traffic hotspots and choke points in real time.
* **🚨 Automated Event Auditing:** Real-time event logger captures threshold violations (`ZONE_OVERCROWD_LIMIT = 20`) with clean timestamped alerts and visual HUD notifications.
* **⚡ Production HUD Overlay:** High-contrast, translucent SaaS HUD rendered using OpenCV alpha blending ($75\%$ opacity) while preserving smooth frame processing.

---

## 📊 HUD Metrics & Dashboard Overview

| Metric | Location | Description |
| :--- | :--- | :--- |
| **Total Unique Visitors** | Top-Left Panel | Cumulative count of all unique persistent Track IDs recorded across the entire session. |
| **Live In-Frame Occupancy**| Top-Left Panel | Active headcount visible in the immediate video frame (fluctuates dynamically). |
| **Density Status** | Top-Left Panel | Real-time density level classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`). |
| **Zone Intelligence** | Top-Right Panel | Identifies *Most Crowded Zone*, *Fastest Growing Zone (+N / 10s)*, and *Safest Zone*. |
| **System Event Log** | Top-Center Panel | Audit stream capturing zone overcrowd breaches with timestamped `[ALERT]` tags. |
| **Zone Footfall Panels** | Bottom Panel | Unique cumulative footfall dedicated to Zone A, Zone B, and Zone C. |

---

## 🛠️ Tech Stack

* **Core AI/CV:** Ultralytics YOLOv8s, OpenCV
* **Tracking Algorithm:** ByteTrack (Multi-Object Tracking)
* **Data Processing:** Python 3.10+, NumPy, Collections (`deque`, `defaultdict`)

---

## 🚀 Getting Started

### Prerequisites

* Python 3.8 or higher
* Recommended: CUDA-enabled GPU for optimal real-time inference speed

