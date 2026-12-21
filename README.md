# 🚨 Victim Locator 360 (VL360)

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Flask + Socket.IO](https://img.shields.io/badge/Backend-Flask%20%2B%20Socket.IO-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![YOLOv5](https://img.shields.io/badge/Vision-YOLOv5%20%2B%20OpenCV-00FFFF?style=flat&logo=opencv&logoColor=black)](https://github.com/ultralytics/yolov5)
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?style=flat&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Release](https://img.shields.io/badge/Branch-v1.0-brightgreen?style=flat)](https://github.com/SajivJess/Victim-Locator-360)

An AI-powered **Search & Rescue (CSSR) Command Center** combining real-time **YOLOv5** RTSP video object detection, simulated thermal imaging, **Ground Penetrating Radar (GPR)** waveform visualization, ESP32 rover teleoperation, and GPS mission mapping.

---

## 📑 Table of Contents

- [Project Description](#-project-description)
- [Innovation & Key Highlights](#-innovation--key-highlights)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Environment Variables](#-environment-variables)
- [Key Endpoints & Socket Events](#-key-endpoints--socket-events)

---

## 🆘 Project Description

During Collapsed Structure Search and Rescue (CSSR) operations, disaster response teams must remotely inspect hazardous rubble while simultaneously monitoring live camera feeds, rover telemetry, subsurface radar returns, and operator handoffs.

**Victim Locator 360 (VL360)** provides a unified Flask + Socket.IO web command portal (`app.py`) with:
- Real-time **RTSP camera streaming** with **YOLOv5n** bounding-box inference and toggleable **JET colormap thermal filtering**.
- Low-latency **WebSocket teleoperation** (`control_power`, `control_direction`, `control_mode`, `camera_mode`, `thermal`) synchronized with an ESP32 rover polling endpoint (`/esp32`).
- Multi-operator **controller arbitration & handoff** (`/request_control`, `/update_request`, `/view_requests`), SQLite telemetry logging (`car_state`, `sensor_data`), and **Matplotlib** analytics dashboards (`/visualize`).
- **GPR Radargram classification/inspection** (`/check`, `static/ml_folder/yes|no`) and live GPS coordinate tracking (`/map`, `/update_location`, `/get_location`).

---

## 💡 Innovation & Key Highlights

- **Real-Time Multi-Modal Rescue Telemetry**: Fuses live RTSP video + YOLOv5 visual detection with millimeter-wave / sensor ingestion (`sensor_data_post.py` → `/data`) and GPS tracking in a single command interface.
- **Toggleable Thermal Overlay on Live RTSP Streams**: Applies OpenCV `COLORMAP_JET` thermal rendering dynamically over live RTSP frames via Socket.IO `thermal` state events while skipping every 3rd frame to maintain low-latency MJPEG streaming.
- **Role-Based Rover Handoff Arbitration**: Tracks an `active_controller` and passive `viewers` set, allowing field operators to submit control requests stored in SQLite and broadcast in real time via Socket.IO.
- **Automated Telemetry Analytics (`Matplotlib` + IST Timestamps)**: Generates base64-encoded bar charts and timeline line plots (`car_state` frequencies and state transitions over Asia/Kolkata IST timestamps) pushed live to connected clients on `update_graphs`.

---

## ✨ Features

- **Live Video & Detection (`/video_feed`, `rtsp_cam.py`)**: MJPEG streaming over OpenCV `CAP_FFMPEG` with YOLOv5 object detection (`yolov5n.pt` / `yolov5s.pt` + `coco.names`) and standalone RTSP relay (`rtsp_cam.py`).
- **Rover / Drone Teleoperation (`start_session.html`)**: Bidirectional Socket.IO controls for power (`off`/`on`), mode (`drive`/`reverse`), and steering (`neutral`, `accelerate`, `brake`, `left`, `right`, `diagonal`) exposed via `/esp32`.
- **Sensor Ingestion (`sensor_data_post.py`, `/data`)**: HTTP JSON endpoint recording sensor readings into SQLite and broadcasting `sensor_reading` events over WebSockets.
- **GPR Waveform Checker (`/check`, `/mapping`)**: Interactive GPR radargram inspection across labeled `yes` (human) and `no` (non-human) waveform samples.
- **GPS Map Tracking (`/map`, `/update_location`, `/get_location`)**: Live latitude/longitude updates and mission map template.
- **Authentication & Admin Database Manager (`/register`, `/login`, `/admin_login`, `/manage_database`)**: Operator accounts, control request queue, and SQLite CRUD admin portal.

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web & Real-Time Server** | Python, Flask, Flask-SocketIO, Flask-CORS, Eventlet | HTTP routes, Jinja2 UI & WebSocket command relay |
| **Computer Vision & AI** | PyTorch, YOLOv5 (`yolov5n.pt` / `yolov5s.pt`), OpenCV | Live RTSP frame decoding, object detection & thermal colormap |
| **Analytics & Timezones** | NumPy, Matplotlib, `pytz` | Telemetry frequency/time-series plots in IST (`Asia/Kolkata`) |
| **Database** | SQLite (`database.db`) | Users, `car_state`, `control_requests`, `sensor_data` persistence |
| **Edge & Hardware Scripts** | `rtsp_cam.py`, `sensor_data_post.py`, ESP32 polling (`/esp32`) | Standalone IP webcam stream relay & sensor POST simulator |

---

## 📂 Project Structure

```text
VictimLocator-360/
├── app.py                      # Main Flask + Socket.IO server, YOLOv5 pipeline & SQLite backend
├── rtsp_cam.py                 # Standalone RTSP-to-MJPEG video streaming server
├── sensor_data_post.py         # Simulated MM-wave sensor HTTP POST client
├── requirements.txt            # Python package dependencies
├── coco.names                  # COCO class labels
├── yolov5n.pt / yolov5s.pt     # Pretrained YOLOv5 weights
├── database.db                 # SQLite database
├── .env.example                # Environment variable template
├── .gitignore
├── templates/                  # Jinja2 HTML pages (index, start_session, login, register,
│                               # admin_login, manage_database, map, mapping, check,
│                               # visualize, view_requests, drone_controls, about, privacy_policy)
└── static/
    ├── style.css
    └── ml_folder/
        ├── yes/                # Human GPR radargram waveform samples
        └── no/                 # Non-human GPR radargram waveform samples
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.8+**
- An RTSP camera stream URL (optional for live video feed; configure `RTSP_URL` in `app.py` / `rtsp_cam.py`)

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/SajivJess/Victim-Locator-360.git
cd Victim-Locator-360
git checkout v1.0

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment & Run

```bash
cp .env.example .env
# Edit .env with your Flask secret key and admin credentials

python app.py
```

Open `http://localhost:5000` in your browser.

To run the standalone RTSP relay or simulated sensor publisher in separate terminals:

```bash
python rtsp_cam.py
python sensor_data_post.py
```

---

## 🔐 Environment Variables

| Variable | Description |
| :--- | :--- |
| `FLASK_SECRET_KEY` | Secret key used by Flask to sign session cookies |
| `ADMIN_USERNAME` | Administrator username for `/admin_login` |
| `ADMIN_PASSWORD` | Administrator password for `/admin_login` |

---

## 📡 Key Endpoints & Socket Events

| Type | Route / Event | Description |
| :--- | :--- | :--- |
| `GET` | `/`, `/start_session` | Main dashboard & rover teleoperation interface |
| `GET` | `/video_feed` | YOLOv5 + optional thermal MJPEG stream |
| `GET` | `/esp32` | Returns JSON `power`, `mode`, and `controller` states for ESP32 |
| `POST` | `/data` | Ingests JSON sensor payloads and broadcasts `sensor_reading` |
| `GET/POST` | `/map`, `/update_location`, `/get_location` | Live GPS telemetry tracking |
| `GET` | `/visualize`, `/check`, `/mapping` | Telemetry charts & GPR radargram inspection |
| `WS` | `control_power`, `control_direction`, `control_mode`, `thermal`, `check` | Real-time Socket.IO control and inspection events |
