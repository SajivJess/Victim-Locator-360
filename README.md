# Victim Locator 360 (VL360)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask + Socket.IO](https://img.shields.io/badge/Flask-Socket.IO-000000?logo=flask&logoColor=white)](https://flask-socketio.readthedocs.io/)
[![YOLOv5 Vision](https://img.shields.io/badge/YOLOv5-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

An open-source, self-hosted **rescue robotics & disaster-response command platform** combining real-time rover/drone teleoperation, YOLOv5 RTSP video inference with optional thermal visualization, millimeter-wave (MM-wave) sensor telemetry, Ground Penetrating Radar (GPR) waveform inspection, dead-reckoning path mapping, and live GPS tracking.

---

## Purpose & What Problem Does It Solve?

During earthquakes, building collapses, landslides, and structural emergencies, first responders face extreme hazards when entering unstable rubble blind. Existing field hardware (rescue rovers, companion cameras, RF/MM-wave presence sensors, and ESP32 actuators) often operate across disconnected scripts, raw terminal feeds, and ad-hoc local endpoints.

**Victim Locator 360 (VL360)** solves this by uniting the entire rescue workflow behind **one browser-accessible Flask + Socket.IO command server**:
- **Single-controller safety model** with multi-viewer observation and queued control-handoff approvals (`/request_control`, `/view_requests`) so multiple team members never send conflicting motor commands simultaneously.
- **Hardware-agnostic ESP32 / HTTP polling** (`/esp32`) that decouples field microcontroller firmware from the operator UI.
- **Live RTSP object detection + toggleable thermal overlay** (`/video_feed`) to help spot survivors or obstacles in low-visibility debris zones.
- **Unified telemetry & GPR inspection** combining MM-wave sensor ingestion (`/data`), 2D rover path mapping + radargram checks (`/mapping`, `/check`), state history charts (`/visualize`), and mobile browser GPS relays (`/map`).

---

## Key Features & Architecture

```text
+-------------------+       Socket.IO / HTTP       +-----------------------------+
| Operator Browser  | <--------------------------> |       Flask + SocketIO      |
| (/start_session)  |                              |           (app.py)          |
+-------------------+                              +--------------+--------------+
                                                                  |
        +--------------------+--------------------+---------------+---------------+
        |                    |                    |                               |
        v                    v                    v                               v
+---------------+   +----------------+   +-----------------+            +------------------+
| YOLOv5 + RTSP |   |  ESP32 Rover   |   | MM-wave Sensor  |            | SQLite Storage   |
|  (/video_feed)|   |  Poll (/esp32) |   |   POST (/data)  |            |  (database.db)   |
+---------------+   +----------------+   +-----------------+            +------------------+
```

- **Rover & Camera Cockpit (`/start_session`)**: Touch/mouse directional controls (`accelerate`, `brake`, `left`, `right`, `diagonal`), drive/reverse gear switch, power toggle, camera mode switcher (`rover` / `drone`), real-time sensor table, embedded map, and thermal filter toggle.
- **YOLOv5 Video Pipeline (`/video_feed`, `rtsp_cam.py`)**: Streams JPEG frames over HTTP MJPEG with bounding-box detection (`yolov5n` by default, configurable via `.env`) and optional OpenCV `COLORMAP_JET` thermal overlay.
- **Control Request Handoff (`/request_control`, `/view_requests`, `/update_request`)**: Ensures one active `controller` at a time while observers (`viewers`) can monitor telemetry and request control transfer.
- **MM-Wave Sensor Publisher & Ingestion (`sensor_data_post.py`, `/data`)**: Accepts JSON telemetry readings (`sensor_name`, `value`, `timestamp`), stores them in SQLite, and pushes live `sensor_reading` events via WebSockets.
- **GPR Radargram & 2D Trail Mapping (`/check`, `/mapping`)**: Displays labeled human (`static/ml_folder/yes`) and non-human (`static/ml_folder/no`) GPR waveform samples alongside a live 2D rover trajectory grid.
- **Telemetry Analytics (`/visualize`)**: Renders bar and time-series charts using Matplotlib (headless `Agg` backend) of historical rover state transitions.
- **Live GPS Beacon (`/map`, `/update_location`, `/get_location`)**: Streams browser Geolocation coordinates from a mobile unit into the command center.
- **Admin Database Console (`/admin_login`, `/manage_database`)**: Protected operator account management and telemetry cleanup portal backed by Werkzeug password hashing.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend & Real-Time** | Python 3.10+, Flask, Flask-SocketIO, Flask-CORS, Eventlet |
| **Computer Vision** | PyTorch, YOLOv5 (`torch.hub`), OpenCV (`opencv-python`) |
| **Visualization & Time** | Matplotlib (`Agg`), NumPy, `pytz` |
| **Storage & Security** | SQLite, `werkzeug.security` (password hashing), `python-dotenv` |
| **Frontend UI** | Jinja2 HTML templates, Tailwind CSS CDN, AOS, Particles.js, Socket.IO Client |

---

## Prerequisites & Step-by-Step Installation

### Prerequisites
- **Python 3.10+** (tested on Python 3.10) and `pip`
- **Git**
- *(Optional)* An IP Webcam / RTSP camera source (for `/video_feed` and `rtsp_cam.py`), plus an internet connection on first `/video_feed` request if you let `torch.hub` download `yolov5n` weights (or provide a local `.pt` file via `YOLO_MODEL_PATH`).

### Step 1: Clone the Repository
```bash
git clone https://github.com/SajivJess/Victim-Locator-360.git
cd Victim-Locator-360
```

### Step 2: Create & Activate a Virtual Environment
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (CMD):
.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```
> **Note:** On first `/video_feed` run without a local `YOLO_MODEL_PATH`, `torch.hub.load('ultralytics/yolov5', ...)` may require YOLOv5 hub helper packages such as `torchvision`, `Pillow`, `PyYAML`, `pandas`, and `tqdm` depending on your Python environment.

### Step 4: Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and set secure values for FLASK_SECRET_KEY, ADMIN_USERNAME, ADMIN_PASSWORD, and RTSP_URL
```
For PowerShell users:
```powershell
Copy-Item .env.example .env
```

### Step 5: Start the Command Server
```bash
python app.py
```
On first launch, `init_db()` automatically creates an empty SQLite database (`DB_PATH`, default `database.db`). Open `http://localhost:5000` in your browser.

---

## Step-by-Step How to Use

### 1. Register & Sign In as the First Operator
1. Open `http://localhost:5000/register` and create your first operator username and password.
2. Go to `http://localhost:5000/login` and sign in.
3. The first signed-in operator automatically becomes the **Active Controller** (displayed on `/`). Subsequent users join in **Viewer** mode until they request control.

### 2. Operate the Rover & Live Video Cockpit
1. From the dashboard (`/`), click **Car Controls** (or visit `/start_session`).
2. Use **Turn On / Turn Off**, **Accelerate / Brake / Left / Right**, and **Gear: D / R** buttons to dispatch WebSocket commands.
3. Click **Thermal Filter** to toggle the OpenCV thermal heatmap on `/video_feed`.
4. Poll `http://localhost:5000/esp32` from an ESP32 rover microcontroller to read `{"power": "off"|"on", "mode": "drive"|"reverse", "controller": "neutral"|...}`.

### 3. Stream RTSP Video (Optional Camera Relay)
1. Set `RTSP_URL` in `.env` (for example from an IP Webcam app on your local network).
2. If you want to test the standalone MJPEG relay separately, run:
   ```bash
   python rtsp_cam.py
   ```
   and view `http://localhost:5001`.
3. Open `/start_session` in `app.py` to watch the YOLOv5-annotated `/video_feed` (returns HTTP `503` cleanly if `RTSP_URL` is unconfigured or offline).

### 4. Simulate or Publish MM-Wave Sensor Data
In a second terminal (with your virtual environment activated):
```bash
python sensor_data_post.py
```
This posts simulated readings to `VL360_SENSOR_ENDPOINT` (default `http://localhost:5000/data`), stores rows in `sensor_data`, and updates the live **Real-Time Sensor Data** table in `/start_session`.

### 5. Track GPS Location, Map 2D Trail & Inspect GPR Waveforms
- **Mobile GPS Beacon:** Open `http://localhost:5000/map` on a phone or browser and grant location permission to push coordinates to `/update_location`.
- **2D Path & Radargram Viewer:** Open `http://localhost:5000/mapping` in one tab and `http://localhost:5000/check` in another to trigger `Check 1` (human GPR waveform) or `Check 0` (non-human GPR waveform) samples alongside rover trail updates.
- **Telemetry Analytics:** Visit `http://localhost:5000/visualize` to inspect Matplotlib frequency and state-transition graphs.

### 6. Admin Database Console
Visit `http://localhost:5000/admin_login` and log in using the `ADMIN_USERNAME` and `ADMIN_PASSWORD` configured in `.env` to add/edit/remove operators or clear telemetry and control-request logs.

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FLASK_SECRET_KEY` | Random per run | Secret key for Flask session cookies (set a fixed random string in production) |
| `ADMIN_USERNAME` | *(empty)* | Required username to unlock `/admin_login` |
| `ADMIN_PASSWORD` | *(empty)* | Required password to unlock `/admin_login` |
| `HOST` | `0.0.0.0` | Server bind interface |
| `PORT` | `5000` | HTTP + Socket.IO server port |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode (`true` / `false`) |
| `APP_TIMEZONE` | `Asia/Kolkata` | Display timezone (`pytz`) for logs and requests |
| `DB_PATH` | `database.db` | Path to the SQLite database file |
| `RTSP_URL` | *(empty)* | RTSP camera stream URL for `app.py` and `rtsp_cam.py` |
| `RTSP_CAM_HOST` | `0.0.0.0` | Bind host for standalone `rtsp_cam.py` |
| `RTSP_CAM_PORT` | `5001` | Port for standalone `rtsp_cam.py` |
| `VL360_SENSOR_ENDPOINT` | `http://localhost:5000/data` | Target ingestion URL for `sensor_data_post.py` |
| `VL360_SENSOR_NAME` | `MM wave Sensor` | Sensor identifier sent by `sensor_data_post.py` |
| `YOLO_MODEL_NAME` | `yolov5n` | YOLOv5 hub model variant when loading via `torch.hub` |
| `YOLO_MODEL_PATH` | *(empty)* | Optional path to local `.pt` weights |

---

## Key Routes & WebSocket Events

| Protocol | Endpoint / Event | Purpose |
| :--- | :--- | :--- |
| `GET` | `/`, `/start_session` | Operator dashboard and live teleoperation cockpit |
| `GET` | `/video_feed` | YOLOv5 + optional thermal MJPEG video stream |
| `GET` | `/esp32` | JSON rover states (`power`, `mode`, `controller`) for hardware polling |
| `POST/GET` | `/data` | Ingest JSON sensor readings and emit `sensor_reading` |
| `GET/POST` | `/map`, `/update_location`, `/get_location` | Live GPS telemetry updates and lookup |
| `GET` | `/visualize`, `/check`, `/mapping` | State charts, GPR trigger controls, and 2D trail display |
| `WS` | `control_power`, `control_direction`, `control_mode`, `camera_mode`, `thermal`, `check`, `log_action` | Real-time Socket.IO command and inspection channels |

---

## Project Structure

```text
Victim-Locator-360/
├── app.py                   # Main Flask + Socket.IO server, YOLOv5 lazy loader & SQLite backend
├── rtsp_cam.py              # Standalone RTSP-to-MJPEG relay server
├── sensor_data_post.py      # Simulated MM-wave sensor HTTP POST publisher
├── requirements.txt         # Python dependencies
├── coco.names               # COCO class label reference
├── .env.example             # Sample environment configuration
├── .gitignore
├── CONTRIBUTING.md          # Contribution guide
├── LICENSE                  # MIT License
├── README.md
├── templates/               # Jinja2 HTML views (dashboard, cockpit, auth, admin, GPR, map, charts)
└── static/
    ├── style.css
    └── ml_folder/
        ├── yes/             # Sample human GPR waveform images
        └── no/              # Sample non-human GPR waveform images
```

---

## Contributing & License

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

This project is released under the **MIT License** — see [LICENSE](LICENSE) for full terms.
