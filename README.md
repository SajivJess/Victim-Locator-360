# 🚗 Victim Locator 360 — Early Prototype (VL360)

> **Archived early hackathon prototype for real-time remote vehicle control, request approval queues, Socket.IO telemetry, and Arduino integration.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Socket.IO-000000?logo=socketdotio&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)
![Arduino](https://img.shields.io/badge/Hardware-Arduino-00979D?logo=arduino&logoColor=white)

> [!NOTE]
> This branch (`Old-version-from-Jess-Lap`) archives the **original VL360 hackathon prototype**. For the latest full Victim Locator 360 system, see the `main` branch.

---

## 📋 Project Description

**VL360** is the early real-time control dashboard prototype built for remote rescue rover/vehicle operation. It enables authenticated operators to start sessions, request/approve exclusive control handoffs, stream real-time control actions over WebSockets, visualize action analytics, and interface with Arduino hardware.

## 💡 Innovation

- **Single-Controller Safety Lock:** Prevents conflicting simultaneous inputs via an explicit request-and-approval queue (`/request_control`, `/update_request/<id>/<action>`) separating the active controller from viewers.
- **Low-Latency Bidirectional Control:** Streams remote commands over **Flask-SocketIO** (`control_action`) with session audit logging in SQLite.
- **Embedded Analytics:** Generates live command-frequency visualizations directly using Matplotlib (`base64` inline plots on `/visualize`).

## ✨ Features

- **Role-Based Session Auth** (`/register`, `/login`, `/logout`, `/start_session`)
- **Control Handoff Queue** (`/view_requests`, `/request_control`, `/update_request/...`)
- **Real-Time WebSocket Events** (`connect`, `disconnect`, `control_action`)
- **Activity Visualization** (`/visualize`) — Action distribution charts from SQLite logs.
- **Arduino Sketch Reference** (`arduino.txt`) and **Hackathon Presentation** (`Hackathon final ppt.pdf`).

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Realtime** | Python, Flask, Flask-SocketIO, Flask-CORS |
| **Storage & Charts** | SQLite (`car_control.db`, `database.db`), Matplotlib |
| **Hardware Reference** | Arduino (`arduino.txt`) |
| **Frontend** | HTML5, CSS3, Jinja2 (`static/`, `templates/`) |

## 🚀 Getting Started

```bash
pip install flask flask-socketio flask-cors matplotlib
python app.py
```

> **Note:** Large media clips (`*.mp4`) and archives (`*.zip`) are excluded via `.gitignore`.
