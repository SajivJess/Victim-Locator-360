"""Victim Locator 360 (VL360) Flask + Socket.IO rescue operations server."""

import base64
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import io
import os
import random
import secrets
import sqlite3
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import pytz
import torch
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)

RTSP_URL = os.getenv("RTSP_URL", "").strip()
DB_NAME = os.getenv("DB_PATH", "database.db")
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Kolkata")
YOLO_MODEL_NAME = os.getenv("YOLO_MODEL_NAME", "yolov5n")
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "").strip()

CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

active_controller = None
viewers = set()
global_username = None
thermal_filter_enabled = False
camera_mode = "rover"
location_data = {"latitude": None, "longitude": None}
_yolo_model = None

# ESP32 hardware polling state
esp32_controller = ["neutral", "accelerate", "brake", "left", "right", "diagonal"]
esp32_power = ["off", "on"]
esp32_mode = ["drive", "reverse"]
esp32_pi, esp32_ci, esp32_mi = 0, 0, 0


def get_yolo_model():
    """Lazily load YOLOv5 from a local weight file or torch.hub on demand."""
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model

    if YOLO_MODEL_PATH and os.path.isfile(YOLO_MODEL_PATH):
        _yolo_model = torch.hub.load(
            "ultralytics/yolov5", "custom", path=YOLO_MODEL_PATH, trust_repo=True
        )
        return _yolo_model

    local_weights = f"{YOLO_MODEL_NAME}.pt"
    if os.path.isfile(local_weights):
        _yolo_model = torch.hub.load(
            "ultralytics/yolov5", "custom", path=local_weights, trust_repo=True
        )
        return _yolo_model

    _yolo_model = torch.hub.load(
        "ultralytics/yolov5", YOLO_MODEL_NAME, pretrained=True, trust_repo=True
    )
    return _yolo_model


@contextmanager
def get_db():
    """Open a SQLite connection and guarantee it is closed on exit."""
    conn = sqlite3.connect(DB_NAME)
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create the SQLite tables if they do not exist yet."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS car_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                state TEXT NOT NULL,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                user_id TEXT NOT NULL
            )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS control_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                requester TEXT NOT NULL,
                status TEXT DEFAULT 'Pending',
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS sensor_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_name TEXT NOT NULL,
                value REAL NOT NULL,
                timestamp TEXT NOT NULL
            )"""
        )
        conn.commit()


def _verify_password(stored_password, candidate_password):
    """Verify hashed passwords while remaining compatible with legacy plain rows."""
    if not stored_password:
        return False
    if stored_password.startswith(("pbkdf2:", "scrypt:", "argon2:")):
        return check_password_hash(stored_password, candidate_password)
    return stored_password == candidate_password


def format_timestamp(utc_timestamp):
    """Convert stored UTC timestamps to the configured display timezone."""
    try:
        utc = pytz.utc
        local_tz = pytz.timezone(APP_TIMEZONE)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%y %H:%M:%S"):
            try:
                utc_dt = utc.localize(datetime.strptime(utc_timestamp, fmt))
                return utc_dt.astimezone(local_tz).strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
    except Exception:
        pass
    return str(utc_timestamp)


def get_current_local_time():
    """Return the current timestamp in APP_TIMEZONE."""
    local_tz = pytz.timezone(APP_TIMEZONE)
    return datetime.now(local_tz).strftime("%Y-%m-%d %H:%M:%S")


def generate_bar_chart(data, title, xlabel, ylabel):
    """Render a base64-encoded PNG bar chart from categorical state counts."""
    counts = Counter(data)
    fig = plt.figure(figsize=(8, 4))
    plt.bar(list(counts.keys()), list(counts.values()), color="skyblue")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    img = io.BytesIO()
    fig.savefig(img, format="png")
    plt.close(fig)
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode("utf8")


def generate_line_chart(x_data, y_data, title, xlabel, ylabel):
    """Render a base64-encoded PNG time-series plot of state changes."""
    fig = plt.figure(figsize=(10, 5))
    plt.plot(x_data, y_data, marker="o", linestyle="-", color="blue")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    img = io.BytesIO()
    fig.savefig(img, format="png")
    plt.close(fig)
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode("utf8")


def generate_frames_with_thermal(cap):
    """Run YOLOv5 inference and optional thermal colormap over an open RTSP capture."""
    global thermal_filter_enabled
    model = get_yolo_model()
    frame_counter = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_counter += 1
            if frame_counter % 3 != 0:
                continue

            frame = cv2.resize(frame, (640, 480))
            results = model(frame)
            detections = results.xyxy[0]

            for det in detections:
                x1, y1, x2, y2 = map(int, det[:4])
                conf = float(det[4])
                cls = int(det[5])
                label = results.names[cls]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            if thermal_filter_enabled:
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.applyColorMap(gray_frame, cv2.COLORMAP_JET)

            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


init_db()


@app.route("/privacy-policy")
def privacy_policy():
    """Render the self-hosted privacy policy page."""
    return render_template("privacy_policy.html")


@app.route("/esp32", methods=["GET"])
def esp32():
    """Expose current rover actuator states for ESP32 polling."""
    return {
        "power": esp32_power[esp32_pi],
        "mode": esp32_mode[esp32_mi],
        "controller": esp32_controller[esp32_ci],
    }, 200


@app.route("/")
def index():
    """Render the main operator dashboard."""
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template(
        "index.html",
        controller=active_controller,
        username=session["username"],
        car_state=esp32_power[esp32_pi],
    )


@app.route("/admin_login", methods=["GET", "POST"])
def admin_login():
    """Authenticate an administrator using environment-configured credentials."""
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        expected_user = os.getenv("ADMIN_USERNAME", "").strip()
        expected_pass = os.getenv("ADMIN_PASSWORD", "")
        if not expected_user or not expected_pass:
            flash(
                "Admin login is disabled until ADMIN_USERNAME and ADMIN_PASSWORD are set in .env.",
                "error",
            )
        elif username == expected_user and password == expected_pass:
            session["is_admin"] = True
            return redirect(url_for("manage_database"))
        else:
            flash("Invalid admin credentials!", "error")
    return render_template("admin_login.html")


@app.route("/manage_database", methods=["GET"])
def manage_database():
    """Render the admin SQLite table management view."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, username FROM users")
        users = [(row[0], row[1], "") for row in cursor.fetchall()]
        cursor.execute("SELECT * FROM car_state")
        car_states = cursor.fetchall()
        cursor.execute("SELECT * FROM control_requests")
        requests_rows = cursor.fetchall()

    return render_template(
        "manage_database.html",
        users=users,
        car_states=car_states,
        requests=requests_rows,
    )


@app.route("/update_user", methods=["POST"])
def update_user():
    """Update an operator username and optionally replace their password."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    user_id = request.form["user_id"]
    username = request.form["username"].strip()
    password = request.form.get("password", "")

    with get_db() as conn:
        cursor = conn.cursor()
        if password:
            cursor.execute(
                "UPDATE users SET username = ?, password = ? WHERE id = ?",
                (username, generate_password_hash(password), user_id),
            )
        else:
            cursor.execute(
                "UPDATE users SET username = ? WHERE id = ?",
                (username, user_id),
            )
        conn.commit()

    flash("User updated successfully!", "success")
    return redirect(url_for("manage_database"))


@app.route("/delete_user/<int:user_id>", methods=["POST"])
def delete_user(user_id):
    """Delete an operator user record by ID."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        flash("User deleted successfully!", "success")
    return redirect(url_for("manage_database"))


@app.route("/insert_user", methods=["POST"])
def insert_user():
    """Create an operator account from the admin database console."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    username = request.form["username"].strip()
    password = request.form["password"]

    with get_db() as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, generate_password_hash(password)),
            )
            conn.commit()
            flash("User added successfully!", "success")
        except sqlite3.IntegrityError:
            flash("Username already exists!", "error")

    return redirect(url_for("manage_database"))


@app.route("/delete_car_state/<int:state_id>", methods=["POST"])
def delete_car_state(state_id):
    """Delete a logged rover state entry by ID."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM car_state WHERE id = ?", (state_id,))
        conn.commit()
        flash("Car state deleted successfully!", "success")
    return redirect(url_for("manage_database"))


@app.route("/delete_control_request/<int:request_id>", methods=["POST"])
def delete_control_request(request_id):
    """Delete a control request entry by ID."""
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM control_requests WHERE id = ?", (request_id,))
        conn.commit()
        flash("Control request deleted successfully!", "success")
    return redirect(url_for("manage_database"))


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new operator account."""
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
            if cursor.fetchone():
                flash("Username already exists!", "error")
                return redirect(url_for("register"))

            cursor.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, generate_password_hash(password)),
            )
            conn.commit()
            flash("Registration successful!", "success")
            return redirect(url_for("register"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an operator and assign controller ownership if vacant."""
    global active_controller, viewers, global_username
    error = None

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, password FROM users WHERE username = ?", (username,)
            )
            user = cursor.fetchone()
            if user and _verify_password(user[1], password):
                session["username"] = username
                session["user_id"] = user[0]
                global_username = username
                if not active_controller:
                    active_controller = username
                elif username != active_controller:
                    viewers.add(username)
                return redirect(url_for("index"))

        flash("Invalid username or password", "error")
        error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    """Log out the current operator or administrator and clear role ownership."""
    global active_controller, viewers, global_username
    username = session.get("username")
    if username:
        if username == active_controller:
            active_controller = None
        if username == global_username:
            global_username = None
        viewers.discard(username)
    session.clear()
    return redirect(url_for("login"))


@app.route("/start_session")
def start_session():
    """Render the live teleoperation and sensor cockpit."""
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("start_session.html")


@app.route("/index")
def dashboard():
    """Alias for the main operator dashboard."""
    return redirect(url_for("index"))


@app.route("/visualize")
def visualize():
    """Render telemetry frequency and timeline graphs from recorded rover states."""
    if "username" not in session:
        return redirect(url_for("login"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT state, timestamp, user_id FROM car_state ORDER BY timestamp DESC"
        )
        car_data = cursor.fetchall()

    states = [row[0] for row in car_data]
    timestamps = [row[1] for row in car_data]
    usernames = [row[2] for row in car_data]

    freq_img_data = generate_bar_chart(
        states, "Car States Frequency", "States", "Frequency"
    )
    time_img_data = generate_line_chart(
        timestamps, states, "State Changes Over Time", "Timestamps", "States"
    )

    return render_template(
        "visualize.html",
        car_data=zip(timestamps, states, usernames),
        freq_img_data=freq_img_data,
        time_img_data=time_img_data,
    )


@app.route("/video_feed")
def video_feed():
    """Serve the live YOLOv5-annotated MJPEG feed when RTSP_URL is reachable."""
    if not RTSP_URL:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "RTSP_URL is not configured in .env.",
                }
            ),
            503,
        )
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Unable to open RTSP stream: {RTSP_URL}",
                }
            ),
            503,
        )
    return Response(
        generate_frames_with_thermal(cap),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/view_requests", methods=["GET", "POST"])
def view_requests():
    """Display queued operator control-handoff requests."""
    global global_username
    current_user = session.get("username", global_username)
    if request.method == "POST" and current_user != active_controller:
        flash("Only the current controller can manage requests.", "error")
        return render_template("view_requests.html")

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, requester, status, timestamp FROM control_requests ORDER BY timestamp DESC"
        )
        req_rows = cursor.fetchall()
        formatted_requests = [
            (req[0], req[1], req[2], format_timestamp(req[3])) for req in req_rows
        ]

    return render_template("view_requests.html", requests=formatted_requests)


@app.route("/about")
def about():
    """Render the platform overview page."""
    return render_template("about.html")


@app.route("/request_control", methods=["POST"])
def request_control():
    """Queue a control-handoff request for the active controller."""
    if "username" not in session:
        return redirect(url_for("login"))
    username = session["username"]
    if username == active_controller:
        return "You are already the controller.", 403
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO control_requests (requester) VALUES (?)", (username,)
        )
        conn.commit()
    socketio.emit("control_request", {"requester": username})
    return redirect(url_for("index"))


@app.route("/update_request/<int:request_id>/<string:action>", methods=["POST"])
def update_request(request_id, action):
    """Allow the active controller to approve or reject a handoff request."""
    global active_controller
    if "username" not in session:
        return redirect(url_for("login"))
    username = session["username"]

    if username != active_controller:
        flash("Only the current controller can manage requests.", "error")
        return redirect(url_for("view_requests"))

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT requester FROM control_requests WHERE id = ? AND status = "Pending"',
            (request_id,),
        )
        req_row = cursor.fetchone()
        if not req_row:
            flash("Request not found or already processed.", "error")
            return redirect(url_for("view_requests"))

        requester = req_row[0]
        if action == "accept":
            cursor.execute(
                'UPDATE control_requests SET status = "Accepted" WHERE id = ?',
                (request_id,),
            )
            if active_controller:
                viewers.add(active_controller)
            active_controller = requester
            viewers.discard(requester)
        elif action == "reject":
            cursor.execute(
                'UPDATE control_requests SET status = "Rejected" WHERE id = ?',
                (request_id,),
            )
        conn.commit()

    socketio.emit("request_updated", {"action": action, "requester": requester})
    return redirect(url_for("view_requests"))


@app.route("/data", methods=["POST", "GET"])
def data():
    """Ingest JSON sensor readings into SQLite and broadcast them via Socket.IO."""
    try:
        payload = request.get_json(silent=True)
        if not payload:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "No JSON data provided or invalid JSON format",
                    }
                ),
                400,
            )

        sensor_name = payload.get("sensor_name")
        value = payload.get("value")
        timestamp = payload.get("timestamp") or get_current_local_time()
        if not sensor_name or value is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Both sensor_name and value are required",
                    }
                ),
                400,
            )

        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sensor_data (sensor_name, value, timestamp) VALUES (?, ?, ?)",
                (sensor_name, value, timestamp),
            )
            conn.commit()

        socketio.emit("sensor_reading", payload)
        return (
            jsonify(
                {"status": "success", "message": "Sensor data inserted successfully"}
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/cam_mode", methods=["GET"])
def get_camera_mode():
    """Return the active platform camera view mode ('rover' or 'drone')."""
    return jsonify({"camera_mode": camera_mode})


@app.route("/map")
def gmap():
    """Render the mobile/operator browser GPS beacon page."""
    return render_template("map.html")


@app.route("/update_location", methods=["POST"])
def update_location():
    """Update the latest GPS coordinates from a field device."""
    global location_data
    payload = request.get_json(silent=True) or {}
    location_data["latitude"] = payload.get("latitude")
    location_data["longitude"] = payload.get("longitude")
    return jsonify({"status": "success"})


@app.route("/get_location")
def get_location():
    """Return the latest stored GPS coordinates."""
    return jsonify(location_data)


@app.route("/check")
def check():
    """Render the GPR radargram trigger controls."""
    return render_template("check.html")


@app.route("/mapping")
def mapping():
    """Render the live 2D rover dead-reckoning map and GPR radargram panel."""
    return render_template("mapping.html")


@socketio.on("connect")
def handle_connect():
    """Notify newly connected WebSocket clients."""
    emit("server_message", {"message": "Connected to WebSocket server"})


@socketio.on("log_action")
def handle_log_action(payload):
    """Log an operator command event and broadcast updated charts."""
    action = payload.get("action")
    timestamp = get_current_local_time()
    actor = global_username or "operator"

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO car_state (state, timestamp, user_id) VALUES (?, ?, ?)",
            (action, timestamp, actor),
        )
        conn.commit()
        cursor.execute(
            "SELECT state, timestamp, user_id FROM car_state ORDER BY timestamp DESC"
        )
        car_data = cursor.fetchall()

    freq_img_data = generate_bar_chart(
        [row[0] for row in car_data], "Car States Frequency", "States", "Frequency"
    )
    time_img_data = generate_line_chart(
        [row[1] for row in car_data],
        [row[0] for row in car_data],
        "State Changes Over Time",
        "Timestamps",
        "States",
    )

    emit(
        "update_graphs",
        {
            "freq_img_data": freq_img_data,
            "time_img_data": time_img_data,
            "car_data": car_data,
        },
        broadcast=True,
    )


@socketio.on("check")
def handle_check(value):
    """Broadcast a labeled human/non-human GPR waveform image to mapping viewers."""
    image_folder = "static/ml_folder/yes" if value == 1 else "static/ml_folder/no"
    if not os.path.exists(image_folder):
        socketio.emit("display_image", {"error": "Folder not found"})
        return

    image_files = [
        f
        for f in os.listdir(image_folder)
        if os.path.isfile(os.path.join(image_folder, f))
    ]
    if not image_files:
        socketio.emit("display_image", {"error": "No images found in folder"})
        return

    selected_image = random.choice(image_files)
    image_url = f"/static/ml_folder/{os.path.basename(image_folder)}/{selected_image}".replace(
        "\\", "/"
    )
    socketio.emit("display_image", {"image_url": image_url, "check": value})


@socketio.on("control_power")
def handle_control_power(payload):
    """Toggle rover power state and persist the event."""
    global esp32_pi
    power_state = payload.get("state")
    esp32_pi = 0 if power_state == "off" else 1
    actor = global_username or "operator"
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO car_state (state, timestamp, user_id) VALUES (?, ?, ?)",
            (esp32_power[esp32_pi], time.strftime("%Y-%m-%d %H:%M:%S"), actor),
        )
        conn.commit()
    emit("power_status", {"state": power_state})


@socketio.on("control_direction")
def handle_control_direction(payload):
    """Update rover steering command and persist the event."""
    global esp32_ci
    direction = payload.get("direction")
    esp32_ci = {
        "accelerate": 1,
        "brake": 2,
        "left": 3,
        "right": 4,
        "diagonal": 5,
    }.get(direction, 0)
    actor = global_username or "operator"
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO car_state (state, timestamp, user_id) VALUES (?, ?, ?)",
            (esp32_controller[esp32_ci], time.strftime("%Y-%m-%d %H:%M:%S"), actor),
        )
        conn.commit()
    emit("direction_status", {"direction": direction})


@socketio.on("control_mode")
def handle_control_mode(payload):
    """Switch rover drive gear ('D' / 'R') and persist the event."""
    global esp32_mi
    mode = payload.get("gear")
    esp32_mi = 0 if mode == "D" else 1
    actor = global_username or "operator"
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO car_state (state, timestamp, user_id) VALUES (?, ?, ?)",
            (esp32_mode[esp32_mi], time.strftime("%Y-%m-%d %H:%M:%S"), actor),
        )
        conn.commit()
    emit("Mode_status", {"Mode": mode})


@socketio.on("camera_mode")
def handle_camera_mode(payload):
    """Switch camera view mode between rover and drone."""
    global camera_mode
    camera_mode = payload.get("cameraMode", camera_mode)


@socketio.on("thermal")
def handle_thermal_event(value):
    """Toggle software thermal colormap rendering on the video stream."""
    global thermal_filter_enabled
    thermal_filter_enabled = bool(value)


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    socketio.run(app, host=host, port=port, debug=debug)
