"""Standalone RTSP-to-MJPEG relay server for Victim Locator 360."""

import os
import cv2
from dotenv import load_dotenv
from flask import Flask, Response, jsonify

load_dotenv()

app = Flask(__name__)

# Configure RTSP_URL in .env (for example: rtsp://<camera-host>:8080/h264_ulaw.sdp)
RTSP_URL = os.getenv("RTSP_URL", "").strip()


def generate_frames():
    """Read frames from RTSP_URL and stream MJPEG over HTTP."""
    if not RTSP_URL:
        raise RuntimeError("RTSP_URL is not configured in the environment.")

    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open RTSP stream: {RTSP_URL}")

    frame_count = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            # Skip every 3rd frame for lower latency over bandwidth-constrained links
            frame_count += 1
            if frame_count % 3 == 0:
                continue

            frame = cv2.resize(frame, (640, 480))
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    """Serve the MJPEG video stream when RTSP_URL is available."""
    if not RTSP_URL:
        return jsonify({"status": "error", "message": "RTSP_URL is not configured."}), 503
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/")
def index():
    """Render a minimal viewer page for the RTSP relay."""
    return """
    <html>
        <head>
            <title>RTSP Camera Stream</title>
        </head>
        <body>
            <h1>RTSP Camera Stream Relay</h1>
            <img src="/video_feed" width="640" height="480" alt="Live camera stream" />
        </body>
    </html>
    """


if __name__ == "__main__":
    host = os.getenv("RTSP_CAM_HOST", "0.0.0.0")
    port = int(os.getenv("RTSP_CAM_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)
