"""Simulated MM-wave sensor HTTP publisher for Victim Locator 360."""

import os
import random
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()

ENDPOINT_URL = os.getenv("VL360_SENSOR_ENDPOINT", "http://localhost:5000/data")
SENSOR_NAME = os.getenv("VL360_SENSOR_NAME", "MM wave Sensor")
INTERVAL_SECONDS = float(os.getenv("VL360_SENSOR_INTERVAL", "2"))


def publish_sample():
    """Send one simulated sensor reading to the configured VL360 server."""
    payload = {
        "sensor_name": SENSOR_NAME,
        "value": random.randint(1, 10000),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    response = requests.post(ENDPOINT_URL, json=payload, timeout=5)
    print(f"Status Code: {response.status_code}, Response: {response.text}")


if __name__ == "__main__":
    print(f"Streaming '{SENSOR_NAME}' readings to {ENDPOINT_URL}...")
    while True:
        try:
            publish_sample()
        except requests.RequestException as exc:
            print(f"Failed to post sensor reading: {exc}")
        time.sleep(INTERVAL_SECONDS)
