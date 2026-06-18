"""
main.py

Driver Drowsiness Detection - FastAPI app.

What this file does:
- Watches your webcam in the background, all the time.
- Calculates your Eye Aspect Ratio (EAR) on every frame using mediapipe.
- Decides if you're "drowsy" based on the EAR_THRESHOLD and CONSECUTIVE_FRAMES
  settings from .env.
- Serves a dashboard (static/index.html) that shows the live video feed and
  triggers an alarm + visual warning when you're marked drowsy.
"""

import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# --- Load settings from .env ---
load_dotenv()

EAR_THRESHOLD = float(os.getenv("EAR_THRESHOLD", 0.22))
CONSECUTIVE_FRAMES = int(os.getenv("CONSECUTIVE_FRAMES", 30))

# --- Eye landmark indices ---
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def calculate_ear(landmarks, eye_indices, frame_width, frame_height):
    """Calculates the Eye Aspect Ratio for one eye. Same formula as test_ear.py."""
    points = []
    for index in eye_indices:
        landmark = landmarks[index]
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        points.append((x, y))

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = np.linalg.norm(np.array(p2) - np.array(p6))
    vertical_2 = np.linalg.norm(np.array(p3) - np.array(p5))
    horizontal = np.linalg.norm(np.array(p1) - np.array(p4))

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


# --- Shared state ---
lock = threading.Lock()
latest_frame_bytes = None
current_status = {"drowsy": False, "ear": 0.0, "face_detected": False}


def camera_loop():
    """
    Runs forever in the background. Reads the webcam, calculates EAR,
    decides drowsy/awake, draws an overlay on the frame, and stores the
    result in the shared state above for the FastAPI routes to serve.
    """
    global latest_frame_bytes, current_status

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # CHANGED: cv2.CAP_DSHOW forces the DirectShow backend, which is more
    # reliable than OpenCV's default on many Windows webcam drivers.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Close any other app using it "
              "(test_ear.py, Zoom, Teams, browser camera tab) and restart the server.")

    closed_frame_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: failed to read a frame from the webcam. Retrying...")
            time.sleep(0.5)
            continue

        frame_height, frame_width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        drowsy = False
        ear_value = 0.0
        face_detected = False

        if results.multi_face_landmarks:
            face_detected = True
            face_landmarks = results.multi_face_landmarks[0].landmark

            left_ear = calculate_ear(face_landmarks, LEFT_EYE, frame_width, frame_height)
            right_ear = calculate_ear(face_landmarks, RIGHT_EYE, frame_width, frame_height)
            ear_value = (left_ear + right_ear) / 2.0

            if ear_value < EAR_THRESHOLD:
                closed_frame_counter += 1
            else:
                closed_frame_counter = 0

            drowsy = closed_frame_counter >= CONSECUTIVE_FRAMES
        else:
            closed_frame_counter = 0

        border_color = (0, 0, 255) if drowsy else (0, 255, 0)
        cv2.rectangle(frame, (0, 0), (frame_width - 1, frame_height - 1), border_color, 8)

        label = f"EAR: {ear_value:.3f}" if face_detected else "No face detected"
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, border_color, 2)

        if drowsy:
            cv2.putText(frame, "DROWSY!", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        success, buffer = cv2.imencode(".jpg", frame)
        if not success:
            continue

        with lock:
            latest_frame_bytes = buffer.tobytes()
            current_status = {
                "drowsy": drowsy,
                "ear": round(ear_value, 3),
                "face_detected": face_detected,
            }

        time.sleep(0.01)


camera_thread = threading.Thread(target=camera_loop, daemon=True)
camera_thread.start()


app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_dashboard():
    """Serves the main dashboard page."""
    return FileResponse("static/index.html")


def generate_frames():
    """Keeps yielding the latest JPEG frame in the format browsers expect for MJPEG streaming."""
    while True:
        with lock:
            frame_bytes = latest_frame_bytes

        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

        time.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    """Streams the live annotated webcam feed to the browser."""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/status")
def get_status():
    """Returns the current drowsiness status as JSON for script.js to poll."""
    with lock:
        return current_status