# Driver Drowsiness Detection

A real-time driver drowsiness detection system that watches your webcam, tracks eye closure, and sounds an alarm before you fall asleep at the wheel.

## How it works

- Mediapipe's Face Mesh detects 468 facial landmarks on each webcam frame
- 6 of those points around each eye calculate the Eye Aspect Ratio (EAR) — a number that drops sharply when eyes close
- If EAR stays below a threshold for roughly 1.5 seconds straight, the system flags the driver as drowsy
- A FastAPI backend streams the live, annotated webcam feed to a browser dashboard, which shows a warning banner and plays an alarm sound

## Tech stack

- Python, FastAPI, Uvicorn
- OpenCV (webcam capture + image processing)
- Mediapipe (facial landmark detection)
- NumPy
- Plain HTML/CSS/JS frontend

## Project structure
driver-drowsiness-detection/

├── main.py              # FastAPI app: webcam loop, EAR detection, streaming, alerts

├── test_ear.py          # Standalone calibration script

├── requirements.txt

├── .env                 # EAR_THRESHOLD and CONSECUTIVE_FRAMES settings

├── .gitignore

├── README.md

└── static/

├── index.html       # Dashboard page

├── style.css

├── script.js

└── alarm.mp3         # Alarm sound (not included in repo — see setup)

## Setup

1. Clone this repository
2. Create and activate a virtual environment:
python -m venv venv

venv\Scripts\Activate.ps1
3. Install dependencies:
pip install -r requirements.txt
4. Add an alarm sound file at `static/alarm.mp3` (any short alert clip works — [Mixkit's free alarm sounds](https://mixkit.co/free-sound-effects/alarm/) are a good source)
5. (Optional) Calibrate EAR values for your own face and lighting:
python test_ear.py
   Watch the EAR number with eyes open, blinking, and closed, then adjust `EAR_THRESHOLD` in `.env` if needed.
6. Run the app:
python -m uvicorn main:app
   Note: run without `--reload` — on Windows it interferes with the webcam background thread.
7. Open `http://127.0.0.1:8000/` in your browser, and click once anywhere on the page (browsers block audio until the page has been interacted with).

## Configuration

Both values live in `.env` and can be tuned without touching the code:

- `EAR_THRESHOLD` — EAR value below which an eye is considered closed (default: 0.22)
- `CONSECUTIVE_FRAMES` — how many frames in a row EAR must stay below the threshold before the alarm fires (default: 30, roughly 1-1.5 seconds at typical webcam frame rates)

## Known limitations

- Needs decent, even lighting — very dark or strongly backlit conditions reduce landmark accuracy
- Glasses, especially reflective lenses, can occasionally affect detection
- Only tracks one face (`max_num_faces=1`)