// Runs entirely in the browser: grabs the user's webcam, runs Mediapipe's
// Face Landmarker on each frame, and computes the Eye Aspect Ratio (EAR) —
// the same formula and landmark indices as the original Python version.
// No backend, no video ever leaves the device.

import {
  FaceLandmarker,
  FilesetResolver,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs';

// --- Tunable settings (used to live in .env; edit here for a static deploy) ---
const EAR_THRESHOLD = 0.22;
const CONSECUTIVE_FRAMES = 30; // ~1.5s at a typical webcam frame rate

// --- Eye landmark indices (same 468-point mesh topology as main.py) ---
const LEFT_EYE = [362, 385, 387, 263, 373, 380];
const RIGHT_EYE = [33, 160, 158, 133, 153, 144];

// --- DOM references ---
const video = document.getElementById('webcam');
const canvas = document.getElementById('output-canvas');
const ctx = canvas.getContext('2d');
const statusValue = document.getElementById('status-value');
const earValue = document.getElementById('ear-value');
const alertBanner = document.getElementById('alert-banner');
const alarmSound = document.getElementById('alarm-sound');

let wasDrowsy = false;
let closedFrameCounter = 0;
let faceLandmarker = null;
let lastVideoTime = -1;

function euclidean(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function calculateEar(landmarks, eyeIndices, width, height) {
  const [p1, p2, p3, p4, p5, p6] = eyeIndices.map((i) => ({
    x: landmarks[i].x * width,
    y: landmarks[i].y * height,
  }));

  const vertical1 = euclidean(p2, p6);
  const vertical2 = euclidean(p3, p5);
  const horizontal = euclidean(p1, p4);

  return (vertical1 + vertical2) / (2.0 * horizontal);
}

function setStatus(text, className) {
  statusValue.textContent = text;
  statusValue.className = `status-value ${className}`;
}

function showAlert() {
  alertBanner.classList.remove('hidden');

  // Only start the sound on the moment we BECOME drowsy, not every frame.
  if (!wasDrowsy) {
    alarmSound.loop = true;
    alarmSound.play().catch((err) => console.error('Could not play alarm sound:', err));
  }
  wasDrowsy = true;
}

function hideAlert() {
  alertBanner.classList.add('hidden');

  if (wasDrowsy) {
    alarmSound.pause();
    alarmSound.currentTime = 0;
  }
  wasDrowsy = false;
}

async function initFaceLandmarker() {
  const filesetResolver = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm'
  );

  faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO',
    numFaces: 1,
  });
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
  video.srcObject = stream;

  await new Promise((resolve) => {
    video.onloadedmetadata = resolve;
  });
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

function drawFrame(drowsy, earVal, faceDetected) {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  const borderColor = drowsy ? '#FF0000' : '#00CC44';
  ctx.lineWidth = 8;
  ctx.strokeStyle = borderColor;
  ctx.strokeRect(4, 4, canvas.width - 8, canvas.height - 8);

  ctx.font = 'bold 24px monospace';
  ctx.fillStyle = borderColor;
  ctx.fillText(faceDetected ? `EAR: ${earVal.toFixed(3)}` : 'No face detected', 20, 40);

  if (drowsy) {
    ctx.font = 'bold 32px monospace';
    ctx.fillStyle = '#FF0000';
    ctx.fillText('DROWSY!', 20, 80);
  }
}

function predictLoop() {
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    const result = faceLandmarker.detectForVideo(video, performance.now());

    let drowsy = false;
    let earVal = 0.0;
    let faceDetected = false;

    if (result.faceLandmarks && result.faceLandmarks.length > 0) {
      faceDetected = true;
      const landmarks = result.faceLandmarks[0];

      const leftEar = calculateEar(landmarks, LEFT_EYE, canvas.width, canvas.height);
      const rightEar = calculateEar(landmarks, RIGHT_EYE, canvas.width, canvas.height);
      earVal = (leftEar + rightEar) / 2.0;

      if (earVal < EAR_THRESHOLD) {
        closedFrameCounter += 1;
      } else {
        closedFrameCounter = 0;
      }
      drowsy = closedFrameCounter >= CONSECUTIVE_FRAMES;
    } else {
      closedFrameCounter = 0;
    }

    drawFrame(drowsy, earVal, faceDetected);
    earValue.textContent = earVal.toFixed(3);

    if (!faceDetected) {
      setStatus('No Face', 'no-face');
      hideAlert();
    } else if (drowsy) {
      setStatus('Drowsy', 'drowsy');
      showAlert();
    } else {
      setStatus('Awake', 'awake');
      hideAlert();
    }
  }

  requestAnimationFrame(predictLoop);
}

async function main() {
  try {
    setStatus('Loading model…', 'no-face');
    await initFaceLandmarker();

    setStatus('Requesting camera…', 'no-face');
    await startCamera();

    requestAnimationFrame(predictLoop);
  } catch (err) {
    console.error(err);
    setStatus('Camera/model error — see console', 'drowsy');
  }
}

main();
