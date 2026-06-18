// Grabs references to the page elements we need to update.
const statusValue = document.getElementById('status-value');
const earValue = document.getElementById('ear-value');
const alertBanner = document.getElementById('alert-banner');
const alarmSound = document.getElementById('alarm-sound');

// Tracks whether we were already drowsy on the last check, so we only
// start the alarm sound once per drowsy episode instead of restarting
// it every single poll.
let wasDrowsy = false;

async function checkStatus() {
  try {
    // Calls our FastAPI /status endpoint and waits for the JSON response.
    const response = await fetch('/status');
    const data = await response.json();

    // Always update the live EAR number, formatted to 3 decimal places.
    earValue.textContent = data.ear.toFixed(3);

    if (!data.face_detected) {
      statusValue.textContent = 'No Face';
      statusValue.className = 'status-value no-face';
      hideAlert();
    } else if (data.drowsy) {
      statusValue.textContent = 'Drowsy';
      statusValue.className = 'status-value drowsy';
      showAlert();
    } else {
      statusValue.textContent = 'Awake';
      statusValue.className = 'status-value awake';
      hideAlert();
    }
  } catch (error) {
    // If the server isn't reachable, log it instead of crashing the page.
    console.error('Could not reach /status:', error);
  }
}

function showAlert() {
  alertBanner.classList.remove('hidden');

  // Only start the sound on the moment we BECOME drowsy, not every poll.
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

// Checks /status twice per second, and once immediately on page load.
setInterval(checkStatus, 500);
checkStatus();