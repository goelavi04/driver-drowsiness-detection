"""
test_ear.py

Calibration script for the Driver Drowsiness Detection project.

This opens your webcam, finds your face with mediapipe's Face Mesh, calculates
your Eye Aspect Ratio (EAR) live, and shows it directly on the video feed.
The goal is to watch how the number changes as you open, blink, and close your
eyes -- not to detect drowsiness yet. Press 'q' to quit.
"""

# cv2 is OpenCV's Python module name (the package is "opencv-python", but you
# import it as "cv2" for historical reasons).
import cv2

# mediapipe is Google's library for detecting faces, hands, and body landmarks.
# We only need its "face_mesh" solution, which finds 468 points on a face.
import mediapipe as mp

# numpy gives us fast array math -- used here to calculate distances between
# eye landmark points.
import numpy as np

# These index numbers correspond to specific points among mediapipe's 468
# facial landmarks. Each list has 6 points in the order: [outer corner,
# top-outer, top-inner, inner corner, bottom-inner, bottom-outer] -- matching
# the p1-p6 layout from the EAR formula.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def calculate_ear(landmarks, eye_indices, frame_width, frame_height):
    """Calculates the Eye Aspect Ratio for one eye."""
    # Convert each of the 6 normalized landmark points into pixel coordinates.
    points = []
    for index in eye_indices:
        landmark = landmarks[index]
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        points.append((x, y))

    # Unpack the 6 points by their role, matching p1 through p6.
    p1, p2, p3, p4, p5, p6 = points

    # Vertical distances: top eyelid point to its matching bottom eyelid point.
    vertical_1 = np.linalg.norm(np.array(p2) - np.array(p6))
    vertical_2 = np.linalg.norm(np.array(p3) - np.array(p5))

    # Horizontal distance: the two eye corners.
    horizontal = np.linalg.norm(np.array(p1) - np.array(p4))

    # EAR formula: average vertical gap divided by horizontal width.
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear


def main():
    # mp.solutions.face_mesh is mediapipe's module for facial landmark detection.
    mp_face_mesh = mp.solutions.face_mesh

    # Creates the actual detector object we'll run on every frame.
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,       # False = optimized for video, tracks across frames
        max_num_faces=1,               # we only care about the driver's face
        refine_landmarks=True,         # more precise points around eyes and lips
        min_detection_confidence=0.5,  # confidence needed to call something "a face"
        min_tracking_confidence=0.5,   # confidence needed to keep tracking that face
    )

    # Opens your default webcam (0 is usually the built-in camera).
    cap = cv2.VideoCapture(0)

    while True:
        # Grabs one frame. ret is True if it succeeded.
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        # mediapipe expects RGB images, but OpenCV captures in BGR by default.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run the face mesh detector on this frame.
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            # Landmarks for the first (and only) detected face.
            face_landmarks = results.multi_face_landmarks[0].landmark
            frame_height, frame_width = frame.shape[:2]

            left_ear = calculate_ear(face_landmarks, LEFT_EYE, frame_width, frame_height)
            right_ear = calculate_ear(face_landmarks, RIGHT_EYE, frame_width, frame_height)
            average_ear = (left_ear + right_ear) / 2.0

            # Show the live EAR number on the video feed.
            cv2.putText(
                frame,
                f"EAR: {average_ear:.3f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),  # green, in BGR order
                2,
            )
        else:
            cv2.putText(
                frame,
                "No face detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),  # red
                2,
            )

        cv2.imshow("EAR Calibration", frame)

        # Press 'q' while the window is focused to quit.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()