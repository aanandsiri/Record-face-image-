# face_dataset_recorder.py
#
# Requirements (install inside PyCharm using pip):
#   pip install opencv-python
#   pip install numpy
#
# Tkinter is part of the standard Python library (no extra install needed).

import cv2
import os
import time
from pathlib import Path
import numpy as np
import tkinter as tk
from tkinter import simpledialog, messagebox

# ------------------ CONFIGURATION ------------------ #

DATASET_ROOT = "face_dataset"    # Folder where all person folders will be stored
CAPTURE_DURATION = 10            # seconds per person
SAVE_INTERVAL = 0.3              # seconds between saved images
FACE_WIDTH = 224                 # face image width
FACE_HEIGHT = 224                # face image height

# --------------------------------------------------- #


def ensure_dataset_root():
    """
    Create the main dataset directory if it does not exist.
    """
    root_path = Path(DATASET_ROOT)
    root_path.mkdir(parents=True, exist_ok=True)
    return root_path


def sanitize_name(name: str) -> str:
    """
    Replace spaces and problematic characters in person name.
    """
    # Remove surrounding spaces
    name = name.strip()
    # Replace spaces with underscores
    name = name.replace(" ", "_")
    # Optionally remove or replace other special characters
    for ch in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']:
        name = name.replace(ch, "_")
    return name


def get_person_name(tk_root) -> str:
    """
    Show a popup dialog to get person name.
    Returns None or empty string if user cancels.
    """
    tk_root.update()  # make sure Tk is ready
    name = simpledialog.askstring("Person Name", "Enter person name:")
    if not name:
        return None
    return sanitize_name(name)


def create_person_folder(dataset_root: Path, person_name: str) -> Path:
    """
    Create a folder for the given person inside the dataset root.
    """
    person_path = dataset_root / person_name
    person_path.mkdir(parents=True, exist_ok=True)
    return person_path


def load_face_detector():
    """
    Load OpenCV's built-in Haar cascade for frontal faces.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load face cascade from {cascade_path}")
    return face_cascade


def detect_largest_face(gray_frame, face_cascade):
    """
    Detect faces and return the largest one.
    Returns (x, y, w, h) or None if no face found.
    """
    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    if len(faces) == 0:
        return None

    # Select the face with the largest area
    largest_face = max(faces, key=lambda box: box[2] * box[3])
    return largest_face  # (x, y, w, h)


def save_face_image(frame, face_bbox, person_folder: Path, person_name: str, image_index: int):
    """
    Crop the face region, resize it, and save to disk.
    """
    x, y, w, h = face_bbox

    # Ensure coordinates are within bounds
    h_frame, w_frame = frame.shape[:2]
    x = max(0, x)
    y = max(0, y)
    w = min(w, w_frame - x)
    h = min(h, h_frame - y)

    face_roi = frame[y:y + h, x:x + w]

    # If ROI is empty, skip
    if face_roi.size == 0:
        return False

    # Resize to fixed size
    face_resized = cv2.resize(face_roi, (FACE_WIDTH, FACE_HEIGHT))

    # Build filename
    filename = f"{person_name}_{image_index:03d}.jpg"
    filepath = person_folder / filename

    # Save image
    cv2.imwrite(str(filepath), face_resized)
    return True


def record_person_faces(person_name: str, person_folder: Path, face_cascade) -> int:
    """
    Open camera, record this person's face for CAPTURE_DURATION seconds,
    and save cropped face images.
    Returns number of images saved.
    """
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Could not open the camera.")
        return 0

    # Optional: set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start_time = time.time()
    last_save_time = start_time
    image_index = 1
    saved_count = 0

    window_name = "Face Dataset Recorder"

    while True:
        current_time = time.time()
        elapsed_time = current_time - start_time

        if elapsed_time > CAPTURE_DURATION:
            break

        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        # Flip horizontally for a 'mirror' view
        frame = cv2.flip(frame, 1)

        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect largest face
        largest_face = detect_largest_face(gray, face_cascade)

        if largest_face is not None:
            x, y, w, h = largest_face

            # Draw rectangle for preview
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Save at intervals
            if current_time - last_save_time >= SAVE_INTERVAL:
                last_save_time = current_time
                if save_face_image(frame, largest_face, person_folder, person_name, image_index):
                    saved_count += 1
                    image_index += 1

        # Put overlay text: person name, time left, count
        time_left = max(0, int(CAPTURE_DURATION - elapsed_time))
        cv2.putText(frame, f"Person: {person_name}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Time left: {time_left}s", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Images: {saved_count}", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to stop early", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.imshow(window_name, frame)

        # If user presses q, break early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return saved_count


def main():
    # Initialize Tkinter root for dialogs
    root = tk.Tk()
    root.withdraw()  # Hide the main Tk window (we only want dialogs)

    dataset_root = ensure_dataset_root()

    face_cascade = load_face_detector()

    while True:
        # 1. Ask for person name
        person_name = get_person_name(root)
        if person_name is None:
            # User cancelled or empty input: stop the program
            break

        # 2. Create folder for this person
        person_folder = create_person_folder(dataset_root, person_name)

        # 3. Record this person's faces
        saved_count = record_person_faces(person_name, person_folder, face_cascade)

        # 4. Show summary and ask if want another person
        messagebox.showinfo(
            "Recording Finished",
            f"Recorded {saved_count} images for '{person_name}'."
        )

        again = messagebox.askyesno(
            "Another Person?",
            "Do you want to record another person's face?"
        )

        if not again:
            break

    root.destroy()


if __name__ == "__main__":
    main()
