import cv2
import face_recognition
import pickle
import numpy as np
import csv
import os
from datetime import datetime

THRESHOLD = 0.5          # lower = stricter matching
CONFIRM_FRAMES = 3       # same person must be matched this many times in a row
ATTENDANCE_FILE = "attendance.csv"

# ---------- Load enrolled faces ----------
with open("known_faces.pkl", "rb") as f:
    known_faces = pickle.load(f)

all_encodings = []
all_names = []
for name, encodings in known_faces.items():
    # old format: a single encoding -> wrap it in a list
    if isinstance(encodings, np.ndarray) and encodings.ndim == 1:
        encodings = [encodings]
    for enc in encodings:
        all_encodings.append(enc)
        all_names.append(name)

# ---------- Attendance file setup ----------
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Date", "Time"])

# Read today's records so we never mark the same person twice in a day
today = datetime.now().strftime("%Y-%m-%d")
marked_today = set()
with open(ATTENDANCE_FILE, "r", newline="") as f:
    for row in csv.DictReader(f):
        if row["Date"] == today:
            marked_today.add(row["Name"])


def mark_attendance(name):
    """Write one row to the CSV and remember the student as present."""
    now = datetime.now()
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    marked_today.add(name)
    print(f"Attendance marked: {name} at {now.strftime('%H:%M:%S')}")


# ---------- Main loop ----------
video = cv2.VideoCapture(0)
frame_count = 0
results = []           # (top, right, bottom, left, label, color)
streak = {}            # name -> consecutive matches
message = ""           # on-screen message
message_until = 0      # frame number until which the message is shown

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1

    # process only every 3rd frame, on a 1/4-size copy
    if frame_count % 3 == 0:
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = np.ascontiguousarray(small[:, :, ::-1])

        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, locations)

        results = []
        seen_now = set()

        for (top, right, bottom, left), enc in zip(locations, encodings):
            distances = face_recognition.face_distance(all_encodings, enc)
            best = np.argmin(distances)

            if distances[best] < THRESHOLD:
                name = all_names[best]
                seen_now.add(name)
                streak[name] = streak.get(name, 0) + 1

                if name in marked_today:
                    label = f"{name} - Already marked"
                    color = (255, 200, 0)
                else:
                    label = f"{name} ({distances[best]:.2f})"
                    color = (0, 255, 0)
                    # mark only after several consecutive matches
                    if streak[name] >= CONFIRM_FRAMES:
                        mark_attendance(name)
                        message = f"Attendance marked: {name}"
                        message_until = frame_count + 60
            else:
                label = f"Unknown ({distances[best]:.2f})"
                color = (0, 0, 255)

            results.append((top * 4, right * 4, bottom * 4, left * 4, label, color))

        # reset streak for anyone not seen in this processed frame
        for n in list(streak.keys()):
            if n not in seen_now:
                streak[n] = 0

    # draw boxes and labels
    for (top, right, bottom, left, label, color) in results:
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # show confirmation message for a short time
    if frame_count < message_until:
        cv2.putText(frame, message, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Recognition Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()