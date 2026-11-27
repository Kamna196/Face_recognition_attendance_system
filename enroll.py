import cv2
import face_recognition
import pickle
import os
import numpy as np

# Load existing enrolled faces if the file already exists
if os.path.exists("known_faces.pkl"):
    with open("known_faces.pkl", "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

name = input("Enter student name/roll number: ")

video = cv2.VideoCapture(0)
encodings_list = []
num_photos_needed = 5
print(f"We will capture {num_photos_needed} photos from different angles.")
print("Click on the camera window, then press 's' to capture each photo, 'q' to cancel.")

photo_count = 0

while photo_count < num_photos_needed:
    ret, frame = video.read()
    if not ret:
        break

    text = f"Photo {photo_count + 1}/{num_photos_needed} - Press 's' to capture"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Enrollment", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        face_locations = face_recognition.face_locations(rgb_frame)

        if len(face_locations) == 0:
            print("No face found, try again")
            continue

        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        encodings_list.append(face_encodings[0])
        photo_count += 1
        print(f"Captured photo {photo_count}/{num_photos_needed} - now try a slightly different angle")

    elif key == ord('q'):
        print("Cancelled")
        break

video.release()
cv2.destroyAllWindows()

# Save all encodings for this student (replaces old data for the same name)
if len(encodings_list) > 0:
    known_faces[name] = encodings_list
    with open("known_faces.pkl", "wb") as f:
        pickle.dump(known_faces, f)
    print(f"{name} successfully enrolled with {len(encodings_list)} photos!")